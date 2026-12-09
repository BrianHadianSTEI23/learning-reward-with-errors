"""Neural surrogate MLP ensemble (PyTorch CUDA/CPU) and GBT baseline.

Approximates f(x) = [lambda_proxy_rop_log2(x), union_bound_log2_dfp_clamped(x)]^T
using an ensemble of M dual-head MLPs:
    y_hat = (1 / M) * sum_{i=1}^M y_hat_i
    sigma^2 = (1 / (M - 1)) * sum_{i=1}^M (y_hat_i - y_hat)^2

Also supports:
  - Optional unstructured magnitude pruning comparison (without assuming improvement).
  - LightGBM gradient-boosted tree baseline on identical feature splits.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class DualHeadSurrogateMLP(nn.Module):
    """Moderate dual-head MLP with shared feature trunk and target-specific heads."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (128, 128, 64),
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if len(hidden_dims) < 2:
            raise ValueError("hidden_dims must contain at least 2 layer sizes")
        trunk_layers: List[nn.Module] = []
        in_d = input_dim
        for h in hidden_dims[:-1]:
            trunk_layers.append(nn.Linear(in_d, h))
            trunk_layers.append(nn.ReLU())
            if dropout > 0.0:
                trunk_layers.append(nn.Dropout(dropout))
            in_d = h
        self.trunk = nn.Sequential(*trunk_layers)
        head_h = hidden_dims[-1]
        self.sec_head = nn.Sequential(
            nn.Linear(in_d, head_h),
            nn.ReLU(),
            nn.Linear(head_h, 1),
        )
        self.dfp_head = nn.Sequential(
            nn.Linear(in_d, head_h),
            nn.ReLU(),
            nn.Linear(head_h, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        sec = self.sec_head(h)
        dfp = self.dfp_head(h)
        return torch.cat([sec, dfp], dim=-1)


@dataclass
class NormalizationStats:
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray

    def transform_x(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.x_mean) / self.x_std).astype(np.float32)

    def transform_y(self, Y: np.ndarray) -> np.ndarray:
        return ((Y - self.y_mean) / self.y_std).astype(np.float32)

    def inverse_y(self, Y_norm: np.ndarray) -> np.ndarray:
        return (Y_norm * self.y_std + self.y_mean).astype(np.float64)

    def to_dict(self) -> Dict[str, List[float]]:
        return {
            "x_mean": self.x_mean.tolist(),
            "x_std": self.x_std.tolist(),
            "y_mean": self.y_mean.tolist(),
            "y_std": self.y_std.tolist(),
        }

    @classmethod
    def fit(cls, X: np.ndarray, Y: np.ndarray) -> "NormalizationStats":
        x_mean = np.mean(X, axis=0)
        x_std = np.std(X, axis=0)
        x_std = np.where(x_std < 1e-8, 1.0, x_std)
        y_mean = np.mean(Y, axis=0)
        y_std = np.std(Y, axis=0)
        y_std = np.where(y_std < 1e-8, 1.0, y_std)
        return cls(
            x_mean=x_mean.astype(np.float64),
            x_std=x_std.astype(np.float64),
            y_mean=y_mean.astype(np.float64),
            y_std=y_std.astype(np.float64),
        )


class SurrogateMLPEnsemble:
    """Ensemble of M independently initialized DualHeadSurrogateMLPs."""

    def __init__(
        self,
        input_dim: int,
        ensemble_size: int = 5,
        hidden_dims: Sequence[int] = (128, 128, 64),
        dropout: float = 0.05,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        max_epochs: int = 250,
        patience: int = 25,
        device: str = "auto",
        seeds: Optional[Sequence[int]] = None,
    ) -> None:
        self.input_dim = int(input_dim)
        self.ensemble_size = int(ensemble_size)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.device = resolve_device(device)
        self.seeds = list(seeds) if seeds is not None else [42 + i for i in range(self.ensemble_size)]

        self.norm: Optional[NormalizationStats] = None
        self.models: List[DualHeadSurrogateMLP] = []
        self.train_history: List[Dict[str, object]] = []

    def fit(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        Y_val: Optional[np.ndarray] = None,
        max_epochs: Optional[int] = None,
    ) -> Dict[str, object]:
        """Train all M ensemble members with early stopping on validation loss."""
        epochs_limit = self.max_epochs if max_epochs is None else int(max_epochs)
        self.norm = NormalizationStats.fit(X_train, Y_train)

        Xtr = self.norm.transform_x(X_train)
        Ytr = self.norm.transform_y(Y_train)

        if X_val is None or Y_val is None or len(X_val) == 0:
            # Hold out 15% internally for early stopping
            n = len(Xtr)
            rng = np.random.default_rng(self.seeds[0])
            perm = rng.permutation(n)
            n_val = max(4, int(round(0.15 * n)))
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
            Xva, Yva = Xtr[val_idx], Ytr[val_idx]
            Xtr_use, Ytr_use = Xtr[tr_idx], Ytr[tr_idx]
        else:
            Xtr_use, Ytr_use = Xtr, Ytr
            Xva = self.norm.transform_x(X_val)
            Yva = self.norm.transform_y(Y_val)

        Xva_t = torch.from_numpy(Xva).to(self.device)
        Yva_t = torch.from_numpy(Yva).to(self.device)

        self.models = []
        self.train_history = []

        for m_idx in range(self.ensemble_size):
            seed = self.seeds[m_idx % len(self.seeds)] + 1000 * (m_idx // len(self.seeds))
            torch.manual_seed(seed)
            np.random.seed(seed)

            model = DualHeadSurrogateMLP(
                input_dim=self.input_dim,
                hidden_dims=self.hidden_dims,
                dropout=self.dropout,
            ).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            loss_fn = nn.SmoothL1Loss(beta=0.25)

            ds = TensorDataset(torch.from_numpy(Xtr_use), torch.from_numpy(Ytr_use))
            loader = DataLoader(ds, batch_size=min(self.batch_size, len(ds)), shuffle=True)

            best_val = float("inf")
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = 0
            stale = 0

            for epoch in range(1, epochs_limit + 1):
                model.train()
                for xb, yb in loader:
                    xb = xb.to(self.device)
                    yb = yb.to(self.device)
                    opt.zero_grad()
                    pred = model(xb)
                    loss = loss_fn(pred, yb)
                    loss.backward()
                    opt.step()

                model.eval()
                with torch.no_grad():
                    val_pred = model(Xva_t)
                    val_loss = float(loss_fn(val_pred, Yva_t).item())

                if val_loss < best_val - 1e-6:
                    best_val = val_loss
                    best_state = copy.deepcopy(model.state_dict())
                    best_epoch = epoch
                    stale = 0
                else:
                    stale += 1
                    if stale >= self.patience:
                        break

            model.load_state_dict(best_state)
            model.eval()
            self.models.append(model)
            self.train_history.append(
                {"member": m_idx, "seed": seed, "best_epoch": best_epoch, "best_val_loss": best_val}
            )

        return {
            "device": str(self.device),
            "ensemble_size": self.ensemble_size,
            "members": self.train_history,
        }

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (mean_pred, std_pred), each of shape (N, 2) in original target units."""
        if self.norm is None or not self.models:
            raise RuntimeError("SurrogateMLPEnsemble must be fit before calling predict().")
        Xn = self.norm.transform_x(X)
        Xt = torch.from_numpy(Xn).to(self.device)

        preds = []
        with torch.no_grad():
            for model in self.models:
                model.eval()
                yn = model(Xt).cpu().numpy()
                preds.append(self.norm.inverse_y(yn))
        stack = np.stack(preds, axis=0)  # (M, N, 2)
        mean = np.mean(stack, axis=0)
        if len(self.models) > 1:
            std = np.std(stack, axis=0, ddof=1)
        else:
            std = np.zeros_like(mean)
        return mean, std

    def prune_copy(self, sparsity: float = 0.30) -> "SurrogateMLPEnsemble":
        """Create a deep copy with global unstructured L1 magnitude pruning on Linear weights."""
        pruned = copy.deepcopy(self)
        for model in pruned.models:
            all_weights = []
            for mod in model.modules():
                if isinstance(mod, nn.Linear):
                    all_weights.append(mod.weight.data.abs().flatten())
            cat = torch.cat(all_weights)
            k = int(round(sparsity * cat.numel()))
            if k <= 0:
                continue
            thresh = float(torch.kthvalue(cat, k).values.item())
            for mod in model.modules():
                if isinstance(mod, nn.Linear):
                    mask = (mod.weight.data.abs() > thresh).to(mod.weight.dtype)
                    mod.weight.data.mul_(mask)
        return pruned

    def save(self, path: str | Path) -> None:
        if self.norm is None:
            raise RuntimeError("Cannot save unfitted surrogate.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "input_dim": self.input_dim,
            "ensemble_size": self.ensemble_size,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "norm": self.norm.to_dict(),
            "state_dicts": [m.state_dict() for m in self.models],
            "train_history": self.train_history,
        }
        torch.save(payload, path)


class GBTSurrogateBaseline:
    """Gradient-Boosted Decision Tree baseline (LightGBM) for independent target heads."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self.model_sec = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=self.seed,
            verbose=-1,
        )
        self.model_dfp = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=self.seed + 1,
            verbose=-1,
        )

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray) -> None:
        self.model_sec.fit(X_train, Y_train[:, 0])
        self.model_dfp.fit(X_train, Y_train[:, 1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        p_sec = self.model_sec.predict(X)
        p_dfp = self.model_dfp.predict(X)
        return np.column_stack([p_sec, p_dfp]).astype(np.float64)
