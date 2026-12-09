"""Surrogate-Assisted Preference-Conditioned PPO for Module-LWE Multi-Objective Design.

Architecture:
  - Environment (`ModuleLWESurrogateEnv`):
      State s_t = [normalized_design_features(x_t), preference_weights(w),
                   surrogate_pred_norm(x_t), surrogate_std_norm(x_t)]
      Actions (13 discrete structured moves):
        0/1: N down / up
        2/3: k down / up
        4/5: q down / up
        6/7: chi_s variance index down / up
        8/9: chi_e variance index down / up
        10:  toggle chi_s family (nearest-std CBD <-> Discrete Gaussian)
        11:  toggle chi_e family (nearest-std CBD <-> Discrete Gaussian)
        12:  stay (keep current configuration)
      Reward:
        Preference-weighted scalarization of surrogate-predicted normalized objectives
        (security, log2-DFP, communication size) minus smooth constraint penalties
        plus epistemic uncertainty acquisition bonus for promising near-feasible designs.

  - Active Surrogate Loop:
      1. Warm-start with `initial_exact_warmstart` exact evaluations.
      2. Train PyTorch MLP ensemble (`SurrogateMLPEnsemble`) on GPU/CPU.
      3. For each active round:
         a. Train Actor-Critic PPO policy inside the fast surrogate environment
            (zero exact evaluations consumed during RL rollouts).
         b. Roll out the policy across diverse Pareto preference vectors w to
            generate novel candidate configurations.
         c. Select a diverse batch of `exact_verify_per_round` unvisited candidates
            combining predicted Pareto optimality and uncertainty-guided exploration.
         d. Verify every selected candidate using the EXACT evaluator and add to
            the exact dataset and Pareto archive.
         e. Retrain the surrogate ensemble on all accumulated exact evaluations.

All configurations reported in the final Pareto frontier are 100% verified by the
exact cryptographic evaluators (zero unverified surrogate claims).
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from research.src.correctness.pke import compute_communication_sizes
from research.src.optimization.baselines import OptimizationRunResult
from research.src.optimization.pareto import (
    HV_DFP_MAX,
    HV_DFP_MIN,
    HV_LAMBDA_MAX,
    HV_LAMBDA_MIN,
    HV_SIZE_MAX,
    HV_SIZE_MIN,
    compute_hypervolume_3d,
    dominates,
    extract_pareto_front,
)
from research.src.surrogate.dataset import DesignSpace, EvaluatedConfig, ExactEvaluator
from research.src.surrogate.models import SurrogateMLPEnsemble, resolve_device


class ActorCriticNet(nn.Module):
    """Compact Actor-Critic network for discrete preference-conditioned PPO."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, n_actions)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(obs)
        return self.actor(h), self.critic(h).squeeze(-1)


class ModuleLWESurrogateEnv:
    """Fast surrogate-backed MDP environment for discrete Module-LWE exploration."""

    N_ACTIONS = 13

    def __init__(
        self,
        space: DesignSpace,
        surrogate: SurrogateMLPEnsemble,
        lambda_min: float = 128.0,
        max_log2_dfp: float = -128.0,
        episode_length: int = 8,
        uncertainty_bonus: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.space = space
        self.surrogate = surrogate
        self.lambda_min = float(lambda_min)
        self.max_log2_dfp = float(max_log2_dfp)
        self.episode_length = int(episode_length)
        self.uncertainty_bonus = float(uncertainty_bonus)
        self.rng = np.random.default_rng(seed)

        self.bounds = [
            len(space.N_values),
            len(space.k_values),
            len(space.q_values),
            len(space.dist_specs),
            len(space.dist_specs),
        ]
        # Precompute nearest opposite-family distribution index for toggle actions
        self._toggle_dist_idx: List[int] = []
        for idx, sp in enumerate(space.dist_specs):
            target_std = space._dist_cache[sp].std()
            alt_candidates = [
                (abs(space._dist_cache[other].std() - target_std), j)
                for j, other in enumerate(space.dist_specs)
                if other.family != sp.family
            ]
            self._toggle_dist_idx.append(min(alt_candidates)[1] if alt_candidates else idx)

        self.idx_state: Tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)
        self.weights: np.ndarray = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3], dtype=np.float32)
        self.step_count: int = 0
        self.prev_potential: float = 0.0
        self.obs_dim = 20 + 3 + 4  # features + weights + (pred_sec, pred_dfp, std_sec, std_dfp)

    def _predict_state(
        self, idx_tup: Tuple[int, int, int, int, int]
    ) -> Tuple[np.ndarray, float, float, float, float, float]:
        params = self.space.from_indices(idx_tup)
        feat = self.space.encode_features(params)
        mean, std = self.surrogate.predict(feat[None, :])
        pred_sec = float(mean[0, 0])
        pred_dfp = float(mean[0, 1])
        std_sec = float(std[0, 0])
        std_dfp = float(std[0, 1])
        size_bytes = float(compute_communication_sizes(params)["total_comm_bytes"])
        return feat, pred_sec, pred_dfp, std_sec, std_dfp, size_bytes

    def _potential(
        self,
        pred_sec: float,
        pred_dfp: float,
        std_sec: float,
        std_dfp: float,
        size_bytes: float,
    ) -> float:
        """Scalarized multi-objective utility with smooth feasibility penalty and uncertainty bonus."""
        # Higher is better in [0, 1]
        u_sec = float(np.clip((pred_sec - self.lambda_min) / (HV_LAMBDA_MAX - self.lambda_min), -1.0, 1.2))
        u_dfp = float(np.clip((self.max_log2_dfp - pred_dfp) / (self.max_log2_dfp - HV_DFP_MIN), -1.0, 1.2))
        u_size = float(np.clip((HV_SIZE_MAX - size_bytes) / (HV_SIZE_MAX - HV_SIZE_MIN), 0.0, 1.2))

        viol_sec = max(0.0, self.lambda_min - pred_sec) / 40.0
        viol_dfp = max(0.0, pred_dfp - self.max_log2_dfp) / 40.0
        penalty = 2.5 * (viol_sec + viol_dfp)

        # Modest epistemic uncertainty bonus concentrated near or inside the feasible boundary
        feas_gate = math.exp(-0.5 * (viol_sec + viol_dfp))
        unc_norm = (std_sec / 25.0) + (std_dfp / 40.0)
        unc_term = self.uncertainty_bonus * feas_gate * min(unc_norm, 2.0)

        pref_score = float(self.weights[0] * u_sec + self.weights[1] * u_dfp + self.weights[2] * u_size)
        bonus_feasible = 0.8 if (pred_sec >= self.lambda_min and pred_dfp <= self.max_log2_dfp) else 0.0
        return pref_score + bonus_feasible + unc_term - penalty

    def _build_obs(
        self,
        feat: np.ndarray,
        pred_sec: float,
        pred_dfp: float,
        std_sec: float,
        std_dfp: float,
    ) -> np.ndarray:
        assert self.surrogate.norm is not None
        feat_n = self.surrogate.norm.transform_x(feat[None, :])[0]
        aux = np.array(
            [
                (pred_sec - 150.0) / 100.0,
                (pred_dfp + 200.0) / 150.0,
                std_sec / 30.0,
                std_dfp / 50.0,
            ],
            dtype=np.float32,
        )
        return np.concatenate([feat_n, self.weights, aux], axis=0).astype(np.float32)

    def reset(
        self,
        start_indices: Optional[Tuple[int, int, int, int, int]] = None,
        weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if start_indices is None:
            self.idx_state = tuple(int(self.rng.integers(0, b)) for b in self.bounds)  # type: ignore[assignment]
        else:
            self.idx_state = start_indices
        if weights is None:
            w = self.rng.dirichlet([1.0, 1.0, 1.0]).astype(np.float32)
            self.weights = w
        else:
            self.weights = np.asarray(weights, dtype=np.float32)
        self.step_count = 0
        feat, p_s, p_d, s_s, s_d, sz = self._predict_state(self.idx_state)
        self.prev_potential = self._potential(p_s, p_d, s_s, s_d, sz)
        return self._build_obs(feat, p_s, p_d, s_s, s_d)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, object]]:
        arr = list(self.idx_state)
        if action == 0:
            arr[0] = max(0, arr[0] - 1)
        elif action == 1:
            arr[0] = min(self.bounds[0] - 1, arr[0] + 1)
        elif action == 2:
            arr[1] = max(0, arr[1] - 1)
        elif action == 3:
            arr[1] = min(self.bounds[1] - 1, arr[1] + 1)
        elif action == 4:
            arr[2] = max(0, arr[2] - 1)
        elif action == 5:
            arr[2] = min(self.bounds[2] - 1, arr[2] + 1)
        elif action == 6:
            arr[3] = max(0, arr[3] - 1)
        elif action == 7:
            arr[3] = min(self.bounds[3] - 1, arr[3] + 1)
        elif action == 8:
            arr[4] = max(0, arr[4] - 1)
        elif action == 9:
            arr[4] = min(self.bounds[4] - 1, arr[4] + 1)
        elif action == 10:
            arr[3] = self._toggle_dist_idx[arr[3]]
        elif action == 11:
            arr[4] = self._toggle_dist_idx[arr[4]]
        # action 12: stay

        self.idx_state = tuple(arr)  # type: ignore[assignment]
        self.step_count += 1
        feat, p_s, p_d, s_s, s_d, sz = self._predict_state(self.idx_state)
        pot = self._potential(p_s, p_d, s_s, s_d, sz)
        # Shaped reward = improvement + scaled terminal utility
        done = self.step_count >= self.episode_length
        reward = (pot - self.prev_potential) + (0.25 * pot if done else 0.05 * pot)
        self.prev_potential = pot

        obs = self._build_obs(feat, p_s, p_d, s_s, s_d)
        info = {
            "idx_state": self.idx_state,
            "pred_sec": p_s,
            "pred_dfp": p_d,
            "std_sec": s_s,
            "std_dfp": s_d,
            "size_bytes": sz,
            "potential": pot,
        }
        return obs, float(reward), done, info


def run_surrogate_assisted_ppo(
    space: DesignSpace,
    budget: int,
    seed: int,
    initial_exact_warmstart: int = 40,
    rounds: int = 10,
    exact_verify_per_round: int = 14,
    rl_steps_per_round: int = 320,
    episode_length: int = 8,
    lr: float = 1e-3,
    gamma: float = 0.95,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    entropy_coef: float = 0.03,
    value_coef: float = 0.5,
    ppo_epochs: int = 4,
    uncertainty_bonus: float = 0.35,
    lambda_min: float = 128.0,
    max_log2_dfp: float = -128.0,
    device: str = "auto",
    sample_mode: str = "conservative_ct",
    prefer_official_estimator: bool = False,
) -> OptimizationRunResult:
    """Run Surrogate-Assisted Preference-Conditioned PPO under exact evaluation budget."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    dev = resolve_device(device)

    evaluator = ExactEvaluator(
        lambda_min=lambda_min,
        max_log2_dfp=max_log2_dfp,
        sample_mode=sample_mode,
        prefer_official_estimator=prefer_official_estimator,
    )

    all_evaluated: List[EvaluatedConfig] = []
    eval_keys: set[Tuple[object, ...]] = set()
    hv_history: List[Tuple[int, float]] = []

    def exact_eval_unique(params) -> Optional[EvaluatedConfig]:
        if params.key() in eval_keys or evaluator.unique_eval_count >= budget:
            return None
        rec = evaluator.evaluate(params)
        eval_keys.add(params.key())
        all_evaluated.append(rec)
        if evaluator.unique_eval_count % 10 == 0 or evaluator.unique_eval_count == budget:
            hv = compute_hypervolume_3d(all_evaluated, lambda_min=lambda_min, max_log2_dfp=max_log2_dfp)
            hv_history.append((evaluator.unique_eval_count, hv))
        return rec

    # 1. Stratified warm-start exact evaluations
    warm_n = min(initial_exact_warmstart, budget)
    for p in space.sample_unique_params(warm_n, seed=seed):
        exact_eval_unique(p)

    # Instantiate surrogate ensemble (M=3 fast online ensemble inside optimization loop)
    surrogate = SurrogateMLPEnsemble(
        input_dim=20,
        ensemble_size=3,
        hidden_dims=(128, 128, 64),
        dropout=0.05,
        lr=2e-3,
        weight_decay=1e-4,
        batch_size=32,
        max_epochs=120,
        patience=15,
        device=str(dev),
        seeds=[seed, seed + 1, seed + 2],
    )

    # Actor-Critic PPO agent (persists across rounds for continuous policy improvement)
    policy = ActorCriticNet(obs_dim=27, n_actions=ModuleLWESurrogateEnv.N_ACTIONS, hidden_dim=128).to(dev)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    total_surrogate_steps = 0
    round_logs: List[Dict[str, object]] = []

    for r_idx in range(rounds):
        if evaluator.unique_eval_count >= budget:
            break

        # 2. Fit/retrain surrogate ensemble on all exact evaluations collected so far
        X_exact = space.encode_batch([rec.params for rec in all_evaluated])
        Y_exact = np.array(
            [[rec.lambda_proxy_rop_log2, rec.union_bound_log2_dfp_clamped] for rec in all_evaluated],
            dtype=np.float64,
        )
        surrogate.fit(X_exact, Y_exact, max_epochs=100 if r_idx == 0 else 70)

        env = ModuleLWESurrogateEnv(
            space=space,
            surrogate=surrogate,
            lambda_min=lambda_min,
            max_log2_dfp=max_log2_dfp,
            episode_length=episode_length,
            uncertainty_bonus=uncertainty_bonus,
            seed=seed + 100 * (r_idx + 1),
        )

        # 3. Collect on-policy rollouts in surrogate environment and run PPO updates
        obs_buf: List[np.ndarray] = []
        act_buf: List[int] = []
        logp_buf: List[float] = []
        rew_buf: List[float] = []
        val_buf: List[float] = []
        done_buf: List[bool] = []

        # Seed episodes from mix of current Pareto archive and random states
        current_front = extract_pareto_front(all_evaluated)
        proposed_pool: Dict[Tuple[int, int, int, int, int], Tuple[float, float, float, float, float]] = {}

        obs = env.reset()
        steps_collected = 0
        while steps_collected < rl_steps_per_round:
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(dev)
            with torch.no_grad():
                logits, val = policy(obs_t)
                dist = Categorical(logits=logits)
                act = int(dist.sample().item())
                logp = float(dist.log_prob(torch.tensor([act], device=dev)).item())
                v_scalar = float(val.item())

            next_obs, reward, done, info = env.step(act)
            obs_buf.append(obs)
            act_buf.append(act)
            logp_buf.append(logp)
            rew_buf.append(reward)
            val_buf.append(v_scalar)
            done_buf.append(done)
            steps_collected += 1
            total_surrogate_steps += 1

            idx_st = info["idx_state"]
            proposed_pool[idx_st] = (
                float(info["pred_sec"]),
                float(info["pred_dfp"]),
                float(info["std_sec"]),
                float(info["std_dfp"]),
                float(info["size_bytes"]),
            )

            if done:
                if current_front and rng.random() < 0.45:
                    anchor = current_front[int(rng.integers(0, len(current_front)))]
                    start_idx = space.to_indices(anchor.params)
                else:
                    start_idx = None
                obs = env.reset(start_indices=start_idx)
            else:
                obs = next_obs

        # Compute GAE advantages & returns
        T = len(rew_buf)
        adv = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(T)):
            next_v = 0.0 if done_buf[t] else (val_buf[t + 1] if t + 1 < T else 0.0)
            delta = rew_buf[t] + gamma * next_v - val_buf[t]
            last_gae = delta + gamma * gae_lambda * (0.0 if done_buf[t] else last_gae)
            adv[t] = last_gae
        ret = adv + np.array(val_buf, dtype=np.float32)
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_tensor = torch.from_numpy(np.stack(obs_buf)).to(dev)
        act_tensor = torch.tensor(act_buf, dtype=torch.long, device=dev)
        old_logp_tensor = torch.tensor(logp_buf, dtype=torch.float32, device=dev)
        adv_tensor = torch.from_numpy(adv_norm).to(dev)
        ret_tensor = torch.from_numpy(ret).to(dev)

        # PPO clipped surrogate update
        for _ in range(ppo_epochs):
            logits, vals = policy(obs_tensor)
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(act_tensor)
            entropy = dist.entropy().mean()
            ratio = torch.exp(new_logp - old_logp_tensor)
            surr1 = ratio * adv_tensor
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_tensor
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = nn.functional.mse_loss(vals, ret_tensor)
            loss = actor_loss + value_coef * critic_loss - entropy_coef * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()

        # 4. Exploitation rollout across diverse fixed preference vectors covering the Pareto front
        pref_grid = [
            np.array([0.8, 0.1, 0.1], dtype=np.float32),
            np.array([0.1, 0.8, 0.1], dtype=np.float32),
            np.array([0.1, 0.1, 0.8], dtype=np.float32),
            np.array([0.45, 0.45, 0.1], dtype=np.float32),
            np.array([0.45, 0.1, 0.45], dtype=np.float32),
            np.array([0.1, 0.45, 0.45], dtype=np.float32),
            np.array([0.34, 0.33, 0.33], dtype=np.float32),
            np.array([0.6, 0.2, 0.2], dtype=np.float32),
            np.array([0.2, 0.2, 0.6], dtype=np.float32),
            np.array([0.2, 0.6, 0.2], dtype=np.float32),
        ]
        for w_vec in pref_grid:
            for start_rep in range(3):
                if current_front and start_rep == 0:
                    st_idx = space.to_indices(current_front[int(rng.integers(0, len(current_front)))].params)
                else:
                    st_idx = None
                o = env.reset(start_indices=st_idx, weights=w_vec)
                for _ in range(episode_length):
                    with torch.no_grad():
                        logits, _ = policy(torch.from_numpy(o).unsqueeze(0).to(dev))
                        a = int(torch.argmax(logits, dim=-1).item()) if start_rep < 2 else int(
                            Categorical(logits=logits).sample().item()
                        )
                    o, _, dn, inf = env.step(a)
                    proposed_pool[inf["idx_state"]] = (
                        float(inf["pred_sec"]),
                        float(inf["pred_dfp"]),
                        float(inf["std_sec"]),
                        float(inf["std_dfp"]),
                        float(inf["size_bytes"]),
                    )
                    if dn:
                        break

        # 5. Select batch of novel candidates for EXACT cryptographic verification
        # Filter out already-evaluated keys
        unvisited: List[Tuple[Tuple[int, int, int, int, int], Tuple[float, float, float, float, float]]] = []
        for idx_st, vals_5 in proposed_pool.items():
            if space.from_indices(idx_st).key() not in eval_keys:
                unvisited.append((idx_st, vals_5))

        # Partition into predicted-feasible non-dominated (exploitation) and high-uncertainty boundary (exploration)
        pred_feas = [
            item for item in unvisited
            if (item[1][0] >= lambda_min - 5.0) and (item[1][1] <= max_log2_dfp + 8.0)
        ]
        # Extract surrogate-predicted non-dominated subset
        pred_front: List[Tuple[Tuple[int, int, int, int, int], Tuple[float, float, float, float, float]]] = []
        for i, item_i in enumerate(pred_feas):
            o_i = (-item_i[1][0], item_i[1][1], item_i[1][4])
            if not any(
                i != j and dominates((-item_j[1][0], item_j[1][1], item_j[1][4]), o_i)
                for j, item_j in enumerate(pred_feas)
            ):
                pred_front.append(item_i)

        # Rank predicted front by size spread + utility, and remaining by uncertainty + near-feasibility
        pred_front.sort(key=lambda it: (it[1][4], -it[1][0]))
        batch_quota = min(exact_verify_per_round, budget - evaluator.unique_eval_count)
        chosen_indices: List[Tuple[int, int, int, int, int]] = []
        chosen_set: set[Tuple[int, int, int, int, int]] = set()

        # Allocate up to 75% to predicted Pareto front exploitation
        n_exploit = max(1, int(round(0.75 * batch_quota)))
        if len(pred_front) > n_exploit:
            # Spread evenly across size-sorted predicted front
            pick_pos = np.linspace(0, len(pred_front) - 1, n_exploit).round().astype(int)
            for pos in pick_pos:
                cand = pred_front[int(pos)][0]
                if cand not in chosen_set:
                    chosen_set.add(cand)
                    chosen_indices.append(cand)
        else:
            for cand, _ in pred_front:
                if cand not in chosen_set and len(chosen_indices) < n_exploit:
                    chosen_set.add(cand)
                    chosen_indices.append(cand)

        # Allocate remaining quota to highest-acquisition-score unvisited candidates (uncertainty + feasibility)
        def acq_score(item: Tuple[Tuple[int, int, int, int, int], Tuple[float, float, float, float, float]]) -> float:
            p_s, p_d, s_s, s_d, sz = item[1]
            v_s = max(0.0, lambda_min - p_s) / 30.0
            v_d = max(0.0, p_d - max_log2_dfp) / 30.0
            unc = (s_s / 20.0) + (s_d / 35.0)
            size_term = (HV_SIZE_MAX - sz) / (HV_SIZE_MAX - HV_SIZE_MIN)
            sec_term = (p_s - lambda_min) / 200.0
            return 0.6 * unc + 0.5 * size_term + 0.4 * sec_term - 1.5 * (v_s + v_d)

        ranked_rest = sorted(unvisited, key=acq_score, reverse=True)
        for cand, _ in ranked_rest:
            if len(chosen_indices) >= batch_quota:
                break
            if cand not in chosen_set:
                chosen_set.add(cand)
                chosen_indices.append(cand)

        # Fallback if pool was small
        while len(chosen_indices) < batch_quota and evaluator.unique_eval_count + len(chosen_indices) < budget:
            cand = tuple(int(rng.integers(0, b)) for b in env.bounds)  # type: ignore[assignment]
            if cand not in chosen_set and space.from_indices(cand).key() not in eval_keys:
                chosen_set.add(cand)
                chosen_indices.append(cand)

        verified_feas = 0
        for cand in chosen_indices:
            rec = exact_eval_unique(space.from_indices(cand))
            if rec is not None and rec.feasible:
                verified_feas += 1

        hv_now = compute_hypervolume_3d(all_evaluated, lambda_min=lambda_min, max_log2_dfp=max_log2_dfp)
        round_logs.append(
            {
                "round": r_idx + 1,
                "exact_evals_total": evaluator.unique_eval_count,
                "verified_batch": len(chosen_indices),
                "verified_feasible_in_batch": verified_feas,
                "hypervolume": hv_now,
                "mean_ppo_reward": float(np.mean(rew_buf)),
            }
        )

    front = extract_pareto_front(all_evaluated)
    final_hv = compute_hypervolume_3d(all_evaluated, lambda_min=lambda_min, max_log2_dfp=max_log2_dfp)
    elapsed = time.perf_counter() - t0
    return OptimizationRunResult(
        algorithm="surrogate_ppo",
        seed=seed,
        exact_eval_budget=budget,
        exact_evals_used=evaluator.unique_eval_count,
        runtime_seconds=elapsed,
        all_evaluated=all_evaluated,
        pareto_front=front,
        hypervolume_history=hv_history,
        final_hypervolume=final_hv,
        n_feasible_found=sum(1 for r in all_evaluated if r.feasible),
        extra={
            "device": str(dev),
            "total_surrogate_steps": total_surrogate_steps,
            "round_logs": round_logs,
        },
    )
