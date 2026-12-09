"""Generate publication-quality IEEE figures (vector PDF + 300 DPI PNG) from experimental results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

# Publication-quality IEEE styling
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)

COLORS = {
    "blue": "#1f5a99",
    "orange": "#d95f02",
    "green": "#1b9e77",
    "purple": "#7570b3",
    "red": "#c0392b",
    "gray": "#555555",
}


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def make_fig1_methodology(out_dir: Path) -> None:
    """Overall research methodology flowchart."""
    fig, ax = plt.subplots(figsize=(7.5, 3.25))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.15,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=6.2, color="#222222", linespacing=1.25)

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", lpos=(0, 0)) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.28", color="#333333", lw=1.05),
        )
        if label:
            mx = 0.5 * (x1 + x2) + lpos[0]
            my = 0.5 * (y1 + y2) + lpos[1]
            ax.text(mx, my, label, ha="center", va="center", fontsize=6.1, color="#222222",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))

    # Top row: Exact pipeline & Surrogate
    box(0.15, 2.72, 2.15, 1.32, "1. Design Space X", "x = (N, k, q, χ_s, χ_e)\nCBD & Discrete Gaussian\n|X| = 16,384 configs", "#eaf2fb", COLORS["blue"])
    box(2.78, 2.72, 2.40, 1.32, "2. Exact Evaluators", "• Convolution/Esscher DFP\n• Flattened-LWE BDGL16\n• Uncompressed Size(pk+ct)", "#edf7f2", COLORS["green"])
    box(5.78, 2.72, 2.20, 1.32, "3. Neural Surrogate", "Dual-Head MLP Ensemble\n(M=5, RTX 3050 CUDA)\nOutputs (ŷ, σ_epistemic)", "#fef3e8", COLORS["orange"])
    box(8.45, 2.72, 2.00, 1.32, "4. Verified Archive", "Exact Pareto Front\nλ ≥ 128, DFP ≤ 2⁻¹²⁸\nExact 3D Hypervolume", "#f4effa", COLORS["purple"])

    # Bottom row: RL loop & Active Verification
    box(5.78, 0.38, 2.20, 1.35, "5. Pref.-Cond. PPO", "Actor-Critic Policy in\nFast Surrogate MDP\nDirichlet weights w ∈ Δ²", "#fff7e6", COLORS["orange"])
    box(2.78, 0.38, 2.40, 1.35, "6. Active Verification", "Predicted Pareto Front +\nUncertainty Exploration\nExact Cryptographic Check", "#fdeeed", COLORS["red"])
    box(0.15, 0.38, 2.15, 1.35, "Baselines & Ref.", "• ML-KEM-512/768/1024\n• Random Search, NSGA-II\n• LightGBM & Pruned MLP", "#f2f2f2", COLORS["gray"])

    arrow(2.30, 3.38, 2.78, 3.38)
    arrow(5.18, 3.38, 5.78, 3.38, "Exact\nlabels", lpos=(0.0, 0.34))
    arrow(7.98, 3.38, 8.45, 3.38)
    arrow(6.88, 2.72, 6.88, 1.73, "Fast rollouts\n(0 exact evals)", lpos=(0.82, 0.0))
    arrow(5.78, 1.05, 5.18, 1.05)
    arrow(3.98, 1.73, 3.98, 2.72, "Exact verify\n(batch/round)", lpos=(-0.72, 0.0))
    arrow(2.30, 1.05, 2.78, 1.05)

    ax.set_title("Surrogate-Assisted Reinforcement Learning Pipeline for Experimental Module-LWE Design", fontsize=8.8, fontweight="bold", pad=4)
    _save(fig, out_dir, "fig1_methodology_flowchart")


def make_fig2_distributions(results_dir: Path, out_dir: Path) -> None:
    """Distribution PMF comparison (exact vs empirical)."""
    pmfs = json.loads((results_dir / "exp_a_pmf_curves.json").read_text())
    summary = json.loads((results_dir / "exp_a_distributions.json").read_text())["distributions"]
    meta = {d["spec"]["label"]: d for d in summary}

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), sharey=False)

    # Panel A: CBD
    ax = axes[0]
    for lbl, col, mk in [("CBD(2)", COLORS["blue"], "o"), ("CBD(3)", COLORS["orange"], "s"), ("CBD(6)", COLORS["green"], "^")]:
        c = pmfs[lbl]
        x = np.array(c["support"])
        ax.plot(x, c["exact_pmf"], "-", color=col, lw=1.5, label=f"{lbl} (σ={meta[lbl]['std']:.2f}, H={meta[lbl]['shannon_entropy_bits']:.2f}b)")
        ax.plot(x, c["empirical_pmf"], mk, color=col, ms=3.5, mfc="white", mew=0.9)
    ax.set_title("(a) Centered Binomial Distributions (CBD)")
    ax.set_xlabel("Integer Value $x$")
    ax.set_ylabel("Probability Mass $P(X = x)$")
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-0.01, 0.54)
    ax.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.92)

    # Panel B: Discrete Gaussian
    ax = axes[1]
    for lbl, col, mk in [("DG(1)", COLORS["blue"], "o"), ("DG(1.5)", COLORS["orange"], "s"), ("DG(2)", COLORS["green"], "^")]:
        c = pmfs[lbl]
        x = np.array(c["support"])
        mask = (x >= -8) & (x <= 8)
        ax.plot(x[mask], np.array(c["exact_pmf"])[mask], "-", color=col, lw=1.5, label=f"{lbl} (σ={meta[lbl]['std']:.2f}, H={meta[lbl]['shannon_entropy_bits']:.2f}b)")
        ax.plot(x[mask], np.array(c["empirical_pmf"])[mask], mk, color=col, ms=3.5, mfc="white", mew=0.9)
    ax.set_title("(b) Truncated Discrete Gaussian Distributions")
    ax.set_xlabel("Integer Value $x$")
    ax.set_ylabel("Probability Mass $P(X = x)$")
    ax.set_xlim(-8.5, 8.5)
    ax.set_ylim(-0.01, 0.56)
    ax.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.92)

    fig.tight_layout()
    _save(fig, out_dir, "fig2_distributions_pmf")


def make_fig3_correctness(results_dir: Path, out_dir: Path) -> None:
    """Correctness & DFP validation: MC vs convolution + crypto-scale sweep."""
    data = json.loads((results_dir / "exp_b_correctness.json").read_text())
    mc_rows = data["mc_validation"]
    sweep = pd.DataFrame(data["crypto_scale_sweep_N256_k3"])

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85))

    # Left: MC vs Convolution on small/med configs
    ax = axes[0]
    short_names = [
        "CBD2\nq=101", "CBD2\nq=113", "CBD3\nq=157",
        "DG1.2\nq=131", "Mix\nq=137", "CBD2\nq=257\n(N=64)"
    ]
    x = np.arange(len(mc_rows))
    mc_joint = np.array([r["monte_carlo"]["empirical_joint_dfp"] for r in mc_rows])
    ci_lo = np.array([r["monte_carlo"]["empirical_joint_dfp_ci95"][0] for r in mc_rows])
    ci_hi = np.array([r["monte_carlo"]["empirical_joint_dfp_ci95"][1] for r in mc_rows])
    ub_avg = np.array([r["exact_union_bound_dfp_avg_msg"] for r in mc_rows])
    mc_ber = np.array([r["monte_carlo"]["empirical_marginal_ber"] for r in mc_rows])
    ex_ber = np.array([r["exact_marginal_ber_avg_msg"] for r in mc_rows])

    ax.errorbar(
        x - 0.14, np.maximum(mc_joint, 1e-5),
        yerr=[np.maximum(0.0, mc_joint - ci_lo), np.maximum(0.0, ci_hi - mc_joint)],
        fmt="o", color=COLORS["blue"], capsize=2.5, ms=4.5, label="MC Joint DFP (95% CI)"
    )
    ax.plot(x - 0.14, np.maximum(ub_avg, 1e-5), "s", color=COLORS["red"], ms=4.5, mfc="none", mew=1.2, label="Union-Bound $\\mathrm{DFP}_{\\mathrm{UB}}$")
    ax.plot(x + 0.14, np.maximum(mc_ber, 1e-5), "^", color=COLORS["green"], ms=4.5, label="MC Marginal BER")
    ax.plot(x + 0.14, np.maximum(ex_ber, 1e-5), "x", color=COLORS["orange"], ms=5.5, mew=1.3, label="Exact Conv. Marginal")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.0)
    ax.set_ylabel("Failure Probability (log scale)")
    ax.set_title("(a) Convolution vs. Monte Carlo Validation")
    ax.legend(loc="lower left", fontsize=6.6, frameon=True)

    # Right: Cryptographic-scale sweep (N=256, k=3)
    ax = axes[1]
    q_styles = [
        (1229, COLORS["red"], "-"),
        (2053, COLORS["orange"], "--"),
        (3329, COLORS["blue"], "-."),
        (6143, COLORS["green"], ":"),
    ]
    for q_val, col, ls in q_styles:
        sub = sweep[(sweep["q"] == q_val) & (sweep["family"] == "discrete_gaussian")].sort_values("dist_std")
        y_vals = np.maximum(sub["union_bound_log2_dfp"].to_numpy(dtype=float), -500.0)
        ax.plot(sub["dist_std"], y_vals, ls, color=col, lw=1.5, marker="o", ms=3.0, label=f"$q={q_val}$ (DG)")

    ax.axhline(-128.0, color="#222222", ls="--", lw=1.0, label="Threshold $\\log_2 \\epsilon = -128$")
    # Mark ML-KEM-768 uncompressed vs published compressed DFR
    ax.scatter([1.0], [-300.98], color=COLORS["blue"], marker="*", s=70, zorder=6, label="ML-KEM-768 (Uncomp. $-301$)")
    ax.scatter([1.0], [-164.8], color=COLORS["purple"], marker="D", s=32, zorder=6, label="ML-KEM-768 (FIPS 203 $-164.8$)")
    ax.set_xlabel("Distribution Standard Deviation $\\sigma_s = \\sigma_e$")
    ax.set_ylabel("$\\log_2(\\mathrm{DFP}_{\\mathrm{UB}})$ (clamped at $-500$)")
    ax.set_ylim(-520, 20)
    ax.set_title("(b) Uncompressed DFP Bound ($N=256, k=3$)")
    ax.legend(loc="lower right", fontsize=6.2, ncol=1, frameon=True)

    fig.tight_layout()
    _save(fig, out_dir, "fig3_correctness_dfp")


def make_fig4_surrogate(results_dir: Path, out_dir: Path) -> None:
    """Surrogate accuracy: predicted vs actual security & log2-DFP + FSR comparison."""
    preds = pd.read_csv(results_dir / "exp_d_predictions.csv")
    metrics = json.loads((results_dir / "exp_d_surrogate_metrics.json").read_text())

    id_df = preds[preds["split"] == "in_dist_test"]
    ood_df = preds[preds["split"] == "held_out_ood"]

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45))

    # (a) Security parity
    ax = axes[0]
    ax.errorbar(
        id_df["true_sec"], id_df["mlp_pred_sec"], yerr=id_df["mlp_std_sec"],
        fmt="o", ms=2.8, elinewidth=0.6, alpha=0.75, color=COLORS["blue"], label="In-Dist Test"
    )
    ax.errorbar(
        ood_df["true_sec"], ood_df["mlp_pred_sec"], yerr=ood_df["mlp_std_sec"],
        fmt="^", ms=3.0, elinewidth=0.6, alpha=0.65, color=COLORS["orange"], label="Held-Out OOD"
    )
    lo = min(preds["true_sec"].min(), preds["mlp_pred_sec"].min()) - 10
    hi = max(preds["true_sec"].max(), preds["mlp_pred_sec"].max()) + 10
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.9)
    ax.axvline(128.0, color=COLORS["red"], ls=":", lw=0.9)
    ax.axhline(128.0, color=COLORS["red"], ls=":", lw=0.9)
    ax.set_xlabel("Exact $\\lambda_{\\mathrm{proxy}}$ (bits)")
    ax.set_ylabel("Predicted $\\hat{\\lambda}_{\\mathrm{proxy}}$")
    ax.set_title("(a) Security Parity")
    ax.legend(loc="upper left", fontsize=6.5)

    # (b) Log2-DFP parity
    ax = axes[1]
    ax.errorbar(
        id_df["true_log2_dfp"], id_df["mlp_pred_dfp"], yerr=id_df["mlp_std_dfp"],
        fmt="o", ms=2.8, elinewidth=0.6, alpha=0.75, color=COLORS["blue"], label="In-Dist Test"
    )
    ax.errorbar(
        ood_df["true_log2_dfp"], ood_df["mlp_pred_dfp"], yerr=ood_df["mlp_std_dfp"],
        fmt="^", ms=3.0, elinewidth=0.6, alpha=0.65, color=COLORS["orange"], label="Held-Out OOD"
    )
    ax.plot([-510, 10], [-510, 10], "k--", lw=0.9)
    ax.axvline(-128.0, color=COLORS["red"], ls=":", lw=0.9)
    ax.axhline(-128.0, color=COLORS["red"], ls=":", lw=0.9)
    ax.set_xlabel("Exact $\\log_2(\\mathrm{DFP}_{\\mathrm{UB}})$")
    ax.set_ylabel("Predicted $\\log_2(\\mathrm{DFP}_{\\mathrm{UB}})$")
    ax.set_title("(b) Log-DFP Parity")

    # (c) False-Safe Rate Comparison (In-Dist vs OOD)
    ax = axes[2]
    labels = ["MLP\nRaw", "MLP\n2σ", "Pruned\n30%", "LGBM"]
    id_fsr = [
        100.0 * metrics["mlp_ensemble"]["in_dist_test"]["false_safe_raw"]["false_safe_rate_conditional"],
        100.0 * metrics["mlp_ensemble"]["in_dist_test"]["false_safe_conservative_2sigma"]["false_safe_rate_conditional"],
        100.0 * metrics["mlp_ensemble_pruned_30pct"]["in_dist_test"]["false_safe_raw"]["false_safe_rate_conditional"],
        100.0 * metrics["gbt_lightgbm_baseline"]["in_dist_test"]["false_safe_raw"]["false_safe_rate_conditional"],
    ]
    ood_fsr = [
        100.0 * metrics["mlp_ensemble"]["held_out_ood"]["false_safe_raw"]["false_safe_rate_conditional"],
        100.0 * metrics["mlp_ensemble"]["held_out_ood"]["false_safe_conservative_2sigma"]["false_safe_rate_conditional"],
        100.0 * metrics["mlp_ensemble_pruned_30pct"]["held_out_ood"]["false_safe_raw"]["false_safe_rate_conditional"],
        100.0 * metrics["gbt_lightgbm_baseline"]["held_out_ood"]["false_safe_raw"]["false_safe_rate_conditional"],
    ]
    bx = np.arange(len(labels))
    w = 0.36
    ax.bar(bx - w / 2, id_fsr, w, color=COLORS["blue"], label="In-Dist Test")
    ax.bar(bx + w / 2, ood_fsr, w, color=COLORS["orange"], label="Held-Out OOD")
    ax.set_xticks(bx)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel("Conditional False-Safe Rate (%)")
    ax.set_title("(c) False-Safe Risk")
    ax.legend(loc="upper left", fontsize=6.5)

    fig.tight_layout()
    _save(fig, out_dir, "fig4_surrogate_accuracy")


def make_fig5_pareto(results_dir: Path, out_dir: Path) -> None:
    """Verified Pareto frontier in Size vs Security and Size vs Log-DFP."""
    pf_df = pd.read_csv(results_dir / "exp_e_pareto_fronts.csv")
    ds_df = pd.read_csv(results_dir / "exact_dataset_800.csv")
    sec_ref = json.loads((results_dir / "exp_c_security.json").read_text())["ml_kem_reference_validation"]

    glob = pf_df[pf_df["algorithm"] == "global_combined"].copy()
    feas_bg = ds_df[ds_df["feasible"] == True]  # noqa: E712

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75))

    # Left: Size vs Security
    ax = axes[0]
    ax.scatter(
        feas_bg["total_comm_bytes"], feas_bg["lambda_proxy_rop_log2"],
        s=10, color="#cccccc", alpha=0.55, label="Feasible Sample Pool", zorder=1
    )
    sc = ax.scatter(
        glob["total_comm_bytes"], glob["lambda_proxy_rop_log2"],
        c=glob["union_bound_log2_dfp_clamped"], cmap="viridis_r",
        s=34, edgecolor="#111111", lw=0.6, zorder=4, label="Verified Global Pareto"
    )
    # Plot uncompressed ML-KEM references
    offsets_l = {"ML-KEM-512": (6, -12), "ML-KEM-768": (6, -13), "ML-KEM-1024": (6, -13)}
    for name, mk in [("ML-KEM-512", "s"), ("ML-KEM-768", "*"), ("ML-KEM-1024", "D")]:
        ref = sec_ref[name]
        sz = ref["uncompressed_experimental_sizes"]["total_comm_bytes"]
        lam = ref["estimated_bdgl16_rop_log2"]
        ax.scatter([sz], [lam], marker=mk, s=75 if mk == "*" else 42, color=COLORS["red"], edgecolor="white", lw=0.6, zorder=6)
        ax.annotate(
            name.replace("ML-KEM-", "MK"), (sz, lam), xytext=offsets_l[name], textcoords="offset points",
            fontsize=6.6, color=COLORS["red"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
        )

    ax.axhline(128.0, color="#333333", ls="--", lw=0.8)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("$\\log_2(\\mathrm{DFP}_{\\mathrm{UB}})$", fontsize=7.5)
    ax.set_xlabel("Uncompressed Size $\\mathrm{pk}+\\mathrm{ct}$ (bytes)")
    ax.set_ylabel("Security Proxy $\\lambda_{\\mathrm{proxy}}$ (BDGL16 bits)")
    ax.set_title("(a) Security vs. Communication Cost")
    ax.legend(loc="lower right", fontsize=6.6)

    # Right: Size vs Log2-DFP
    ax = axes[1]
    ax.scatter(
        feas_bg["total_comm_bytes"], feas_bg["union_bound_log2_dfp_clamped"],
        s=10, color="#cccccc", alpha=0.55, label="Feasible Sample Pool", zorder=1
    )
    sc2 = ax.scatter(
        glob["total_comm_bytes"], glob["union_bound_log2_dfp_clamped"],
        c=glob["lambda_proxy_rop_log2"], cmap="plasma",
        s=34, edgecolor="#111111", lw=0.6, zorder=4, label="Verified Global Pareto"
    )
    offsets_r = {"ML-KEM-512": (7, -3), "ML-KEM-768": (7, 3), "ML-KEM-1024": (7, 4)}
    for name, mk in [("ML-KEM-512", "s"), ("ML-KEM-768", "*"), ("ML-KEM-1024", "D")]:
        ref = sec_ref[name]
        sz = ref["uncompressed_experimental_sizes"]["total_comm_bytes"]
        dfp_v = max(-500.0, ref["uncompressed_union_bound_log2_dfp"])
        ax.scatter([sz], [dfp_v], marker=mk, s=75 if mk == "*" else 42, color=COLORS["red"], edgecolor="white", lw=0.6, zorder=6)
        ax.annotate(
            name.replace("ML-KEM-", "MK"), (sz, dfp_v), xytext=offsets_r[name], textcoords="offset points",
            fontsize=6.6, color=COLORS["red"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
        )

    ax.axhline(-128.0, color="#333333", ls="--", lw=0.8)
    cb2 = fig.colorbar(sc2, ax=ax, pad=0.02)
    cb2.set_label("$\\lambda_{\\mathrm{proxy}}$ (bits)", fontsize=7.5)
    ax.set_xlabel("Uncompressed Size $\\mathrm{pk}+\\mathrm{ct}$ (bytes)")
    ax.set_ylabel("$\\log_2(\\mathrm{DFP}_{\\mathrm{UB}})$ (clamped at $-500$)")
    ax.set_title("(b) Correctness vs. Communication Cost")

    fig.tight_layout()
    _save(fig, out_dir, "fig5_pareto_frontier")


def make_fig6_optimization(results_dir: Path, out_dir: Path) -> None:
    """Optimization comparison: HV convergence curves + final metrics bar chart."""
    opt = json.loads((results_dir / "exp_e_optimization.json").read_text())
    runs = opt["per_run_details"]
    summary = opt["algorithm_summary"]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65))

    # Left: Hypervolume vs exact evaluations (mean +/- std across seeds)
    ax = axes[0]
    algo_specs = [
        ("random_search", "Random Search", COLORS["gray"], ":"),
        ("nsga2", "Constrained NSGA-II", COLORS["blue"], "--"),
        ("surrogate_ppo", "Surrogate-Assisted PPO", COLORS["orange"], "-"),
    ]
    eval_grid = np.arange(10, int(opt["exact_eval_budget_per_run"]) + 1, 10)

    for key, label, col, ls in algo_specs:
        a_runs = [r for r in runs if r["algorithm"] == key]
        curves = []
        for r in a_runs:
            hist = dict((int(e), float(h)) for e, h in r["hypervolume_history"])
            # Interpolate step-wise onto common grid
            vals = []
            last = 0.0
            for e in eval_grid:
                if e in hist:
                    last = hist[e]
                vals.append(last)
            curves.append(vals)
        arr = np.array(curves, dtype=float)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
        ax.plot(eval_grid, mean, ls, color=col, lw=1.7, label=label)
        ax.fill_between(eval_grid, mean - std, mean + std, color=col, alpha=0.16)

    ax.set_xlabel("Unique Exact Cryptographic Evaluations")
    ax.set_ylabel("Exact 3D Hypervolume (Normalized)")
    ax.set_title("(a) Anytime Hypervolume Convergence")
    ax.legend(loc="lower right", fontsize=7.0)

    # Right: Summary comparison (Final HV and Feasible Discovery Rate)
    ax = axes[1]
    algos = ["random_search", "nsga2", "surrogate_ppo"]
    short = ["Random\nSearch", "NSGA-II", "Surrogate-\nPPO"]
    hv_means = [summary[a]["hv_mean"] for a in algos]
    hv_stds = [summary[a]["hv_std"] for a in algos]
    feas_rates = [summary[a]["feasible_mean"] / float(opt["exact_eval_budget_per_run"]) for a in algos]

    bx = np.arange(len(algos))
    w = 0.36
    b1 = ax.bar(bx - w / 2, hv_means, w, yerr=hv_stds, capsize=3, color=COLORS["blue"], label="Final 3D Hypervolume")
    b2 = ax.bar(bx + w / 2, feas_rates, w, color=COLORS["green"], label="Feasible Discovery Rate")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(bx)
    ax.set_xticklabels(short)
    ax.set_ylim(0, max(max(hv_means), max(feas_rates)) + 0.16)
    ax.set_ylabel("Score / Fraction")
    ax.set_title("(b) Final Quality & Sample Efficiency")
    ax.legend(loc="upper left", fontsize=6.8)

    fig.tight_layout()
    _save(fig, out_dir, "fig6_optimization_comparison")


def main() -> None:
    results_dir = Path("research/results")
    out_dir = Path("research/reports/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    make_fig1_methodology(out_dir)
    make_fig2_distributions(results_dir, out_dir)
    make_fig3_correctness(results_dir, out_dir)
    make_fig4_surrogate(results_dir, out_dir)
    make_fig5_pareto(results_dir, out_dir)
    make_fig6_optimization(results_dir, out_dir)
    print(f"Generated all 6 publication figures in {out_dir}")


if __name__ == "__main__":
    main()
