# Surrogate-Assisted Reinforcement Learning for Multi-Objective Distribution Selection in Experimental Module-LWE Constructions

This repository implements an end-to-end, reproducible research prototype and IEEE conference manuscript investigating whether a neural surrogate ensemble combined with preference-conditioned Proximal Policy Optimization (PPO) can efficiently identify Pareto-optimal secret and error distribution configurations for **experimental uncompressed Module-LWE public-key encryption (PKE)** constructions under estimated lattice attack cost, decryption correctness, and communication-size constraints.

> **Scope & Security Disclaimer:** This project explores an experimental uncompressed Module-LWE PKE design space. It is **not** a modification of, drop-in replacement for, or security-equivalent to standardized FIPS 203 ML-KEM. Standardized ML-KEM profiles (ML-KEM-512/768/1024) are used strictly as reference benchmarks. Security estimates rely on a flattened-LWE proxy and do not constitute formal Module-LWE security proofs.

## Repository Structure

```text
learning-reward-with-errors/
├── README.md
├── requirements.txt
└── research/
    ├── config/
    │   └── experiment_config.yaml       # Fixed seeds, parameter ranges, constraints, budgets
    ├── src/
    │   ├── distributions/discrete.py    # Exact CBD and truncated Discrete Gaussian distributions
    │   ├── correctness/pke.py           # Uncompressed Module-LWE PKE over R_q = Z_q[X]/(X^N+1)
    │   ├── correctness/dfp.py           # Exact discrete convolution + Esscher tilting + MC validator
    │   ├── security/estimator.py        # Official Lattice Estimator adapter + analytic BKZ/BDGL16 fallback
    │   ├── security/reference.py        # FIPS 203 ML-KEM-512/768/1024 benchmark validation
    │   ├── surrogate/dataset.py         # 16,384-config design space, feature encoding, exact cache
    │   ├── surrogate/models.py          # PyTorch dual-head MLP ensemble (CUDA), pruning, LightGBM baseline
    │   ├── optimization/pareto.py       # Pareto archive and exact 3D hypervolume indicator
    │   ├── optimization/baselines.py    # Random Search and constrained NSGA-II
    │   ├── optimization/ppo.py          # Preference-conditioned surrogate-assisted PPO
    │   └── evaluation/metrics.py        # RMSE, MAE, MaxAE, R2, raw & 2-sigma false-safe rates
    ├── tests/                           # 23 unit & mathematical validation tests (pytest)
    ├── experiments/                     # Reproducible scripts for Experiments A–E & figure generation
    ├── results/                         # Machine-readable JSON/CSV experimental outputs
    ├── models/                          # Saved PyTorch surrogate ensemble checkpoint
    └── reports/
        ├── IEEEtran.cls / IEEEtran.bst  # Official IEEE conference LaTeX template
        ├── paper.tex / references.bib   # IEEE conference manuscript source
        ├── figures/                     # Generated publication-quality PDF/PNG figures
        └── paper.pdf                    # Compiled IEEE conference paper
```

## Reproduction Instructions

Set `PYTHON` to the virtual environment interpreter (tested on Python 3.13.18 with PyTorch CUDA on an NVIDIA GeForce RTX 3050 Laptop GPU):

```bash
export PYTHON=/home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/python
export PYTEST=/home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/pytest
```

### 1. Run Unit & Mathematical Validation Tests

```bash
PYTHONPATH=. $PYTEST -v research/tests/
```

### 2. Run All Experiments (A through E) and Generate Figures

```bash
PYTHONPATH=. $PYTHON -u research/experiments/run_all.py
```

Or execute individual experiments:

```bash
PYTHONPATH=. $PYTHON research/experiments/run_exp_a_distributions.py
PYTHONPATH=. $PYTHON research/experiments/run_exp_b_correctness.py
PYTHONPATH=. $PYTHON research/experiments/run_exp_c_security.py
PYTHONPATH=. $PYTHON research/experiments/run_exp_d_surrogate.py
PYTHONPATH=. $PYTHON research/experiments/run_exp_e_optimization.py
PYTHONPATH=. $PYTHON research/experiments/generate_figures.py
```

### 3. Compile the IEEE LaTeX Manuscript

```bash
cd research/reports
pdflatex -interaction=nonstopmode paper.tex
bibtex paper
pdflatex -interaction=nonstopmode paper.tex
pdflatex -interaction=nonstopmode paper.tex
```
