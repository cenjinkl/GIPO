# GIPO — Grey-Interval Policy Optimization

Reference implementation of the paper

> **Grey-Interval Policy Optimisation: Learning Whitening Weight Functions for Small-Sample Classification**
> *Grey Systems: Theory and Application* (Emerald)

GIPO identifies the whitening weight functions (WWFs) of a grey clustering model by reinforcement learning in which the observation, the action, the reward and the decision rule remain interval grey numbers throughout. The classical "whiten first, then learn" pipeline is recovered as the zero-greyness degenerate case (Proposition 5).

The complete proofs of Propositions 1–6 are in the Supplementary Material of the paper; this repository contains the algorithm, the baselines and every result file behind the reported tables and figures.

---

## Contents

- [Key ideas](#key-ideas)
- [Results at a glance](#results-at-a-glance)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data](#data)
- [Quick start](#quick-start)
- [Reproducing the tables and figures](#reproducing-the-tables-and-figures)
- [Configuration](#configuration)
- [Result files](#result-files)
- [Protocol notes](#protocol-notes)
- [Computational cost](#computational-cost)
- [Citation](#citation)
- [License](#license)

---

## Key ideas

**Four whitening leaks.** A pipeline that learns WWF parameters from data usually converts grey numbers into real numbers at four points: the observation, the reward, the exploration radius, and the decision rule. Each substitution is locally reasonable; together they replace every grey quantity by its midpoint.

**Grey Markov decision process.** The state carries an identification greyness `g_t` and a coefficient greyness `g_t^σ`; the action is an interval whose half-width is inherited from the state (`h_t = κ g_t`); the reward is an interval built from the empirical dispersion of the criterion; the transition contains a whitening law

```
g_{t+1} = g_min + (g_t − g_min) · exp(−η (ΔI_t + ν))
```

which is monotone with an explicit geometric rate.

**Interval value learning and gating.** Two generalised-advantage recursions run on the reward endpoints; an advantage whose sign the evidence does not determine is set to zero instead of being replaced by its midpoint.

**Lower-prevision decision rule.** The assigned class maximises the lower endpoint of its clustering coefficient, which coincides with the classical maximum-coefficient rule when the observation is white.

**Six propositions.** Exact interval whitening, reduction and dominance preservation, monotone geometric whitening, a bounded price of pessimism, the classical pipeline as a degenerate case, and Cauchy convergence of the parameter iterates. Proofs are in the paper's supplementary material.

---

## Results at a glance

White observation condition, mean over four datasets and ten seeds:

| Method | Mean test accuracy | Notes |
|---|---|---|
| Percentile heuristic (TG) | 0.810 | the practice the paper replaces |
| RL on whitened inputs (RL-G) | 0.903 | the pipeline the paper starts from |
| **GIPO** | **0.911** | interval grey numbers throughout |
| Differential evolution (DE-G) | 0.928 | strongest search-based alternative |

- Identifying WWFs is worth **9–12 accuracy points** on average over expert percentiles, several times the spread among the identification methods themselves.
- The reduction property is exact in **3,000 of 3,000** randomised configurations.
- The lower-prevision rule costs 0.7–3.2 points under symmetric measurement error and gains up to 2.0 points under one-sided error; whether it pays depends on the shape of the uncertainty (Section 6.9 of the paper).

The paper reports parity with the strongest search-based optimiser rather than an accuracy advantage; what it claims is the formulation, the guarantees and an interpretable uncertainty channel.

---

## Repository layout

```
.
├── greymdp/
│   ├── grey_numbers.py     interval grey arithmetic, kernel, width, greyness
│   ├── whitening.py        the three WWF shapes, exact interval extension
│   ├── classifier.py       grey clustering classifier, both decision rules
│   ├── data.py             dataset loading, leakage-free splitting
│   ├── env.py              the grey Markov decision process
│   ├── policy.py           interval GAE, significance gate, grey PPO
│   ├── baselines.py        TG, PSO, GWO, DE and the submitted RL pipeline
│   ├── experiments.py      experiment drivers (CLI)
│   ├── asym.py             one-sided measurement error
│   ├── asymq.py            intermediate asymmetry (truth at three quarters)
│   ├── reference.py        random forest, gradient boosting, SVM reference fits
│   ├── analysis.py         statistical tests and table generation
│   ├── stats.py            Wilcoxon, Friedman, Nemenyi helpers
│   ├── plots.py            figures
│   ├── results/            every JSON record behind the paper
│   └── figures/            rendered figures (600 dpi)
├── iris.csv
├── wine.csv
├── banknote_authentication.csv
├── ai4i2020.csv
└── README.md
```

The four CSV files sit next to the `greymdp` package; `data.py` looks for them in the package directory and its parent, so the working directory does not matter as long as the layout above is preserved.

---

## Installation

Python 3.10 or newer. The code was developed and tested with:

```
Python  3.13
torch   2.13
numpy   2.4
scipy   1.17
pandas  3.0
scikit-learn 1.8
matplotlib 3.10
```

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy pandas scipy scikit-learn torch matplotlib
```

No GPU is required; every experiment in the paper was run on a single CPU thread.

---

## Data

| Dataset | Rows used | Features | Classes | Source |
|---|---|---|---|---|
| Iris | 150 | 4 | 3 | UCI Machine Learning Repository |
| Wine | 178 | 13 | 3 | UCI Machine Learning Repository |
| Banknote | 150 (stratified subsample of 1,372) | 4 | 2 | UCI Machine Learning Repository |
| AI4I 2020 | 200 (stratified subsample of 10,000) | 5 | 2 | UCI Machine Learning Repository |

The four CSV files in this repository are the exact files the experiments read. Subsamples are drawn with the seed of the run, so every partition can be reconstructed from `(dataset, seed)`.

---

## Quick start

Check that the package imports and the data resolve:

```bash
python -c "from greymdp.data import prepare; d = prepare('iris', 42); print(d['X_tr'].shape, d['X_te'].shape)"
```

Run the main comparison on one dataset (ten seeds, white condition):

```bash
python -m greymdp.experiments main --dataset iris --seeds 42-51 --delta 0.0
```

Add the grey observation condition (`δ = 0.05`):

```bash
python -m greymdp.experiments main --dataset iris --seeds 42-51 --delta 0.05
```

Run all four datasets and both conditions:

```bash
# bash
for ds in iris wine banknote fault; do
  python -m greymdp.experiments main --dataset $ds --seeds 42-51 --delta 0.0
  python -m greymdp.experiments main --dataset $ds --seeds 42-51 --delta 0.05
done
```

```powershell
# PowerShell
foreach ($ds in "iris","wine","banknote","fault") {
  python -m greymdp.experiments main --dataset $ds --seeds 42-51 --delta 0.0
  python -m greymdp.experiments main --dataset $ds --seeds 42-51 --delta 0.05
}
```

Statistical tests and tables:

```bash
python -m greymdp.analysis
```

Figures:

```bash
python -m greymdp.plots
```

---

## Reproducing the tables and figures

| Paper item | Command | Output |
|---|---|---|
| Table 5, white block | `python -m greymdp.experiments main --dataset <ds> --delta 0.0` | `results/main_<ds>_d000.json` |
| Table 5, grey block | `python -m greymdp.experiments main --dataset <ds> --delta 0.05` | `results/main_<ds>_d005.json` |
| Table 5, reference classifiers | `python -m greymdp.reference` | `results/ref_<ds>.json` |
| Table 6, criterion test | included: differential evolution on `R` and on `R⁻`, identical budget, ten seeds | `results/criterion_de_<ds>.json` |
| Table 7, component ablation | `python -m greymdp.experiments ablation --dataset <ds>` | `results/ablation_<ds>.json` |
| Table 8, one-sided error | `python -m greymdp.asym iris wine banknote fault` | `results/asym_<ds>.json` |
| §6.9, intermediate asymmetry | `python -m greymdp.asymq iris wine banknote fault` | `results/asymq_<ds>.json` |
| Figure 2, dot plot | `python -m greymdp.experiments main ...` then `python -m greymdp.plots` | `figures/fig3_main.png` |
| Figure 3, whitening trace | `python -m greymdp.experiments main --dataset iris --delta 0.05` then `python -m greymdp.plots` | `figures/fig2_whitening.png` |
| Figure 4, greyness sweep | `python -m greymdp.experiments noise --dataset <ds>` | `results/noise_<ds>.json`, `figures/fig5_greyness.png` |
| Figure 5, learned WWFs | `python -m greymdp.experiments interpret --dataset iris` | `results/interpret_iris.json`, `figures/fig7_wwf.png` |
| §6.6, reduction check | `python -m greymdp.experiments reduction` | `results/reduction_check.json` |
| §6.7, selective prediction | `python -m greymdp.experiments selective --dataset <ds>` | `results/selective_<ds>.json` |

`<ds>` is one of `iris`, `wine`, `banknote`, `fault`. Every file listed above is included in `greymdp/results/`, so the tables and figures can be rebuilt without re-running the experiments.

Two practical notes:

- `experiments main` trains nine methods per seed and takes a few minutes per dataset on CPU; most of that time is the two policy-gradient methods.
- `plots.py` reads `results/` and writes to `figures/`; it skips a figure with a message if the corresponding result file is missing.

---

## Configuration

The same configuration is used for every dataset (Table 4 of the paper):

| Parameter | Symbol | Value |
|---|---|---|
| Exploration unit | κ | 0.20 |
| Initial greyness | g₀ | 1.00 |
| Greyness floor | g_min | 0.05 |
| Whitening rate | η | 1.20 |
| Background whitening | ν | 0.04 |
| Pessimism coefficient | λ | 0.20 |
| Reward weights | ω_b, ω_g, ω_s, ω_ψ | 0.80, 4.00, 0.30, 0.10 |
| Discount | γ | 0.97 |
| GAE parameter | λ_GAE | 0.95 |
| PPO clip | ε | 0.20 |
| PPO epochs per batch | — | 6 |
| Value coefficient | λ_v | 0.50 |
| Entropy coefficient | β | 0.02 |
| Base step size | η⁰ | 8 × 10⁻⁴ (decay 0.995) |
| Gradient clip | — | 0.5 |
| Minibatch | — | 256 |
| Hidden width | — | 192 × 2 (layer normalised) |
| Episode length | H | 40 |
| Iterations × trajectories | — | 120 × 2 (9,600 environment steps) |
| Restarts | — | 2, selected on the pessimistic criterion |
| Inner folds / holdout / test | — | 5 / 0.30 / 0.30 |
| Seeds | — | 42–51 |

Metaheuristic baselines use a fixed budget of 30 individuals × 80 generations (2,400 evaluations); differential evolution with `F = 0.6`, `CR = 0.9`, particle swarm with `w = 0.72`, `c₁ = c₂ = 1.49`, grey wolf with the standard linearly decreasing `a: 2 → 0`.

---

## Result files

Every experiment writes a JSON array with one record per (method, seed). The fields are:

| Field | Meaning |
|---|---|
| `method`, `seed` | identifier |
| `acc`, `f1`, `auc` | test accuracy, macro-F1, ROC AUC |
| `acc@δ` | test accuracy when the reported interval widens (keys `acc@0.0`, `acc@0.02`, …) |
| `cv_acc` | cross-validated accuracy on the inner training partition |
| `gen_gap` | absolute gap between `cv_acc` and `acc` |
| `rho`, `best_pess` | dispersion used by the grey reward, pessimistic objective value |
| `g_final`, `g_trace` | identification greyness at the end of training and its trajectory |
| `identified_frac` | fraction of samples whose advantage sign the evidence determines |
| `u` | the selected parameter vector (WWF breakpoints, weights, biases) |
| `time` | wall-clock seconds |

---

## Protocol notes

- The min–max scaler and SMOTE are fitted on the training partition only, after the split; the test partition is never used for selection.
- Each dataset is split once per seed into 70 % training and 30 % test; a further 70/30 split of the training partition provides the inner holdout used by the agent's reward.
- Model selection uses the inner holdout only; the test partition of each seed is evaluated exactly once.
- All randomness is seeded from `(dataset, seed)`, including subsampling, splitting, cross-validation folds and network initialisation.
- Statistical comparisons use paired Wilcoxon signed-rank tests over the ten seeds, with Friedman/Nemenyi for the cross-dataset omnibus test.

---

## Computational cost

A single GIPO run (2 restarts × 120 iterations × 2 trajectories) takes 45–85 seconds on one CPU core, depending on the dimension of the parameter vector (23 for Banknote, 121 for Wine). A metaheuristic run takes 2–7 seconds. The full experimental grid of the paper is a few CPU-hours.

---

## Citation

If you use this code, please cite the paper:

```bibtex
@article{gipo2026,
  title   = {Grey-Interval Policy Optimisation: Learning Whitening Weight Functions
             for Small-Sample Classification},
  journal = {Grey Systems: Theory and Application},
  year    = {2026},
  note    = {Manuscript}
}
```

Please fill in the author names, volume and DOI once the paper is published.

---

## License

Released under the MIT License. If you use the code in academic work, please cite the paper.
