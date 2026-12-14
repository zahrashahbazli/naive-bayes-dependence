
# Naive Bayes under Controlled Feature Dependence

CSCI4734 Machine Learning, Fall 2026, CRN 10551, Team 5:
Zahra Shahbazli (20509), Sabir Dadashli (14141), Ilham Jalilov (19812).
Project topic 10.

## Project Overview

This project investigates how violations of the conditional independence
assumption affect Bernoulli Naive Bayes. Synthetic binary datasets are
generated with controlled feature dependence and duplicated informative
features.

We examine how feature dependence, training sample size, smoothing,
and class imbalance affect classification accuracy, probability
estimation, and calibration.

Bernoulli Naive Bayes is implemented from scratch and compared with
scikit-learn's implementation, logistic regression, feature removal
baselines, and calibration methods. The exact Bayes posterior is used
as a theoretical benchmark.

## Repository Structure

| Path | Contents |
|---|---|
| `src/bnb.py` | Bernoulli Naive Bayes from scratch using log-space calculations and Lidstone smoothing |
| `src/generate.py` | Synthetic data generation with controlled dependence (copy and latent modes) and the exact Bayes posterior |
| `src/models.py` | Compared models: Naive Bayes, scikit-learn NB, logistic regression, oracle and correlation-filter feature removal, Platt and isotonic calibration |
| `src/metrics.py` | Accuracy, ROC AUC, log loss, Brier score, ECE, and KL divergence to the true posterior |
| `src/checks.py` | E0 correctness checks: scikit-learn agreement, log-odds derivation, posterior calibration, logistic regression weights, and estimation versus duplication error |
| `src/run.py` | Experiment execution, result storage, MLflow tracking, and CSV export of recorded runs |
| `src/plots.py` | Generation of figures in `results/figures/` |
| `notebooks/01_derivation_checks.ipynb` | Mathematical derivation and correctness checks |
| `notebooks/02_experiments.ipynb` | Experimental results, tables, figures, and MLflow run list |
| `notebooks/03_demo.ipynb` | Live demonstration for the presentation |
| `notebooks/04_data_analysis.ipynb` | Exploratory data analysis and conditional dependence plots |
| `results/figures/eda_*.png` | Feature distributions, conditional correlations and dependence |
| `results/` | Per-seed experimental CSVs, `checks.json`, figures, and `mlflow_runs.csv` |
| `requirements.txt` | Required Python dependencies |

## Experiments

The main experiments are repeated across 10 random seeds.

| Experiment | Description |
|---|---|
| E0 | Mathematical and implementation correctness checks |
| E1 | Effect of duplicating an informative feature |
| E2 (Copy) | Effect of conditional dependence using the copy mechanism |
| E2 (Latent) | Effect of conditional dependence using the latent mechanism |
| E3 | Effect of training sample size |
| E4 | Effect of Lidstone smoothing |
| E4b | Selection of the smoothing parameter |
| E5 | Effect of probability calibration methods |
| E6 | Effect of class imbalance |

## Evaluation Metrics

The models are evaluated using the following metrics:

- Accuracy
- ROC AUC
- Log loss
- Brier score
- Expected Calibration Error (ECE)
- KL divergence to the exact Bayes posterior

These metrics allow us to evaluate both classification performance
and the reliability of predicted probabilities.

## Reproduce the Results

Run all commands from the repository root.

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run correctness checks

```bash
python -m src.checks
```

The checks verify:

- Agreement between our implementation and scikit-learn.
- The mathematical derivation of duplicated-feature log-odds.
- Calibration of the exact Bayes posterior.
- Logistic regression weight distribution across duplicated features.
- Estimation and duplication errors at different training sample sizes.

### 3. Run all experiments

```bash
python -m src.run
```

This runs the experiments, saves the numerical results, records
experiment information in MLflow, and exports the recorded runs to
`results/mlflow_runs.csv`.

Individual experiments can also be executed separately. For example:

```bash
python -m src.run E1
```

To update the saved correctness checks:

```bash
python -m src.run E0
```

### 4. Generate figures

```bash
python -m src.plots
```

The generated figures are saved in `results/figures/`.

### 5. Open the MLflow interface

```bash
mlflow ui --backend-store-uri sqlite:///results/mlflow.db
```

Open `http://localhost:5000` in a web browser to inspect the
recorded experiments.

Fixed random seeds are used to ensure reproducibility. Minor
numerical differences may occur across platforms and library versions.

## About MLflow

MLflow is used to track experiment parameters, evaluation metrics,
and artifacts. Experiments are organized using parent runs and
nested runs for individual experimental settings.

The local tracking database is created automatically in
`results/mlflow.db` when running `python -m src.run`.

The tracking database and local artifact directory are not included
in the repository to avoid machine-specific path issues.

A portable export of the recorded runs is available in
`results/mlflow_runs.csv`, which can be inspected without starting
MLflow.

Running experiments multiple times adds new runs to the existing
tracking database.

## Key Findings

- Duplicating informative features causes Naive Bayes to count
  the same evidence multiple times, resulting in overconfident
  probability estimates.
- Classification accuracy can remain relatively high even when
  probability calibration deteriorates substantially.
- Increasing the training sample size reduces parameter estimation
  error but does not eliminate the effects of conditional dependence.
- Logistic regression learns feature weights jointly and can
  distribute weight across identical features.
- Feature removal and probability calibration can reduce the
  negative effects of dependence, although their effectiveness
  depends on the underlying dependence mechanism.

The results demonstrate why classification accuracy alone is
insufficient when reliable probability estimates are required.

## Scope and interpretation

The optional real-world dataset experiment was not performed; the study focuses on controlled synthetic data with a known exact posterior. Main experiments use alpha = 1 as a fixed reference: E4 shows smoothing has little effect on the structural duplication error. E4b is a separate sensitivity and validation-selection experiment. Accuracy ties do not establish a uniquely optimal alpha; the log-loss choice at the upper grid boundary for duplicated features does not establish a global optimum. In latent mode, removing extra features can discard genuine information and is not an oracle posterior.

For a fresh MLflow export, move any existing `results/mlflow.db` and `mlruns/` to a backup location, then run `python -m src.run` once. The exported CSV is a historical record; artifact paths from another machine are not portable.
