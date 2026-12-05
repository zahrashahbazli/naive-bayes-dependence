# Naive Bayes under Controlled Feature Dependence

CSCI4734 Machine Learning, Fall 2026, CRN 10551, Team 5:
Zahra Shahbazli (20509), Sabir Dadashli (14141), Ilham Jalilov (19812). Project topic 10.

## What is here

| Path | Contents |
|---|---|
| `src/bnb.py` | Bernoulli Naive Bayes from scratch (log space, Lidstone smoothing) |
| `src/generate.py` | Synthetic data with controlled dependence (copy and latent modes) and the exact Bayes posterior |
| `src/models.py` | All compared models: NB, scikit-learn NB, logistic regression, oracle and correlation-filter de-duplication, Platt and isotonic calibration |
| `src/metrics.py` | Accuracy, ROC AUC, log loss, Brier score, ECE, KL to the true posterior |
| `src/checks.py` | E0 correctness checks (matches sklearn, verifies the derivation, validates the true posterior) |
| `src/run.py` | Experiments E1–E6 with 10 seeds, writes `results/*.csv` and logs to MLflow |
| `src/plots.py` | Figures in `results/figures/` |
| `notebooks/01_derivation_checks.ipynb` | Derivation and checks |
| `notebooks/02_experiments.ipynb` | All results, tables and figures, plus the MLflow run list |
| `notebooks/03_demo.ipynb` | Live demo for the presentation |
| `results/` | Per-seed CSVs, `checks.json`, figures, `mlflow_runs.csv` (portable export of every MLflow run) |
| `report/` | Final report (.docx and .pdf) |
| `slides/` | Presentation (.pptx and .pdf), 10 slides |
| `AI_interaction_log.md` | Record of generative-AI use, as required by the syllabus |

## Reproduce

```bash
pip install -r requirements.txt
python -m src.checks      # E0: correctness checks
python -m src.run         # all experiments (about 1 minute on 2 cores)
python -m src.plots       # figures
mlflow ui --backend-store-uri sqlite:///results/mlflow.db
```

Run the commands from this folder. All randomness is seeded, so the numbers in the report are reproduced exactly.

### About MLflow

MLflow stores absolute file paths, so a tracking store made on one computer does not work on another. The store
(`results/mlflow.db` and `mlruns/`) is therefore not included. `python -m src.run` builds it on your computer in about a
minute, and it detects and replaces a store copied from somewhere else. To read the runs without running anything,
open `results/mlflow_runs.csv`.
