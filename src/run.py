# Runs all experiments (10 seeds each), saves results/*.csv and logs to MLflow.
import sys, os, json, time
import numpy as np
import pandas as pd
import mlflow
from joblib import Parallel, delayed

from .generate import Problem, sample, true_posterior
from .metrics import all_metrics, accuracy, log_loss
from .models import run_models
from .bnb import BernoulliNBScratch
from .checks import run_checks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SEEDS = list(range(10))
# default setting; each experiment changes one or two of these
DEFAULT = dict(n_train=2000, n_val=1000, n_test=10000, m=5, eps=0.0, mode="copy", alpha=1.0, prior=0.5)


# one setting + one seed: new train/val/test data, fit every model, score vs the truth
def one_run(setting, seed, which):
    s = {**DEFAULT, **setting}
    prob = Problem(prior=s["prior"])
    rng = np.random.default_rng(10_000 * seed + 7)
    Xtr, ytr, extra = sample(prob, s["n_train"], s["m"], s["eps"], s["mode"], rng)
    Xva, yva, _ = sample(prob, s["n_val"], s["m"], s["eps"], s["mode"], rng)
    Xte, yte, _ = sample(prob, s["n_test"], s["m"], s["eps"], s["mode"], rng)
    pt = true_posterior(prob, Xte, s["m"], s["eps"], s["mode"])
    preds, info = run_models(Xtr, ytr, Xva, yva, Xte, extra, alpha=s["alpha"], which=which)
    preds["bayes"] = pt
    rows = []
    for name, p in preds.items():
        rows.append({**s, "seed": seed, "model": name, **all_metrics(yte, p, pt),
                     "lr_C": info.get("lr_C"), "corr_kept": info.get("corr_kept")})
    return rows


# pick alpha on validation by accuracy vs by log loss -> different answers
def alpha_tuning_run(m, seed, alphas):
    s = {**DEFAULT, "m": m}
    prob = Problem()
    rng = np.random.default_rng(10_000 * seed + 7)
    Xtr, ytr, _ = sample(prob, s["n_train"], m, 0.0, "copy", rng)
    Xva, yva, _ = sample(prob, s["n_val"], m, 0.0, "copy", rng)
    Xte, yte, _ = sample(prob, s["n_test"], m, 0.0, "copy", rng)
    pt = true_posterior(prob, Xte, m, 0.0, "copy")
    scores = []
    for a in alphas:
        nb = BernoulliNBScratch(a).fit(Xtr, ytr)
        pv = nb.predict_proba(Xva)[:, 1]
        scores.append((a, accuracy(yva, pv), log_loss(yva, pv), nb))
    by_acc = max(scores, key=lambda t: t[1])
    by_ll = min(scores, key=lambda t: t[2])
    rows = []
    for crit, (a, _, _, nb) in (("val_accuracy", by_acc), ("val_log_loss", by_ll)):
        p = nb.predict_proba(Xte)[:, 1]
        rows.append({"m": m, "seed": seed, "criterion": crit, "alpha": a, **all_metrics(yte, p, pt)})
    return rows


# E1 copies, E2 dependence strength, E3 data size, E4 smoothing, E5 calibration, E6 imbalance
def experiments():
    ALL = ("nb", "nb_sklearn", "lr", "nb_oracle", "nb_corr", "nb_platt", "nb_isotonic")
    CORE = ("nb", "lr", "nb_oracle", "nb_corr")
    E = {}
    E["E1_duplicates"] = ([{"m": m} for m in range(0, 11)], ALL)
    E["E2_dependence_copy"] = ([{"eps": e, "mode": "copy"} for e in (0, .1, .2, .3, .5, .7, 1.0)], CORE + ("nb_platt",))
    E["E2_dependence_latent"] = ([{"eps": e, "mode": "latent"} for e in (0, .05, .1, .2, .3, .4, .5)], CORE + ("nb_platt",))
    E["E3_sample_size"] = ([{"n_train": n} for n in (100, 200, 500, 1000, 2000, 5000, 10000)],
                           ("nb", "lr", "nb_oracle", "nb_platt", "nb_isotonic"))
    E["E4_smoothing"] = ([{"alpha": a, "m": m} for m in (0, 5, 10) for a in (0.01, 0.03, 0.1, 0.3, 1, 3, 10)], ("nb",))
    E["E5_calibration"] = ([{"m": m, "n_train": n} for m in (0, 2, 5, 10) for n in (200, 1000, 5000)],
                           ("nb", "lr", "nb_platt", "nb_isotonic"))
    E["E6_imbalance"] = ([{"prior": p} for p in (0.5, 0.3, 0.2, 0.1)], ("nb", "lr", "nb_oracle", "nb_platt"))
    return E


METRICS = ["accuracy", "auc", "log_loss", "brier", "ece", "kl_truth", "overconf"]


def main(selected=None):
    os.makedirs(RES, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + os.path.join(RES, "mlflow.db"))
    mlflow.set_experiment("naive_bayes_feature_dependence")

    # MLflow: one parent run per experiment, one nested run per setting
    if not selected or "E0" in selected:
        with mlflow.start_run(run_name="E0_checks"):
            chk = run_checks(verbose=False)
            mlflow.log_dict(chk, "checks.json")
            for k, v in chk.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    mlflow.log_metric(k, v)
            json.dump(chk, open(os.path.join(RES, "checks.json"), "w"), indent=2)

    for name, (settings, which) in experiments().items():
        if selected and not any(name.startswith(s) for s in selected):
            continue
        t0 = time.time()
        # run all settings x seeds in parallel
        rows = Parallel(n_jobs=-1)(delayed(one_run)(s, seed, which) for s in settings for seed in SEEDS)
        df = pd.DataFrame([r for rr in rows for r in rr])
        path = os.path.join(RES, f"{name}.csv")
        df.to_csv(path, index=False)
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"seeds": len(SEEDS), "models": ",".join(which), **{f"default_{k}": v for k, v in DEFAULT.items()}})
            mlflow.log_artifact(path)
            for s in settings:
                tag = "_".join(f"{k}={v}" for k, v in s.items())
                with mlflow.start_run(run_name=f"{name}[{tag}]", nested=True):
                    mlflow.log_params({**DEFAULT, **s})
                    sub = df
                    for k, v in s.items():
                        sub = sub[sub[k] == v]
                    agg = sub.groupby("model")[METRICS].agg(["mean", "std"])
                    for model in agg.index:
                        for met in METRICS:
                            mlflow.log_metric(f"{model}.{met}.mean", agg.loc[model, (met, "mean")])
                            mlflow.log_metric(f"{model}.{met}.std", agg.loc[model, (met, "std")])
        print(f"{name}: {len(df)} rows in {time.time()-t0:.1f}s")

    if not selected or "E4" in selected or "E4b" in selected:
        alphas = (0.01, 0.03, 0.1, 0.3, 1, 3, 10)
        rows = Parallel(n_jobs=-1)(delayed(alpha_tuning_run)(m, seed, alphas) for m in (0, 5, 10) for seed in SEEDS)
        df = pd.DataFrame([r for rr in rows for r in rr])
        path = os.path.join(RES, "E4b_alpha_selection.csv")
        df.to_csv(path, index=False)
        with mlflow.start_run(run_name="E4b_alpha_selection"):
            mlflow.log_artifact(path)
            agg = df.groupby(["m", "criterion"])[["alpha", "accuracy", "log_loss"]].mean()
            for (m, c), r in agg.iterrows():
                for k, v in r.items():
                    mlflow.log_metric(f"m{m}.{c}.{k}", v)
        print("E4b done")


    # Export MLflow runs for analysis in the experiments notebook.
    experiment = mlflow.get_experiment_by_name(
        "naive_bayes_feature_dependence"
    )

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id]
    )

    export_path = os.path.join(RES, "mlflow_runs.csv")
    runs.to_csv(export_path, index=False)

    print(f"MLflow runs exported: {len(runs)} rows")


if __name__ == "__main__":
    main(sys.argv[1:] or None)