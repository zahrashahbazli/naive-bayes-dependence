# Makes all figures from results/*.csv into results/figures/
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .generate import Problem, sample, true_posterior
from .bnb import BernoulliNBScratch
from .models import fit_lr
from .metrics import reliability_curve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")

# fixed colour per model so it is the same in every figure
STYLE = {
    "bayes":       dict(color="#666666", ls="--", label="Bayes (true posterior)"),
    "nb":          dict(color="#257de0", ls="-",  label="Naive Bayes"),
    "lr":          dict(color="#f47230", ls="-",  label="Logistic regression"),
    "nb_oracle":   dict(color="#00b894", ls="-",  label="NB, extra features removed"),
    "nb_corr":     dict(color="#008a17", ls=":",  label="NB, corr. filter τ=0.8"),
    "nb_platt":    dict(color="#6a4ce2", ls="-",  label="NB + Platt"),
    "nb_isotonic": dict(color="#ec4647", ls="-",  label="NB + isotonic"),
}
NAMES = {"accuracy": "Accuracy", "log_loss": "Log loss", "ece": "ECE",
         "kl_truth": "KL to true posterior", "auc": "ROC AUC", "brier": "Brier score"}


def _style():
    plt.rcParams.update({
        "figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
        "xtick.color": "#444444", "ytick.color": "#444444",
    })


# mean line + shaded band of +-1 std over seeds
def _lines(ax, df, x, metric, models, logx=False):
    for mdl in models:
        d = df[df.model == mdl].groupby(x)[metric].agg(["mean", "std"]).reset_index()
        st = STYLE[mdl]
        ax.plot(d[x], d["mean"], color=st["color"], ls=st["ls"], lw=2, marker="o", ms=4, label=st["label"])
        ax.fill_between(d[x], d["mean"] - d["std"], d["mean"] + d["std"], color=st["color"], alpha=0.12, lw=0)
    if logx:
        ax.set_xscale("log")
    ax.set_ylabel(NAMES.get(metric, metric))


def fig_duplicates():
    df = pd.read_csv(os.path.join(RES, "E1_duplicates.csv"))
    models = ["bayes", "nb", "lr", "nb_oracle", "nb_platt", "nb_isotonic"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, met in zip(axes, ["accuracy", "log_loss", "ece"]):
        _lines(ax, df, "m", met, models)
        ax.set_xlabel("number of duplicated copies m")
    axes[1].axhline(np.log(2), color="#999999", lw=1, ls=":")
    axes[1].text(10, np.log(2) + 0.05, "coin flip (ln 2)", ha="right", fontsize=8, color="#666666")
    axes[0].set_title("Accuracy drops, then plateaus at 0.80")
    axes[1].set_title("Log loss grows linearly in m")
    axes[2].set_title("Calibration error saturates")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.04), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(FIG, "fig1_duplicates.png"), bbox_inches="tight")
    plt.close(fig)


def _single_run(m, n=5000, seed=0, eps=0.0, mode="copy"):
    prob = Problem()
    rng = np.random.default_rng(seed)
    Xtr, ytr, _ = sample(prob, n, m, eps, mode, rng)
    Xva, yva, _ = sample(prob, 1000, m, eps, mode, rng)
    Xte, yte, _ = sample(prob, 20000, m, eps, mode, rng)
    pt = true_posterior(prob, Xte, m, eps, mode)
    nb = BernoulliNBScratch(1.0).fit(Xtr, ytr)
    lr, _ = fit_lr(Xtr, ytr, Xva, yva)
    return yte, pt, nb.predict_proba(Xte)[:, 1], lr.predict_proba(Xte)[:, 1]


# fig 2: reliability diagrams + NB log-odds vs true log-odds (shows the m*c_0 shift)
def fig_reliability_and_logodds():
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    lg = lambda p: np.log(np.clip(p, 1e-12, 1) / np.clip(1 - p, 1e-12, 1))
    for i, m in enumerate((0, 5)):
        y, pt, pnb, plr = _single_run(m)
        ax = axes[i]
        ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--")
        for p, k in ((pnb, "nb"), (plr, "lr")):
            c, f, _ = reliability_curve(y, p, 10)
            ax.plot(c, f, marker="o", ms=5, lw=2, color=STYLE[k]["color"], label=STYLE[k]["label"])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("predicted P(y=1)"); ax.set_ylabel("observed frequency")
        ax.set_title(f"Reliability, m = {m}")
        ax.legend(fontsize=8, loc="upper left")
        ax = axes[2 + i]
        idx = np.random.default_rng(1).choice(len(pt), 3000, replace=False)
        ax.scatter(lg(pt[idx]), lg(pnb[idx]), s=9, color=STYLE["nb"]["color"], alpha=0.35,
                   edgecolors="none", label="Naive Bayes")
        lim = max(12, 1.05 * np.max(np.abs(lg(pnb[idx]))))
        ax.plot([-lim, lim], [-lim, lim], color="#999999", lw=1, ls="--")
        xlim = max(6, 1.05 * np.max(np.abs(lg(pt[idx]))))
        ax.set_xlim(-xlim, xlim); ax.set_ylim(-lim, lim)
        ax.set_xlabel("true log-odds"); ax.set_ylabel("NB log-odds")
        ax.set_title(f"NB vs true log-odds, m = {m}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_reliability_logodds.png"), bbox_inches="tight")
    plt.close(fig)


def fig_dependence():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    models = ["nb", "lr", "nb_oracle", "nb_corr", "nb_platt"]
    for ax, mode, title, xl in ((axes[0], "copy", "Redundant copies (no new information)", "replacement prob. ε  (0 = exact copy, 1 = independent noise)"),
                                (axes[1], "latent", "Noisy views of a latent cause (some new information)", "flip prob. ε  (0 = exact copy, 0.5 = uninformative)")):
        df = pd.read_csv(os.path.join(RES, f"E2_dependence_{mode}.csv"))
        _lines(ax, df, "eps", "kl_truth", models)
        ax.set_title(title, fontsize=10); ax.set_xlabel(xl, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.05), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, "fig3_dependence.png"), bbox_inches="tight")
    plt.close(fig)


def fig_sample_size():
    df = pd.read_csv(os.path.join(RES, "E3_sample_size.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    models = ["nb", "lr", "nb_oracle", "nb_platt", "nb_isotonic"]
    for ax, met in zip(axes, ["accuracy", "kl_truth"]):
        _lines(ax, df, "n_train", met, models + (["bayes"] if met == "accuracy" else []), logx=True)
        ax.set_xlabel("training set size n (log scale)")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("KL to true posterior (log scale)")
    axes[0].set_title("More data does not fix NB (m = 5)")
    axes[1].set_title("NB error is bias, not variance")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.05), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, "fig4_sample_size.png"), bbox_inches="tight")
    plt.close(fig)


def fig_smoothing_and_imbalance():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    df = pd.read_csv(os.path.join(RES, "E4_smoothing.csv"))
    cols = {0: "#257de0", 5: "#f47230", 10: "#6a4ce2"}
    ax = axes[0]
    for m in (0, 5, 10):
        d = df[(df.m == m) & (df.model == "nb")].groupby("alpha")["log_loss"].agg(["mean", "std"]).reset_index()
        ax.plot(d.alpha, d["mean"], marker="o", ms=4, lw=2, color=cols[m], label=f"m = {m}")
        ax.fill_between(d.alpha, d["mean"] - d["std"], d["mean"] + d["std"], color=cols[m], alpha=0.12, lw=0)
    ax.set_xscale("log"); ax.set_xlabel("smoothing α (log scale)"); ax.set_ylabel("Log loss")
    ax.set_title("Smoothing barely helps (n = 2000)"); ax.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(0.02, 0.6))
    ax = axes[1]
    df = pd.read_csv(os.path.join(RES, "E6_imbalance.csv"))
    _lines(ax, df, "prior", "accuracy", ["bayes", "nb", "lr", "nb_oracle", "nb_platt"])
    ax.set_xlabel("positive class prior P(y=1)"); ax.set_title("Duplicated evidence overrides the prior (m = 5)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_smoothing_imbalance.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    _style()
    fig_duplicates(); fig_reliability_and_logodds(); fig_dependence()
    fig_sample_size(); fig_smoothing_and_imbalance()
    print(sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()