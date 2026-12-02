# All models we compare. run_models returns P(y=1|x) on the test set for each one.
import warnings
import numpy as np
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from .bnb import BernoulliNBScratch
from .metrics import log_loss

warnings.filterwarnings("ignore")


# realistic de-duplication: drop a column if |corr| > tau with one we already kept
# (no knowledge of which columns are copies)
def corr_dedup_columns(X, tau=0.8):
    Xf = X.astype(float)
    sd = Xf.std(axis=0)
    C = np.corrcoef(Xf, rowvar=False)
    C[np.isnan(C)] = 0
    keep = []
    for j in range(X.shape[1]):
        if sd[j] == 0:
            continue
        if all(abs(C[j, k]) <= tau for k in keep):
            keep.append(j)
    return keep


# L2 logistic regression, C picked by validation log loss
def fit_lr(Xtr, ytr, Xva, yva, Cs=(0.01, 0.1, 1.0, 10.0)):
    best = None
    for C in Cs:
        m = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)
        ll = log_loss(yva, m.predict_proba(Xva)[:, 1])
        if best is None or ll < best[0]:
            best = (ll, C, m)
    return best[2], best[1]


def run_models(Xtr, ytr, Xva, yva, Xte, extra_cols, alpha=1.0, tau=0.8,
               which=("nb", "nb_sklearn", "lr", "nb_oracle", "nb_corr", "nb_platt", "nb_isotonic")):
    out, info = {}, {}
    base_cols = [j for j in range(Xtr.shape[1]) if j not in set(extra_cols)]
    if "nb" in which:
        out["nb"] = BernoulliNBScratch(alpha).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    if "nb_sklearn" in which:
        out["nb_sklearn"] = BernoulliNB(alpha=alpha, force_alpha=True).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    if "lr" in which:
        m, C = fit_lr(Xtr, ytr, Xva, yva)
        out["lr"] = m.predict_proba(Xte)[:, 1]
        info["lr_C"] = C
        info["lr_coef"] = m.coef_[0]
    # we KNOW which columns are copies and remove them (best case for de-duplication)
    if "nb_oracle" in which:
        out["nb_oracle"] = BernoulliNBScratch(alpha).fit(Xtr[:, base_cols], ytr).predict_proba(Xte[:, base_cols])[:, 1]
    if "nb_corr" in which:
        keep = corr_dedup_columns(Xtr, tau)
        info["corr_kept"] = len(keep)
        out["nb_corr"] = BernoulliNBScratch(alpha).fit(Xtr[:, keep], ytr).predict_proba(Xte[:, keep])[:, 1]
    # 5-fold on the training set, test data never used
    if "nb_platt" in which:
        cal = CalibratedClassifierCV(BernoulliNB(alpha=alpha, force_alpha=True), method="sigmoid", cv=5)
        out["nb_platt"] = cal.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    if "nb_isotonic" in which:
        cal = CalibratedClassifierCV(BernoulliNB(alpha=alpha, force_alpha=True), method="isotonic", cv=5)
        out["nb_isotonic"] = cal.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return out, info