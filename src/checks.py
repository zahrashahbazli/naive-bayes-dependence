# run before any experiment to prove the code and the theory are right
import json
import numpy as np
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from .bnb import BernoulliNBScratch
from .generate import Problem, sample, true_posterior
from .metrics import ece


def run_checks(verbose=True):
    res = {}
    prob = Problem()
    rng = np.random.default_rng(123)

    # our NB must match sklearn's BernoulliNB
    max_diff, pred_agree = 0.0, True
    for m in (0, 3, 10):
        X, y, _ = sample(prob, 3000, m, rng=rng)
        for a in (0.01, 0.1, 1.0, 10.0):
            ours = BernoulliNBScratch(a).fit(X, y)
            sk = BernoulliNB(alpha=a, force_alpha=True).fit(X, y)
            max_diff = max(max_diff, np.abs(ours.predict_proba(X) - sk.predict_proba(X)).max())
            pred_agree &= bool((ours.predict(X) == sk.predict(X)).all())
    res["sklearn_max_abs_prob_diff"] = float(max_diff)
    res["sklearn_predictions_identical"] = pred_agree

    # the derivation: NB with m copies = NB without copies + m * c_0
    X, y, extra = sample(prob, 3000, 0, rng=rng)
    errs = []
    for m in (1, 5, 10):
        Xm = np.hstack([X, np.repeat(X[:, [0]], m, axis=1)])
        for a in (0.1, 1.0):
            base = BernoulliNBScratch(a).fit(X, y)
            dup = BernoulliNBScratch(a).fit(Xm, y)
            contrib0 = base.feature_log_odds_contrib(X)[:, 0]
            predicted = base.log_odds(X) + m * contrib0
            errs.append(np.abs(dup.log_odds(Xm) - predicted).max())
    res["derivation_max_abs_logodds_err"] = float(max(errs))

    # the true posterior must itself be calibrated (ECE ~ 0)
    for mode, eps in (("copy", 0.0), ("copy", 0.3), ("latent", 0.0), ("latent", 0.2)):
        Xc, yc, _ = sample(prob, 200_000, 5, eps, mode, rng=rng)
        pt = true_posterior(prob, Xc, 5, eps, mode)
        res[f"truth_ece_{mode}_eps{eps}"] = ece(yc, pt)

    # 4. logistic regression splits x0's weight across the copies instead of double-counting
    X, y, _ = sample(prob, 20000, 0, rng=rng)
    w_single = LogisticRegression(C=1.0, max_iter=2000).fit(X, y).coef_[0][0]
    Xm = np.hstack([X, np.repeat(X[:, [0]], 5, axis=1)])
    w_dup = LogisticRegression(C=1.0, max_iter=2000).fit(Xm, y).coef_[0]
    res["lr_w0_no_copies"] = float(w_single)
    res["lr_w0_and_copies_with_5_copies"] = [float(v) for v in [w_dup[0]] + list(w_dup[-5:])]
    res["lr_sum_of_copy_weights"] = float(w_dup[0] + w_dup[-5:].sum())

    if verbose:
        print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_checks()