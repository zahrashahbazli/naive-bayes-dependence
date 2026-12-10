# Run before any experiment to verify the implementation and theory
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

    # Our NB must match sklearn's BernoulliNB
    max_diff, pred_agree = 0.0, True

    for m in (0, 3, 10):
        X, y, _ = sample(prob, 3000, m, rng=rng)

        for a in (0.01, 0.1, 1.0, 10.0):
            ours = BernoulliNBScratch(a).fit(X, y)
            sk = BernoulliNB(alpha=a, force_alpha=True).fit(X, y)

            max_diff = max(
                max_diff,
                np.abs(
                    ours.predict_proba(X) - sk.predict_proba(X)
                ).max()
            )

            pred_agree &= bool(
                (ours.predict(X) == sk.predict(X)).all()
            )

    res["sklearn_max_abs_prob_diff"] = float(max_diff)
    res["sklearn_predictions_identical"] = pred_agree

    # Verify the log-odds derivation for duplicated features
    X, y, extra = sample(prob, 3000, 0, rng=rng)
    errs = []

    for m in (1, 5, 10):
        Xm = np.hstack([
            X, np.repeat(X[:, [0]], m, axis=1)
        ])

        for a in (0.1, 1.0):
            base = BernoulliNBScratch(a).fit(X, y)
            dup = BernoulliNBScratch(a).fit(Xm, y)

            contrib0 = base.feature_log_odds_contrib(X)[:, 0]
            predicted = base.log_odds(X) + m * contrib0

            errs.append(
                np.abs(dup.log_odds(Xm) - predicted).max()
            )

    res["derivation_max_abs_logodds_err"] = float(max(errs))

    # Check that the true posterior is calibrated
    for mode, eps in (
        ("copy", 0.0),
        ("copy", 0.3),
        ("latent", 0.0),
        ("latent", 0.2)
    ):
        Xc, yc, _ = sample(
            prob, 200_000, 5, eps, mode, rng=rng
        )

        pt = true_posterior(prob, Xc, 5, eps, mode)
        res[f"truth_ece_{mode}_eps{eps}"] = ece(yc, pt)

    # Check how logistic regression distributes weights across copies
    X, y, _ = sample(prob, 20000, 0, rng=rng)

    w_single = LogisticRegression(
        C=1.0, max_iter=2000
    ).fit(X, y).coef_[0][0]

    Xm = np.hstack([
        X, np.repeat(X[:, [0]], 5, axis=1)
    ])

    w_dup = LogisticRegression(
        C=1.0, max_iter=2000
    ).fit(Xm, y).coef_[0]

    res["lr_w0_no_copies"] = float(w_single)

    res["lr_w0_and_copies_with_5_copies"] = [
        float(v) for v in [w_dup[0]] + list(w_dup[-5:])
    ]

    res["lr_sum_of_copy_weights"] = float(
        w_dup[0] + w_dup[-5:].sum()
    )

    # Check how estimation and duplication errors change with training size
    check_rng = np.random.default_rng(42)
    m = 5

    X_test, _, _ = sample(prob, 20000, 0, rng=check_rng)

    p_true = true_posterior(prob, X_test, 0)
    p_true = np.clip(p_true, 1e-15, 1 - 1e-15)

    true_logodds = np.log(p_true) - np.log1p(-p_true)

    for n in (200, 2000, 10000):
        X_train, y_train, _ = sample(
            prob, n, 0, rng=check_rng
        )

        base = BernoulliNBScratch(1.0).fit(X_train, y_train)

        estimation_err = base.log_odds(X_test) - true_logodds

        duplication_term = (
            m * base.feature_log_odds_contrib(X_test)[:, 0]
        )

        res[f"m5_n{n}_mean_abs_estimation_err"] = float(
            np.mean(np.abs(estimation_err))
        )

        res[f"m5_n{n}_mean_abs_duplication_term"] = float(
            np.mean(np.abs(duplication_term))
        )

    if verbose:
        print(json.dumps(res, indent=2))

    return res


if __name__ == "__main__":
    run_checks()