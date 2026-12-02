"""Bernoulli Naive Bayes implemented from scratch (log-space, Laplace/Lidstone smoothing).

Model:  P(y=c | x)  ∝  P(y=c) * prod_j  theta_jc^{x_j} (1 - theta_jc)^{1 - x_j}
with    theta_jc = (N_jc + alpha) / (N_c + 2*alpha)

All computations are done with log-probabilities and log-sum-exp to avoid underflow.
"""
import numpy as np
from scipy.special import logsumexp


class BernoulliNBScratch:
    def __init__(self, alpha=1.0, fit_prior=True):
        self.alpha = float(alpha)
        self.fit_prior = fit_prior

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes, n_features = len(self.classes_), X.shape[1]
        self.class_count_ = np.zeros(n_classes)
        self.feature_count_ = np.zeros((n_classes, n_features))
        for i, c in enumerate(self.classes_):
            Xc = X[y == c]
            self.class_count_[i] = Xc.shape[0]
            self.feature_count_[i] = Xc.sum(axis=0)
        # smoothed Bernoulli parameters theta_jc = P(x_j = 1 | y = c)
        self.theta_ = (self.feature_count_ + self.alpha) / (self.class_count_[:, None] + 2 * self.alpha)
        if self.fit_prior:
            self.class_log_prior_ = np.log(self.class_count_ / self.class_count_.sum())
        else:
            self.class_log_prior_ = np.full(n_classes, -np.log(n_classes))
        self.log_theta_ = np.log(self.theta_)
        self.log_1m_theta_ = np.log1p(-self.theta_)
        return self

    def joint_log_likelihood(self, X):
        X = np.asarray(X, dtype=float)
        # log P(y=c) + sum_j [x_j log theta_jc + (1-x_j) log(1-theta_jc)]
        return (self.class_log_prior_
                + X @ self.log_theta_.T
                + (1 - X) @ self.log_1m_theta_.T)

    def predict_log_proba(self, X):
        jll = self.joint_log_likelihood(X)
        return jll - logsumexp(jll, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]

    def log_odds(self, X):
        """log P(y=1|x) - log P(y=0|x) for binary problems."""
        jll = self.joint_log_likelihood(X)
        return jll[:, 1] - jll[:, 0]

    def feature_log_odds_contrib(self, X):
        """Per-feature contribution to the log-odds (n_samples x n_features).
        log-odds = prior term + sum over columns of this matrix."""
        X = np.asarray(X, dtype=float)
        w1 = self.log_theta_[1] - self.log_theta_[0]          # if x_j = 1
        w0 = self.log_1m_theta_[1] - self.log_1m_theta_[0]    # if x_j = 0
        return X * w1 + (1 - X) * w0

    # sklearn compatibility (for CalibratedClassifierCV / clone)
    def get_params(self, deep=True):
        return {"alpha": self.alpha, "fit_prior": self.fit_prior}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self
