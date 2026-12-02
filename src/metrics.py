import numpy as np
from sklearn.metrics import roc_auc_score

# decisions: accuracy, AUC | probabilities: log loss, Brier, ECE, KL to truth
# NB stays OK on the first group and fails on the second - that's the project
EPS = 1e-12


def _clip(p):
    return np.clip(p, EPS, 1 - EPS)


def accuracy(y, p):
    return float(np.mean((p >= 0.5).astype(int) == y))


# explodes for confident mistakes; always predicting 0.5 gives ln2 = 0.693
def log_loss(y, p):
    p = _clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


# bin predictions, compare average prediction vs actual frequency in each bin
def ece(y, p, n_bins=15):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


# main metric: extra log loss vs the perfect model (only possible with synthetic data)
def kl_to_truth(p_true, p):
    pt, p = _clip(p_true), _clip(p)
    return float(np.mean(pt * np.log(pt / p) + (1 - pt) * np.log((1 - pt) / (1 - p))))


# > 0 means the model is more extreme than the truth
def overconfidence(p_true, p):
    pt, p = _clip(p_true), _clip(p)
    lg = lambda q: np.log(q / (1 - q))
    return float(np.mean(np.abs(lg(p)) - np.abs(lg(pt))))


def all_metrics(y, p, p_true):
    return {
        "accuracy": accuracy(y, p),
        "auc": float(roc_auc_score(y, p)),
        "log_loss": log_loss(y, p),
        "brier": brier(y, p),
        "ece": ece(y, p),
        "kl_truth": kl_to_truth(p_true, p),
        "overconf": overconfidence(p_true, p),
    }


# points for reliability diagrams (perfect = diagonal)
def reliability_curve(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    conf, freq, cnt = [], [], []
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() > 0:
            conf.append(p[mask].mean()); freq.append(y[mask].mean()); cnt.append(mask.sum())
    return np.array(conf), np.array(freq), np.array(cnt)