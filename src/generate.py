#Synthetic binary data where we control the dependence between features
from dataclasses import dataclass, field
import numpy as np
from scipy.special import logsumexp, expit   # expit(z) = 1 / (1 + e^-z), turns log-odds into a probability

@dataclass
class Problem:
    d_inf: int = 10           # informative features 
    d_noise: int = 10         # noise features 
    prior: float = 0.5        # P(y = 1)
    target_p1: float = 0.80   # P(x0 = 1 | y = 1)
    target_p0: float = 0.20   # P(x0 = 1 | y = 0)
    weak_lo: float = 0.55     # range for the weak features' P(x = 1 | y = 1)
    weak_hi: float = 0.68
    param_seed: int = 0       # fixed seed so the "world" is always the same
    p1: np.ndarray = field(init=False)   # P(x_j = 1 | y = 1) for every base feature
    p0: np.ndarray = field(init=False)   # P(x_j = 1 | y = 0) for every base feature

    def __post_init__(self):
        rng = np.random.default_rng(self.param_seed)
        # weak features: draw p once; class 0 gets the mirror image 1 - p
        p1 = rng.uniform(self.weak_lo, self.weak_hi, self.d_inf)
        p1[0] = self.target_p1            # overwrite feature 0 with the strong one
        p0 = 1 - p1
        p0[0] = self.target_p0
        # append the noise features: 0.5 in both classes = no information
        self.p1 = np.concatenate([p1, np.full(self.d_noise, 0.5)])
        self.p0 = np.concatenate([p0, np.full(self.d_noise, 0.5)])

    @property
    def d_base(self):
        return self.d_inf + self.d_noise  # 20 base features


def sample(problem: Problem, n: int, m: int, eps: float = 0.0, mode: str = "copy", rng=None):
    rng = np.random.default_rng(rng)

    # draw the class of every example
    y = (rng.random(n) < problem.prior).astype(int)

    # draw the base features: each row uses p1 if y=1, p0 if y=0
    P = np.where(y[:, None] == 1, problem.p1[None, :], problem.p0[None, :])
    Xb = (rng.random((n, problem.d_base)) < P).astype(int)

    # 3. add the m dependent columns
    if mode == "copy":
        x0 = Xb[:, [0]]
        keep = rng.random((n, m)) >= eps                  # True then copy x0
        fresh = (rng.random((n, m)) < 0.5).astype(int)    # otherwise a random bit
        C = np.where(keep, x0, fresh)
    elif mode == "latent":
        u = Xb[:, [0]]                                    # hidden variable, same law as the old x0
        flips = (rng.random((n, m + 1)) < eps).astype(int)
        V = u ^ flips                                     # m+1 noisy readings of u 
        Xb[:, 0] = V[:, 0]                                # the first reading becomes the new x0
        C = V[:, 1:]                                      # the rest are the extra columns
    else:
        raise ValueError(mode)

    X = np.hstack([Xb, C])
    extra = list(range(problem.d_base, problem.d_base + m))
    return X, y, extra



# The exact true probability P(y = 1 | x), using the real generating rules.
# This is the "perfect model" every other model is compared against.

def true_posterior(problem: Problem, X, m: int, eps: float = 0.0, mode: str = "copy"):
    X = np.asarray(X, dtype=float)
    d = problem.d_base
    # logs of the true probabilities, prepared once
    lp1 = np.log(problem.p1); l1p1 = np.log1p(-problem.p1)
    lp0 = np.log(problem.p0); l1p0 = np.log1p(-problem.p0)
    prior_lo = np.log(problem.prior) - np.log1p(-problem.prior)   # log(prior / (1 - prior))
    Xb = X[:, :d]

    if mode == "copy":
        # Copies carry no information once x0 is known, so the truth uses ONLY the 20 base features
        lo = prior_lo + Xb @ (lp1 - lp0) + (1 - Xb) @ (l1p1 - l1p0)
        return expit(lo)

    rest = np.arange(1, d)
    Xr = Xb[:, rest]
    lo_rest = prior_lo + Xr @ (lp1[rest] - lp0[rest]) + (1 - Xr) @ (l1p1[rest] - l1p0[rest])

    V = np.hstack([Xb[:, [0]], X[:, d:d + m]])   # all m+1 readings of u
    k = V.sum(axis=1)                             # how many readings say "1"
    nv = m + 1

    if eps == 0:
        # no noise: all readings equal u, so we simply observe u
        u = V[:, 0]
        log_pu_y1 = np.where(u == 1, np.log(problem.p1[0]), np.log1p(-problem.p1[0]))
        log_pu_y0 = np.where(u == 1, np.log(problem.p0[0]), np.log1p(-problem.p0[0]))
        return expit(lo_rest + log_pu_y1 - log_pu_y0)

    # with noise
    le, l1e = np.log(eps), np.log1p(-eps)
    lv_u1 = k * l1e + (nv - k) * le     # log P(readings | u = 1)
    lv_u0 = k * le + (nv - k) * l1e     # log P(readings | u = 0)
    # P(readings | y) = sum over u of P(u | y) * P(readings | u)   (done in log space)
    a1, b1 = problem.p1[0], problem.p0[0]
    l_y1 = logsumexp(np.stack([np.log(a1) + lv_u1, np.log1p(-a1) + lv_u0]), axis=0)
    l_y0 = logsumexp(np.stack([np.log(b1) + lv_u1, np.log1p(-b1) + lv_u0]), axis=0)
    return expit(lo_rest + l_y1 - l_y0)