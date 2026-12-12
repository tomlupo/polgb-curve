"""Term premium: Adrian-Crump-Moench (2013) with an optional Bauer-Rudebusch-Wu bias correction.

Input: month-end zero yields (decimal, continuously compounded, annual) at maturities in
months, from ``returns.monthly_zeros``; the 1-month yield is the short rate. Steps (ACM):

1. Pricing factors X: the first K principal components of the demeaned yields.
2. VAR(1) of X by OLS: X[t+1] = mu + Phi X[t] + v[t+1], Sigma = cov(v).
3. One-month excess log returns of every maturity, rx = log P[t+1](n-1) - log P[t](n) - r[t],
   regressed on (1, v[t+1], X[t]): rx = a + beta' v + c X + e, sigma2 = mean e².
4. Prices of risk: Lambda0 = (BB')^-1 B (a + ½(B* vec Sigma + sigma2)), Lambda1 = (BB')^-1 B C.
5. Short rate r = delta0 + delta1' X by OLS; bond-price recursions give fitted yields under
   the risk-neutral dynamics (mu - Lambda0, Phi - Lambda1) and the expectations leg under the
   physical (mu, Phi). Term premium = fitted - expected.

BRW: OLS understates the persistence of a near-unit-root VAR in short samples, which makes
expected rates revert too fast and pushes movement into the premium. ``bias_correct=True``
replaces Phi by an iterated bootstrap bias-corrected estimate (Kilian shrinkage keeps it
stationary); the cross-section (Lambda) is unchanged, only the expectations leg moves.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ACM:
    mu: np.ndarray
    phi: np.ndarray
    sigma: np.ndarray
    lambda0: np.ndarray
    lambda1: np.ndarray
    delta0: float
    delta1: np.ndarray
    sigma2: float
    loadings: np.ndarray  # K x N: X = W' (y - mean)
    mean: np.ndarray
    maturities: np.ndarray  # months

    def _recursion(self, mu, phi, nmax, risk=True):
        K = len(mu)
        A, B = np.zeros(nmax + 1), np.zeros((nmax + 1, K))
        for n in range(nmax):
            A[n + 1] = A[n] + B[n] @ mu + 0.5 * (B[n] @ self.sigma @ B[n] + (self.sigma2 if risk else 0)) - self.delta0
            B[n + 1] = B[n] @ phi - self.delta1
        return A, B

    def yields(self, X: np.ndarray, maturities=None, kind='fitted') -> np.ndarray:
        """Annual decimal yields, T x N. kind: 'fitted' (risk-neutral) or 'expected' (physical)."""
        m = np.asarray(self.maturities if maturities is None else maturities, int)
        if kind == 'fitted':
            A, B = self._recursion(self.mu - self.lambda0, self.phi - self.lambda1, m.max())
        else:
            A, B = self._recursion(self.mu, self.phi, m.max(), risk=False)
        logp = A[m][None, :] + X @ B[m].T
        return -logp / m[None, :] * 12


def _var_ols(X):
    Z = np.column_stack([np.ones(len(X) - 1), X[:-1]])
    coef, *_ = np.linalg.lstsq(Z, X[1:], rcond=None)
    mu, phi = coef[0], coef[1:].T
    resid = X[1:] - Z @ coef
    return mu, phi, resid


def _shrink(phi_hat, bias, limit=0.9999):
    """Kilian (1998): scale the correction back until the VAR is stationary."""
    d = 1.0
    phi = phi_hat - bias
    while np.max(np.abs(np.linalg.eigvals(phi))) >= limit and d > 0:
        d -= 0.01
        phi = phi_hat - d * bias
    return phi


def bias_corrected_phi(X, n_boot=200, n_iter=5, seed=0):
    """Iterated bootstrap bias correction of the VAR(1) persistence (BRW-style, common random numbers)."""
    mu_hat, phi_hat, resid = _var_ols(X)
    T, K = X.shape
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(resid), size=(n_boot, T - 1))
    phi = phi_hat.copy()
    xbar = X.mean(axis=0)
    for _ in range(n_iter):
        c = (np.eye(K) - phi) @ xbar
        est = np.zeros_like(phi)
        for b in range(n_boot):
            sim = np.empty_like(X)
            sim[0] = X[0]
            e = resid[draws[b]]
            for t in range(1, T):
                sim[t] = c + phi @ sim[t - 1] + e[t - 1]
            est += _var_ols(sim)[1]
        bias = est / n_boot - phi
        phi = _shrink(phi_hat, bias)
    return phi


def fit(yields: pd.DataFrame, K: int = 5, bias_correct: bool = False, **boot) -> tuple[ACM, pd.DataFrame]:
    """Fit ACM on month-end yields (columns = maturities in months; must include 1 and n-1 for each n).

    Returns the model and a frame of fitted, expected and term-premium yields (percent) at
    every column maturity.
    """
    Y = yields.dropna()
    mats = np.asarray(Y.columns, int)
    y = Y.to_numpy()
    mean = y.mean(axis=0)
    U, S, Vt = np.linalg.svd(y - mean, full_matrices=False)
    W = Vt[:K].T  # N x K
    X = (y - mean) @ W
    mu, phi, v = _var_ols(X)
    if bias_correct:
        phi = bias_corrected_phi(X, **boot)
        mu = (np.eye(K) - phi) @ X.mean(axis=0)
        v = X[1:] - mu - X[:-1] @ phi.T
    sigma = v.T @ v / len(v)
    r = y[:, list(mats).index(1)] / 12  # monthly short rate
    # Excess returns for maturities n with n-1 available.
    use = [n for n in mats if n > 1 and (n - 1) in mats]
    col = {n: i for i, n in enumerate(mats)}
    logp = -y * mats[None, :] / 12
    rx = np.column_stack([logp[1:, col[n - 1]] - logp[:-1, col[n]] - r[:-1] for n in use])  # (T-1) x N
    Z = np.column_stack([np.ones(len(v)), v, X[:-1]])
    coef, *_ = np.linalg.lstsq(Z, rx, rcond=None)
    a, beta, c = coef[0], coef[1:1 + K], coef[1 + K:]
    e = rx - Z @ coef
    sigma2 = float(np.sum(e ** 2) / e.size)
    Bstar = np.array([np.kron(b, b) for b in beta.T])  # N x K²
    BBinv = np.linalg.inv(beta @ beta.T)
    lambda0 = BBinv @ beta @ (a + 0.5 * (Bstar @ sigma.reshape(-1) + sigma2))
    lambda1 = BBinv @ beta @ c.T
    D = np.column_stack([np.ones(len(X)), X])
    d, *_ = np.linalg.lstsq(D, r, rcond=None)
    model = ACM(mu, phi, sigma, lambda0, lambda1, float(d[0]), d[1:], sigma2, W, mean, mats)
    fitted = model.yields(X, kind='fitted')
    expected = model.yields(X, kind='expected')
    idx = Y.index
    out = pd.concat({'fitted': pd.DataFrame(fitted * 100, idx, mats),
                     'expected': pd.DataFrame(expected * 100, idx, mats),
                     'term_premium': pd.DataFrame((fitted - expected) * 100, idx, mats),
                     'observed': Y * 100}, axis=1)
    return model, out
