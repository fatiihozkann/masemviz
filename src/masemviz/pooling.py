"""Univariate random-effects pooling of correlations on the Fisher-z scale."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

Z975 = stats.norm.ppf(0.975)


@dataclass
class PooledEstimate:
    k: int
    N: int
    r: float = np.nan
    ci_lo: float = np.nan
    ci_hi: float = np.nan
    pi_lo: float = np.nan
    pi_hi: float = np.nan
    tau2: float = np.nan
    Q: float = np.nan
    I2: float = np.nan
    mu_z: float = np.nan
    se_z: float = np.nan
    weights: np.ndarray = field(default=None, repr=False)

    @property
    def significant(self):
        return bool(self.ci_lo > 0 or self.ci_hi < 0)

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items() if k != 'weights'}


def tau2_dl(z, v):
    w = 1.0 / v
    mu = np.sum(w * z) / np.sum(w)
    q = np.sum(w * (z - mu) ** 2)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    return max(0.0, (q - (len(z) - 1)) / c)


def tau2_reml(z, v, max_iter=1000, tol=1e-12):
    """REML between-study variance by fixed-point iteration (Viechtbauer, 2005)."""
    tau2 = tau2_dl(z, v)
    for _ in range(max_iter):
        w = 1.0 / (v + tau2)
        mu = np.sum(w * z) / np.sum(w)
        new = max(0.0, np.sum(w ** 2 * ((z - mu) ** 2 - v)) / np.sum(w ** 2) + 1.0 / np.sum(w))
        if abs(new - tau2) < tol:
            return new
        tau2 = new
    return tau2


def pool(r, n, method='REML'):
    """Pool correlations. ``method`` is 'REML', 'DL' (random effects) or 'FE' (fixed effect).

    CI: Wald on Fisher z. Prediction interval: t with k-2 df (Higgins et al., 2009), k >= 3.
    NaN correlations are dropped.
    """
    r = np.asarray(r, dtype=float)
    n = np.asarray(n, dtype=float)
    keep = ~np.isnan(r)
    r, n = r[keep], n[keep]
    k = len(r)
    if k == 0:
        return PooledEstimate(k=0, N=0)
    z = np.arctanh(r)
    v = 1.0 / (n - 3.0)
    method = method.upper()
    if method not in ('REML', 'DL', 'FE'):
        raise ValueError("method must be 'REML', 'DL' or 'FE'")
    if k == 1 or method == 'FE':
        tau2 = 0.0
    else:
        tau2 = tau2_reml(z, v) if method == 'REML' else tau2_dl(z, v)
    w = 1.0 / (v + tau2)
    mu = np.sum(w * z) / np.sum(w)
    se = np.sqrt(1.0 / np.sum(w))
    w0 = 1.0 / v
    q = float(np.sum(w0 * (z - np.sum(w0 * z) / np.sum(w0)) ** 2))
    i2 = max(0.0, (q - (k - 1)) / q) * 100 if k > 1 and q > 0 else 0.0
    est = PooledEstimate(k=k, N=int(n.sum()), r=np.tanh(mu), ci_lo=np.tanh(mu - Z975 * se),
                         ci_hi=np.tanh(mu + Z975 * se), tau2=tau2, Q=q, I2=i2, mu_z=mu, se_z=se,
                         weights=w / w.sum())
    if k >= 3:
        half = stats.t.ppf(0.975, k - 2) * np.sqrt(tau2 + se ** 2)
        est.pi_lo, est.pi_hi = np.tanh(mu - half), np.tanh(mu + half)
    return est


def pool_cell(data, a, b, method='REML'):
    d = data.cell(a, b)
    return pool(d['r'], d['n'], method)


@dataclass
class PooledMatrix:
    variables: list
    table: pd.DataFrame  # one row per cell: var1, var2, k, N, r, ci_lo, ...

    def matrix(self, stat='r'):
        idx = {v: i for i, v in enumerate(self.variables)}
        m = np.full((len(idx), len(idx)), np.nan)
        for a, b, val in zip(self.table['var1'], self.table['var2'], self.table[stat]):
            m[idx[a], idx[b]] = m[idx[b], idx[a]] = val
        if stat == 'r':
            np.fill_diagonal(m, 1.0)
        return pd.DataFrame(m, index=self.variables, columns=self.variables)

    def get(self, a, b):
        t = self.table
        hit = t[((t['var1'] == a) & (t['var2'] == b)) | ((t['var1'] == b) & (t['var2'] == a))]
        if hit.empty:
            raise KeyError(f'no pooled estimate for ({a}, {b})')
        return hit.iloc[0]

    def is_positive_definite(self, variables=None):
        v = variables or self.variables
        m = self.matrix().loc[v, v].values
        if np.isnan(m).any():
            return False
        return bool(np.linalg.eigvalsh(m).min() > 0)


def pool_matrix(data, method='REML'):
    rows = []
    for a, b in data.cells():
        est = pool_cell(data, a, b, method)
        rows.append({'var1': a, 'var2': b, **est.as_dict()})
    return PooledMatrix(list(data.variables), pd.DataFrame(rows))


def egger_test(r, n):
    """Egger's regression test for funnel asymmetry on Fisher z: returns (intercept, t, p)."""
    r = np.asarray(r, float)
    n = np.asarray(n, float)
    keep = ~np.isnan(r)
    z, se = np.arctanh(r[keep]), 1.0 / np.sqrt(n[keep] - 3.0)
    if len(z) < 3:
        return np.nan, np.nan, np.nan
    res = stats.linregress(1.0 / se, z / se)
    t = res.intercept / res.intercept_stderr
    p = 2 * stats.t.sf(abs(t), len(z) - 2)
    return res.intercept, t, p
