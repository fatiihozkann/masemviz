"""Regression models fitted to a pooled correlation matrix (a quick MASEM stage 2).

Standardized coefficients are exact given the pooled matrix: beta = Rxx^-1 rxy.
Standard errors use the classical OLS formula with an effective N (harmonic mean of the
cell sample sizes by default). This is an approximation intended for exploration and
figures; report TSSEM / OSMASEM estimates (R package metaSEM) for inference.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class RegressionResult:
    outcome: str
    predictors: list
    beta: pd.Series
    se: pd.Series
    r2: float
    n_eff: float

    @property
    def ci(self):
        t = stats.t.ppf(0.975, self.n_eff - len(self.predictors) - 1)
        return pd.DataFrame({'lo': self.beta - t * self.se, 'hi': self.beta + t * self.se})

    @property
    def significant(self):
        ci = self.ci
        return (ci['lo'] > 0) | (ci['hi'] < 0)

    def summary(self):
        ci = self.ci
        return pd.DataFrame({'beta': self.beta, 'se': self.se, 'ci_lo': ci['lo'], 'ci_hi': ci['hi']})


def regress(pooled, outcome, predictors, n_eff='harmonic'):
    vars_ = list(predictors) + [outcome]
    R = pooled.matrix('r').loc[vars_, vars_]
    if R.isna().any().any():
        missing = [(a, b) for a in vars_ for b in vars_ if np.isnan(R.loc[a, b])]
        raise ValueError(f'pooled matrix has no estimate for: {missing[:5]}')
    Rxx = R.loc[predictors, predictors].values
    rxy = R.loc[predictors, outcome].values
    if np.linalg.eigvalsh(Rxx).min() <= 0:
        raise ValueError('predictor correlation matrix is not positive definite')
    inv = np.linalg.inv(Rxx)
    beta = inv @ rxy
    r2 = float(rxy @ beta)
    if n_eff == 'harmonic':
        Ns = pooled.matrix('N').loc[vars_, vars_].values[np.triu_indices(len(vars_), 1)]
        n_eff = float(len(Ns) / np.sum(1.0 / Ns))
    p = len(predictors)
    se = np.sqrt((1 - r2) / (n_eff - p - 1) * np.diag(inv))
    return RegressionResult(outcome, list(predictors), pd.Series(beta, index=predictors),
                            pd.Series(se, index=predictors), r2, n_eff)
