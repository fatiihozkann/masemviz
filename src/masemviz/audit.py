"""Coding audit: find effect sizes that look miscoded before they enter the model.

Three checks, all computed per (sample, cell):

* **Studentized deleted residual** (Viechtbauer & Cheung, 2010): distance of the sample's
  Fisher z from the estimate pooled *without* it, scaled by its sampling variance plus
  tau^2 and the SE of the leave-one-out mean. Large values mark outliers.
* **Sign reversal**: both the sample correlation and the leave-one-out pooled estimate
  have 95% CIs excluding zero, with opposite signs.
* **Profile congruence** (per sample and variable): Tucker's congruence between the
  sample's correlations of a variable with everything else and the pooled correlations.
  Clearly negative congruence (default < -0.2) is the signature of a reverse-scored scale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pooling import Z975, pool


def _leave_one_out(r, n, method):
    out = []
    for i in range(len(r)):
        mask = np.arange(len(r)) != i
        out.append(pool(r[mask], n[mask], method))
    return out


def audit(data, method='REML', resid_threshold=2.5, min_k=4):
    """One row per (sample, cell) with residuals, leave-one-out influence and flags."""
    rows = []
    for a, b in data.cells():
        d = data.cell(a, b)
        r, n = d['r'].to_numpy(float), d['n'].to_numpy(float)
        full = pool(r, n, method)
        loo = _leave_one_out(r, n, method) if len(r) >= min_k else [None] * len(r)
        for i, (_, row) in enumerate(d.iterrows()):
            rec = {'sample': row['sample'], 'var1': a, 'var2': b, 'r': r[i], 'n': int(n[i]),
                   'pooled_r': full.r, 'k': full.k, 'resid': np.nan, 'loo_r': np.nan,
                   'influence': np.nan, 'outlier': False, 'sign_reversal': False}
            if loo[i] is not None:
                lo = loo[i]
                z, v = np.arctanh(r[i]), 1.0 / (n[i] - 3.0)
                rec['resid'] = (z - lo.mu_z) / np.sqrt(v + lo.tau2 + lo.se_z ** 2)
                rec['loo_r'] = lo.r
                rec['influence'] = full.r - lo.r
                rec['outlier'] = bool(abs(rec['resid']) > resid_threshold)
                s_lo, s_hi = np.tanh(z - Z975 * np.sqrt(v)), np.tanh(z + Z975 * np.sqrt(v))
                sample_sig = s_lo > 0 or s_hi < 0
                rec['sign_reversal'] = bool(sample_sig and lo.significant and np.sign(r[i]) != np.sign(lo.r))
            rows.append(rec)
    return pd.DataFrame(rows)


def profile_congruence(data, method='REML', min_cells=3, threshold=-0.2):
    """Tucker congruence of each sample's variable profile with the pooled profile."""
    pooled = {(a, b): pool(data.cell(a, b)['r'], data.cell(a, b)['n'], method).r for a, b in data.cells()}
    rows = []
    for s in data.samples:
        d = data.df[data.df['sample'] == s]
        for v in data.variables:
            sub = d[(d['var1'] == v) | (d['var2'] == v)]
            if len(sub) < min_cells:
                continue
            x = sub['r'].to_numpy(float)
            y = np.array([pooled[(a, b)] for a, b in zip(sub['var1'], sub['var2'])])
            denom = np.sqrt(np.sum(x ** 2) * np.sum(y ** 2))
            phi = np.sum(x * y) / denom if denom > 0 else np.nan
            rows.append({'sample': s, 'variable': v, 'cells': len(sub), 'congruence': phi,
                         'reversed_profile': bool(phi < threshold)})
    return pd.DataFrame(rows)


def summarize(audit_df, congruence_df=None):
    """Per-sample summary sorted with the most suspicious samples first."""
    g = audit_df.groupby('sample', sort=False)
    out = pd.DataFrame({
        'cells': g.size(),
        'outliers': g['outlier'].sum(),
        'sign_reversals': g['sign_reversal'].sum(),
        'max_abs_resid': g['resid'].apply(lambda s: s.abs().max()),
    })
    flag_cols = ['outliers', 'sign_reversals']
    if congruence_df is not None and len(congruence_df):
        c = congruence_df.groupby('sample')
        out['min_congruence'] = c['congruence'].min()
        out['reversed_profiles'] = c['reversed_profile'].sum().reindex(out.index).fillna(0).astype(int)
        flag_cols.append('reversed_profiles')
    out['flags'] = out[flag_cols].sum(axis=1)
    return out.sort_values(['flags', 'max_abs_resid'], ascending=False)
