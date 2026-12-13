"""Simulate a synthetic MASEM dataset: Big Five traits with two attitude outcomes.

Samples are drawn from a population matrix with between-study heterogeneity. About half
report full matrices, the rest only trait-outcome correlations. Two coding errors are
planted so the audit has something to find:
  * Study 07 reports the Concern scale reverse-scored (all its Concern correlations flipped);
  * Study 19 has a transcription error in its Extraversion-Trust correlation.
"""
import itertools
import os

import numpy as np
import pandas as pd

VARS = ['O', 'C', 'E', 'A', 'N', 'Trust', 'Concern']
POP = np.array([
    # O     C     E     A     N    Trust Concern
    [1.00, 0.16, 0.21, 0.18, -0.08, 0.13, -0.07],
    [0.16, 1.00, 0.20, 0.29, -0.34, 0.08, -0.07],
    [0.21, 0.20, 1.00, 0.18, -0.26, 0.11, -0.09],
    [0.18, 0.29, 0.18, 1.00, -0.25, 0.10, -0.08],
    [-0.08, -0.34, -0.26, -0.25, 1.00, -0.12, 0.17],
    [0.13, 0.08, 0.11, 0.10, -0.12, 1.00, -0.42],
    [-0.07, -0.07, -0.09, -0.08, 0.17, -0.42, 1.00],
])
COUNTRIES = ['USA', 'UK', 'Germany', 'China', 'Japan', 'Turkey', 'Brazil', 'India', 'Poland', 'Saudi Arabia']


def nearest_pd(m, eps=1e-3):
    w, v = np.linalg.eigh(m)
    m = v @ np.diag(np.maximum(w, eps)) @ v.T
    d = np.sqrt(np.diag(m))
    return m / np.outer(d, d)


def simulate(k=26, tau=0.06, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, k + 1):
        n = int(np.clip(rng.lognormal(np.log(380), 0.7), 120, 4000))
        noise = rng.normal(0, tau, POP.shape)
        sigma = nearest_pd(POP + np.triu(noise, 1) + np.triu(noise, 1).T)
        x = rng.multivariate_normal(np.zeros(len(VARS)), sigma, size=n)
        r = np.corrcoef(x, rowvar=False)
        full = s % 2 == 1
        row = {'sample': f'Study {s:02d}', 'n': n, 'country': COUNTRIES[s % len(COUNTRIES)],
               'matrix': 'full' if full else 'partial'}
        for i, j in itertools.combinations(range(len(VARS)), 2):
            trait_pair = j < 5
            row[f'{VARS[i]}_{VARS[j]}'] = round(r[i, j], 3) if (full or not trait_pair) else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    concern_cols = [c for c in df.columns if 'Concern' in c and c != 'Trust_Concern']
    df.loc[df['sample'] == 'Study 07', concern_cols] *= -1
    df.loc[df['sample'] == 'Study 07', 'Trust_Concern'] *= -1
    df.loc[df['sample'] == 'Study 19', 'E_Trust'] = 0.58
    return df


if __name__ == '__main__':
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'example_data.csv')
    simulate().to_csv(out, index=False)
    print(out)
