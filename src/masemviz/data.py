"""Correlation data in long format: one row per (sample, variable pair)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED = ['sample', 'n', 'var1', 'var2', 'r']


@dataclass
class CorrelationData:
    """Correlations coded from primary studies, possibly with incomplete matrices.

    ``df`` holds the columns ``sample, n, var1, var2, r`` plus any metadata columns
    (e.g. country, scale, matrix type). Pairs are stored in ``variables`` order, so
    ``(a, b)`` and ``(b, a)`` refer to the same cell.
    """

    df: pd.DataFrame
    variables: list = field(default=None)

    def __post_init__(self):
        missing = [c for c in REQUIRED if c not in self.df.columns]
        if missing:
            raise ValueError(f'missing columns: {missing}')
        df = self.df.dropna(subset=['r']).copy()
        if ((df['r'] <= -1) | (df['r'] >= 1)).any():
            raise ValueError('correlations must lie strictly between -1 and 1')
        if (df['n'] <= 3).any():
            raise ValueError('sample sizes must exceed 3')
        if self.variables is None:
            seen = []
            for a, b in zip(df['var1'], df['var2']):
                for v in (a, b):
                    if v not in seen:
                        seen.append(v)
            self.variables = seen
        order = {v: i for i, v in enumerate(self.variables)}
        unknown = set(df['var1']).union(df['var2']) - set(order)
        if unknown:
            raise ValueError(f'variables not listed in `variables`: {sorted(unknown)}')
        if (df['var1'] == df['var2']).any():
            raise ValueError('var1 and var2 must differ')
        swap = df['var1'].map(order) > df['var2'].map(order)
        df.loc[swap, ['var1', 'var2']] = df.loc[swap, ['var2', 'var1']].values

        dup = df.duplicated(['sample', 'var1', 'var2'], keep=False)
        if dup.any():
            spread = df[dup].groupby(['sample', 'var1', 'var2'])['r'].agg(lambda s: s.max() - s.min())
            conflicts = spread[spread > 1e-9]
            if len(conflicts):
                raise ValueError('conflicting duplicate correlations:\n' + conflicts.to_string())
            df = df.drop_duplicates(['sample', 'var1', 'var2'])
        self.df = df.reset_index(drop=True)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_long(cls, df, sample='sample', n='n', var1='var1', var2='var2', r='r', variables=None):
        renamed = df.rename(columns={sample: 'sample', n: 'n', var1: 'var1', var2: 'var2', r: 'r'})
        return cls(renamed, variables)

    @classmethod
    def from_wide(cls, df, sample='sample', n='n', columns=None, sep='_', variables=None, meta=None):
        """Melt a wide table whose correlation columns are named ``A<sep>B``.

        ``columns`` may map column names to ``(var1, var2)`` explicitly; otherwise every
        numeric column containing ``sep`` (except ``sample``/``n``/``meta``) is split on it.
        ``meta`` lists extra columns to carry along.
        """
        meta = list(meta or [])
        if columns is None:
            skip = {sample, n, *meta}
            columns = {c: tuple(c.split(sep, 1)) for c in df.columns
                       if c not in skip and sep in c and pd.api.types.is_numeric_dtype(df[c])}
        long = df[[sample, n, *meta, *columns]].melt(id_vars=[sample, n, *meta], var_name='_col', value_name='r')
        long['var1'] = long['_col'].map(lambda c: columns[c][0])
        long['var2'] = long['_col'].map(lambda c: columns[c][1])
        long = long.drop(columns='_col').rename(columns={sample: 'sample', n: 'n'})
        return cls(long, variables)

    # ------------------------------------------------------------------ accessors
    def key(self, a, b):
        order = {v: i for i, v in enumerate(self.variables)}
        return (a, b) if order[a] < order[b] else (b, a)

    def cell(self, a, b):
        a, b = self.key(a, b)
        return self.df[(self.df['var1'] == a) & (self.df['var2'] == b)]

    def cells(self):
        pairs = self.df[['var1', 'var2']].drop_duplicates()
        order = {v: i for i, v in enumerate(self.variables)}
        return sorted(map(tuple, pairs.values), key=lambda p: (order[p[0]], order[p[1]]))

    @property
    def samples(self):
        return list(dict.fromkeys(self.df['sample']))

    def sample_matrix(self, sample):
        """Correlation matrix of one sample (NaN where not reported)."""
        idx = {v: i for i, v in enumerate(self.variables)}
        m = np.full((len(idx), len(idx)), np.nan)
        d = self.df[self.df['sample'] == sample]
        for a, b, r in zip(d['var1'], d['var2'], d['r']):
            m[idx[a], idx[b]] = m[idx[b], idx[a]] = r
        np.fill_diagonal(m, 1.0)
        return pd.DataFrame(m, index=self.variables, columns=self.variables)

    def coverage(self):
        """k and total N for every cell."""
        g = self.df.groupby(['var1', 'var2'])
        return pd.DataFrame({'k': g.size(), 'N': g['n'].sum()}).reset_index()

    def subset(self, mask):
        return CorrelationData(self.df[mask], list(self.variables))

    def __len__(self):
        return len(self.df)
