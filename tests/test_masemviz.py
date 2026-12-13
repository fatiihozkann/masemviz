import os
import sys

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar

import masemviz as mv
from masemviz.pooling import tau2_reml


def reml_nll(t2, z, v):
    w = 1 / (v + t2)
    mu = (w * z).sum() / w.sum()
    return 0.5 * (np.log(v + t2).sum() + np.log(w.sum()) + (w * (z - mu) ** 2).sum())


def test_reml_matches_direct_optimisation():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = rng.integers(80, 2000, 15)
        r = np.tanh(rng.normal(0.2, 0.12, 15))
        z, v = np.arctanh(r), 1 / (n - 3)
        direct = minimize_scalar(reml_nll, bounds=(0, 1), args=(z, v), method='bounded',
                                 options={'xatol': 1e-12}).x
        assert abs(tau2_reml(z, v) - direct) < 1e-6


def test_fixed_effect_known_values():
    est = mv.pool([0.2, 0.4], [103, 103], method='FE')
    assert est.r == pytest.approx(np.tanh((np.arctanh(0.2) + np.arctanh(0.4)) / 2))
    assert est.tau2 == 0
    assert est.ci_lo < est.r < est.ci_hi


def test_homogeneous_data_has_zero_tau2():
    est = mv.pool([0.3] * 6, [200] * 6)
    assert est.tau2 == pytest.approx(0, abs=1e-12)
    assert est.I2 == 0


def test_from_wide_dedupes_and_orders_pairs():
    wide = pd.DataFrame({'sample': ['a', 'a', 'b'], 'n': [100, 100, 50],
                         'X_Y': [0.1, 0.1, 0.2], 'Z_X': [0.3, 0.3, np.nan]})
    d = mv.CorrelationData.from_wide(wide, variables=['X', 'Y', 'Z'])
    assert len(d) == 3
    assert ('X', 'Z') in d.cells()
    assert d.cell('Z', 'X')['r'].tolist() == [0.3]


def test_conflicting_duplicates_raise():
    wide = pd.DataFrame({'sample': ['a', 'a'], 'n': [100, 100], 'X_Y': [0.1, 0.2]})
    with pytest.raises(ValueError, match='conflicting'):
        mv.CorrelationData.from_wide(wide)


def test_regress_recovers_ols_betas():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5000, 3))
    y = x @ np.array([0.3, -0.2, 0.1]) + rng.normal(size=5000)
    data = np.column_stack([x, y])
    r = np.corrcoef(data, rowvar=False)
    names = ['a', 'b', 'c', 'y']
    rows = [{'sample': 's', 'n': 5000, 'var1': names[i], 'var2': names[j], 'r': r[i, j]}
            for i in range(4) for j in range(i + 1, 4)]
    pm = mv.pool_matrix(mv.CorrelationData(pd.DataFrame(rows), names))
    res = mv.regress(pm, 'y', ['a', 'b', 'c'])
    z = (data - data.mean(0)) / data.std(0)
    ols = np.linalg.lstsq(z[:, :3], z[:, 3], rcond=None)[0]
    np.testing.assert_allclose(res.beta.values, ols, atol=1e-8)


@pytest.fixture(scope='module')
def example():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'examples'))
    from make_example_data import simulate
    return mv.CorrelationData.from_wide(simulate(), meta=['country', 'matrix'],
                                        variables=['O', 'C', 'E', 'A', 'N', 'Trust', 'Concern'])


def test_audit_finds_planted_errors(example):
    aud = mv.audit(example)
    cong = mv.profile_congruence(example)
    summary = mv.summarize(aud, cong)
    assert summary.index[0] == 'Study 07'  # reverse-coded Concern scale
    assert cong[(cong['sample'] == 'Study 07') & (cong['variable'] == 'Concern')]['reversed_profile'].item()
    planted = aud[(aud['sample'] == 'Study 19') & (aud['var1'] == 'E') & (aud['var2'] == 'Trust')]
    assert planted['outlier'].item()


def test_all_figures_render(example):
    traits = ['O', 'C', 'E', 'A', 'N']
    pm = mv.pool_matrix(example)
    figs = [
        mv.orchard(example, {'T': [(t, 'Trust') for t in traits], 'C': [(t, 'Concern') for t in traits]}),
        mv.forest(example, [(t, 'Trust') for t in traits], group='matrix'),
        mv.matrix_heatmap(pm),
        mv.audit_map(example),
        mv.funnel(example, [(t, 'Trust') for t in traits]),
        mv.path_diagram([mv.regress(pm, 'Trust', traits)]),
    ]
    assert all(isinstance(f, matplotlib.figure.Figure) for f in figs)


def test_fmt_r():
    assert mv.fmt_r(0.123) == '.12'
    assert mv.fmt_r(-0.08) == '−.08'
    assert mv.fmt_r(-0.001) == '.00'
