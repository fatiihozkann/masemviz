"""masemviz: figures and coding audits for meta-analytic correlation matrices (MASEM)."""
from .audit import audit, profile_congruence, summarize
from .data import CorrelationData
from .plots import audit_map, forest, funnel, matrix_heatmap, orchard, path_diagram
from .pooling import PooledEstimate, PooledMatrix, egger_test, pool, pool_cell, pool_matrix
from .stage2 import RegressionResult, regress
from .style import PALETTE, fmt_r, save

__version__ = '0.1.0'
__all__ = ['CorrelationData', 'pool', 'pool_cell', 'pool_matrix', 'PooledEstimate', 'PooledMatrix', 'egger_test',
           'audit', 'profile_congruence', 'summarize', 'regress', 'RegressionResult', 'orchard', 'forest',
           'matrix_heatmap', 'audit_map', 'funnel', 'path_diagram', 'PALETTE', 'fmt_r', 'save']
