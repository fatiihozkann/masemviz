"""Publication style shared by all masemviz figures (applied locally via rc_context)."""
from __future__ import annotations

import os
from contextlib import contextmanager

from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PALETTE = {
    'blue': '#0F4D92',
    'blue_mid': '#3775BA',
    'blue_light': '#C6D8EE',
    'red': '#B64342',
    'red_mid': '#E9A6A1',
    'red_light': '#F6CFCB',
    'green': '#8BCF8B',
    'teal': '#42949E',
    'violet': '#9A4D8E',
    'gold': '#E0B000',
    'neutral': '#CFCECE',
    'gray': '#767676',
    'gray_dark': '#4D4D4D',
    'missing': '#EFEFEF',
}
SERIES_COLORS = [PALETTE['blue'], PALETTE['red'], PALETTE['teal'], PALETTE['violet'], PALETTE['gray_dark']]
SERIES_LIGHT = [PALETTE['blue_mid'], PALETTE['red_mid'], '#8CC3C9', '#C99BC2', PALETTE['neutral']]

DIVERGING = LinearSegmentedColormap.from_list(
    'masemviz_diverging', [PALETTE['red'], PALETTE['red_light'], '#FFFFFF', PALETTE['blue_light'], PALETTE['blue']])


def _fonts():
    wanted = ['Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans']
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in wanted if f in installed] or ['sans-serif']


def rc(font_size=16, axes_linewidth=2.0):
    return {
        'font.family': _fonts(),
        'font.size': font_size,
        'axes.spines.right': False,
        'axes.spines.top': False,
        'axes.linewidth': axes_linewidth,
        'legend.frameon': False,
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
        'figure.facecolor': 'white',
    }


@contextmanager
def style(font_size=16, axes_linewidth=2.0):
    with plt.rc_context(rc(font_size, axes_linewidth)):
        yield


def fmt_r(x, digits=2):
    """APA-style bounded statistic: '.12', '−.08'."""
    if x != x:  # NaN
        return 'n/a'
    s = f'{abs(x):.{digits}f}'
    if s.startswith('0'):
        s = s[1:]
    return ('−' + s) if round(x, digits) < 0 else s


def save(fig, path_stem, formats=('png', 'pdf'), dpi=300):
    """Save ``fig`` as ``<path_stem>.png`` and ``.pdf``; returns the paths."""
    os.makedirs(os.path.dirname(os.path.abspath(path_stem)), exist_ok=True)
    paths = []
    for ext in formats:
        p = f'{path_stem}.{ext}'
        fig.savefig(p, dpi=dpi, facecolor='white')
        paths.append(p)
    return paths
