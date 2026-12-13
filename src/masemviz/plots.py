"""Figures for meta-analytic correlation data. Every function returns a matplotlib Figure."""
from __future__ import annotations

import numpy as np
from matplotlib import gridspec
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle

from .audit import audit as run_audit
from .pooling import egger_test, pool
from .style import DIVERGING, PALETTE, SERIES_COLORS, SERIES_LIGHT, fmt_r, style


def _name(v, var_labels):
    return (var_labels or {}).get(v, v)


def _cell_name(a, b, var_labels, sep=' – '):
    return f'{_name(a, var_labels)}{sep}{_name(b, var_labels)}'


# --------------------------------------------------------------------------- orchard
def orchard(data, series, category_labels=None, colors=None, method='REML', ylabel='Correlation ($r$)',
            figsize=None, seed=0):
    """Pooled estimates with every sample shown underneath.

    ``series`` maps a series name to a list of cells, one per category, e.g.
    ``{'Favorable': [('O', 'Fav'), ('C', 'Fav')], 'Unfavorable': [('O', 'Unfav'), ('C', 'Unfav')]}``.
    Dots: single samples (area proportional to N). Marker + bar: pooled r and 95% CI.
    Wide translucent bar: 95% prediction interval.
    """
    names = list(series)
    ncat = len(series[names[0]])
    if any(len(c) != ncat for c in series.values()):
        raise ValueError('every series needs one cell per category')
    category_labels = category_labels or [f'{c[0]}' for c in series[names[0]]]
    colors = colors or {s: (SERIES_COLORS[i], SERIES_LIGHT[i]) for i, s in enumerate(names)}
    width = 0.8 / len(names)
    offsets = {s: (i - (len(names) - 1) / 2) * width for i, s in enumerate(names)}
    rng = np.random.default_rng(seed)

    with style(font_size=18, axes_linewidth=2.5):
        fig_w = figsize[0] if figsize else 3.2 * ncat + 1
        fig, ax = plt.subplots(figsize=figsize or (fig_w, 8))
        pi_lw = fig_w * 72 * 0.85 * 0.28 * width / (ncat + 0.1)
        ax.axhline(0, color='black', alpha=0.3, linewidth=2, linestyle='--', zorder=0)
        lows, highs = [], []
        for i in range(ncat):
            if i % 2:
                ax.axvspan(i - 0.5, i + 0.5, color='#F4F4F4', zorder=-1, linewidth=0)
            for s in names:
                main, light = colors[s]
                d = data.cell(*series[s][i])
                res = pool(d['r'], d['n'], method)
                if res.k == 0:
                    continue
                x0 = i + offsets[s]
                if not np.isnan(res.pi_lo):
                    ax.plot([x0, x0], [res.pi_lo, res.pi_hi], color=main, alpha=0.18,
                            linewidth=pi_lw, solid_capstyle='butt', zorder=1)
                xs = x0 + rng.uniform(-width * 0.38, width * 0.38, len(d))
                ax.scatter(xs, d['r'], s=12 + d['n'] / 9.0, color=light, alpha=0.45, edgecolor='white',
                           linewidth=0.8, zorder=2)
                ax.errorbar(x0, res.r, yerr=[[res.r - res.ci_lo], [res.ci_hi - res.r]], fmt='o', color=main,
                            markersize=13, markeredgecolor='black', markeredgewidth=1.5, ecolor='black',
                            elinewidth=2.5, capsize=7, capthick=2.5, zorder=4)
                top = np.nanmax([res.pi_hi, d['r'].max()])
                ax.text(x0, top + 0.035, fmt_r(res.r), ha='center', va='bottom', fontsize=17,
                        fontweight='bold', color=main)
                lows.append(np.nanmin([res.pi_lo, d['r'].min()]))
                highs.append(top)
        ylo = min(lows) - 0.16
        yhi = max(highs) + 0.12
        for i in range(ncat):
            for s in names:
                d = data.cell(*series[s][i])
                if len(d):
                    ax.text(i + offsets[s], ylo + 0.015, f"k = {len(d)}\nN = {int(d['n'].sum()):,}", ha='center',
                            va='bottom', fontsize=11.5, color=PALETTE['gray_dark'], linespacing=1.3)
        ax.set_xlim(-0.55, ncat - 0.45)
        ax.set_ylim(ylo, yhi)
        ax.set_xticks(range(ncat))
        ax.set_xticklabels(category_labels, fontsize=20)
        ticks = [t for t in np.arange(-1, 1.01, 0.2) if ylo < t < yhi]
        ax.set_yticks(ticks)
        ax.set_yticklabels([fmt_r(t, 1) if abs(t) > 1e-9 else '0' for t in ticks])
        ax.set_ylabel(ylabel, fontsize=22, labelpad=10)
        ax.tick_params(axis='x', length=0, pad=10)
        ax.tick_params(axis='y', labelsize=18, length=8, width=1.5)
        handles = [Line2D([0], [0], marker='o', linestyle='', markersize=13, markerfacecolor=colors[s][0],
                          markeredgecolor='black', label=s) for s in names]
        handles += [
            Line2D([0], [0], marker='o', linestyle='', markersize=10, markerfacecolor=PALETTE['neutral'],
                   markeredgecolor='white', label='Single sample (area ∝ N)'),
            Line2D([0], [0], color='black', linewidth=2.5, label='Pooled $r$, 95% CI'),
            Patch(facecolor=PALETTE['gray'], alpha=0.35, edgecolor='none', label='95% prediction interval'),
        ]
        ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncols=len(handles),
                  fontsize=15, handletextpad=0.4, columnspacing=1.6)
        fig.tight_layout(pad=2)
    return fig


# --------------------------------------------------------------------------- forest
def forest(data, cells, labels=None, panel_titles=None, group=None, group_labels=None, color=None,
           xlim=(-0.7, 0.75), title=None, method='REML'):
    """Multi-panel forest plot: one panel per cell, one row per sample.

    ``group`` names a metadata column used to split rows into headed blocks.
    """
    labels = labels or {}
    color = color or PALETTE['blue']
    samples = data.df[data.df.set_index(['var1', 'var2']).index.isin([data.key(*c) for c in cells])]
    first = samples.drop_duplicates('sample')
    blocks = [(None, first)] if group is None else [
        (g, first[first[group] == g]) for g in dict.fromkeys(first[group])]
    rows = []
    for g, block in blocks:
        if g is not None:
            rows.append(('header', (group_labels or {}).get(g, g)))
        block = block.assign(_lab=block['sample'].map(lambda s: labels.get(s, s)))
        rows += [('sample', r) for _, r in block.sort_values('_lab', key=lambda s: s.str.lower()).iterrows()]
    rows.append(('pooled', 'Random-effects pooled'))
    nrow = len(rows)
    height = 0.42 * nrow + 3.2
    y_of = [nrow - 1 - i for i in range(nrow)]

    with style(font_size=16, axes_linewidth=2):
        fig = plt.figure(figsize=(5 + 4 * len(cells), height))
        gs = gridspec.GridSpec(1, len(cells) + 2, width_ratios=[1.45, 0.3] + [1] * len(cells), wspace=0.1)
        ax_lab, ax_n = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        for ax in (ax_lab, ax_n):
            ax.set_ylim(-0.8, nrow - 0.2); ax.set_xlim(0, 1); ax.set_axis_off()
        ax_lab.text(0, nrow + 0.25, 'Sample', fontsize=18, fontweight='bold', va='bottom')
        ax_n.text(1, nrow + 0.25, 'N', fontsize=18, fontweight='bold', va='bottom', ha='right')
        for (kind, payload), y in zip(rows, y_of):
            if kind == 'header':
                ax_lab.text(0, y, payload, fontsize=15, style='italic', color=PALETTE['gray'], va='center')
            elif kind == 'sample':
                ax_lab.text(0.04, y, payload['_lab'], fontsize=15, va='center')
                ax_n.text(1, y, f"{int(payload['n']):,}", fontsize=15, va='center', ha='right')
            else:
                ax_lab.text(0, y, payload, fontsize=16, fontweight='bold', va='center')
                ax_n.text(1, y, f"{int(first['n'].sum()):,}", fontsize=15, va='center', ha='right', fontweight='bold')

        for j, (a, b) in enumerate(cells):
            ax = fig.add_subplot(gs[2 + j])
            d = data.cell(a, b)
            res = pool(d['r'], d['n'], method)
            r_of = dict(zip(d['sample'], d['r']))
            n_of = dict(zip(d['sample'], d['n']))
            w_of = dict(zip(d['sample'], res.weights / res.weights.max())) if res.k else {}
            ax.axvline(0, color='black', alpha=0.3, linewidth=2, linestyle='--', zorder=0)
            if res.k:
                ax.axvline(res.r, color=color, alpha=0.45, linewidth=1.5, linestyle=':', zorder=0)
            for (kind, payload), y in zip(rows, y_of):
                if kind == 'sample' and payload['sample'] in r_of:
                    r, n = r_of[payload['sample']], n_of[payload['sample']]
                    half = 1.959964 / np.sqrt(n - 3)
                    lo, hi = np.tanh(np.arctanh(r) - half), np.tanh(np.arctanh(r) + half)
                    ax.plot([max(lo, xlim[0]), min(hi, xlim[1])], [y, y], color=PALETTE['gray_dark'], linewidth=1.8)
                    ax.scatter(r, y, marker='s', s=20 + 200 * w_of[payload['sample']], color=color,
                               edgecolor='black', linewidth=0.8, zorder=2)
                elif kind == 'pooled' and res.k:
                    ax.add_patch(Polygon([[res.ci_lo, y], [res.r, y + 0.38], [res.ci_hi, y], [res.r, y - 0.38]],
                                         facecolor=color, edgecolor='black', linewidth=1.2, zorder=3))
            ax.axhline(0.5, color=PALETTE['neutral'], linewidth=1.5)
            ax.set_xlim(*xlim); ax.set_ylim(-0.8, nrow - 0.2); ax.set_yticks([])
            ax.spines['left'].set_visible(False)
            ticks = [t for t in (-0.5, 0, 0.5) if xlim[0] <= t <= xlim[1]]
            ax.set_xticks(ticks); ax.set_xticklabels([fmt_r(t, 1) if t else '0' for t in ticks])
            ax.tick_params(axis='x', labelsize=15, length=6, width=1.5)
            ax.set_xlabel('$r$', fontsize=18)
            head = (panel_titles or {}).get((a, b), _cell_name(a, b, None))
            stats_line = (f'{fmt_r(res.r)} [{fmt_r(res.ci_lo)}, {fmt_r(res.ci_hi)}], $I^2$ = {res.I2:.0f}%'
                          if res.k else 'no data')
            ax.set_title(f'{head}\n{stats_line}', fontsize=16, pad=12)
        if title:
            fig.suptitle(title, fontsize=22, fontweight='bold', color=color, y=0.995)
        fig.subplots_adjust(left=0.02, right=0.99, top=1 - 1.6 / height, bottom=1.0 / height)
    return fig


# --------------------------------------------------------------------------- matrix
def matrix_heatmap(pooled, var_labels=None, vmax=0.4, figsize=None):
    """Lower triangle: pooled r (* = CI excludes 0). Upper triangle: k and N. Hatched: no data."""
    vars_ = pooled.variables
    p = len(vars_)
    idx = {v: i for i, v in enumerate(vars_)}
    names = [_name(v, var_labels) for v in vars_]
    with style(font_size=16, axes_linewidth=2):
        fig, ax = plt.subplots(figsize=figsize or (1.5 * p + 2, 1.35 * p + 1.5))
        filled = set()
        for _, row in pooled.table.iterrows():
            i, j = sorted((idx[row['var1']], idx[row['var2']]), reverse=True)
            filled.add((i, j))
            c = DIVERGING((np.clip(row['r'], -vmax, vmax) + vmax) / (2 * vmax))
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=c, edgecolor='white', linewidth=3))
            star = '*' if (row['ci_lo'] > 0 or row['ci_hi'] < 0) else ''
            ax.text(j + 0.5, i + 0.5, fmt_r(row['r']) + star, ha='center', va='center', fontsize=19,
                    fontweight='bold', color='white' if abs(row['r']) > 0.62 * vmax else 'black')
            ax.add_patch(Rectangle((i, j), 1, 1, facecolor='#F7F7F7', edgecolor='white', linewidth=3))
            ax.text(i + 0.5, j + 0.5, f"k = {int(row['k'])}\nN = {int(row['N']):,}", ha='center', va='center',
                    fontsize=12.5, color=PALETTE['gray_dark'], linespacing=1.4)
        for i in range(p):
            ax.add_patch(Rectangle((i, i), 1, 1, facecolor=PALETTE['neutral'], edgecolor='white', linewidth=3))
            for j in range(i):
                if (i, j) not in filled:
                    for (x, y) in [(j, i), (i, j)]:
                        ax.add_patch(Rectangle((x, y), 1, 1, facecolor='white', edgecolor=PALETTE['neutral'],
                                               hatch='//', linewidth=0))
                        ax.text(x + 0.5, y + 0.5, 'n/a', ha='center', va='center', fontsize=14, color=PALETTE['gray'])
        ax.set_xlim(0, p); ax.set_ylim(p, 0); ax.set_aspect('equal')
        ax.set_xticks(np.arange(p) + 0.5); ax.set_yticks(np.arange(p) + 0.5)
        ax.set_xticklabels(names, rotation=40, ha='right', rotation_mode='anchor', fontsize=17)
        ax.set_yticklabels(names, fontsize=17)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ticks = np.round(np.linspace(-vmax, vmax, 5), 2)
        sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(-vmax, vmax))
        cbar = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.03, ticks=ticks)
        cbar.ax.set_yticklabels([fmt_r(t) if t else '0' for t in ticks])
        cbar.set_label('Pooled $r$ (random effects)', fontsize=18, labelpad=10)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(labelsize=15, length=5)
        fig.tight_layout(pad=2)
    return fig


# --------------------------------------------------------------------------- audit map
def audit_map(data, audit_df=None, congruence_df=None, labels=None, var_labels=None, limit=4.0,
              sample_order='flags'):
    """Samples x cells grid colored by studentized deleted residual.

    Gray = not reported. Black frame = outlier. Cross = significant sign reversal.
    Right margin lists variables whose whole profile runs against the pooled pattern.
    """
    audit_df = run_audit(data) if audit_df is None else audit_df
    labels = labels or {}
    cells = data.cells()
    samples = data.samples
    if sample_order == 'flags':
        rev = (congruence_df.groupby('sample')['reversed_profile'].sum()
               if congruence_df is not None and len(congruence_df) else {})
        score = {}
        for smp, g in audit_df.groupby('sample'):
            flags = int(g['outlier'].sum() + g['sign_reversal'].sum() + rev.get(smp, 0))
            score[smp] = (flags, float(g['resid'].abs().max()) if g['resid'].notna().any() else 0.0)
        samples = sorted(samples, key=lambda smp: score.get(smp, (0, 0.0)), reverse=True)
    ri = {s: i for i, s in enumerate(samples)}
    ci = {c: j for j, c in enumerate(cells)}
    reversed_vars = {}
    if congruence_df is not None and len(congruence_df):
        for _, row in congruence_df[congruence_df['reversed_profile']].iterrows():
            reversed_vars.setdefault(row['sample'], []).append(_name(row['variable'], var_labels))

    nr, nc = len(samples), len(cells)
    with style(font_size=14, axes_linewidth=1.5):
        fig, ax = plt.subplots(figsize=(0.62 * nc + 9, 0.4 * nr + 3.6))
        ax.add_patch(Rectangle((0, 0), nc, nr, facecolor=PALETTE['missing'], linewidth=0, zorder=0))
        for _, row in audit_df.iterrows():
            i, j = ri[row['sample']], ci[(row['var1'], row['var2'])]
            if np.isnan(row['resid']):
                fc = 'white'
            else:
                fc = DIVERGING((np.clip(row['resid'], -limit, limit) + limit) / (2 * limit))
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=fc, edgecolor='white', linewidth=1.5, zorder=1))
            if row['outlier']:
                ax.add_patch(Rectangle((j + 0.06, i + 0.06), 0.88, 0.88, facecolor='none', edgecolor='black',
                                       linewidth=2.2, zorder=3))
            if row['sign_reversal']:
                ax.plot(j + 0.5, i + 0.5, marker='x', color='black', markersize=9, markeredgewidth=2.2, zorder=4)
        for j in range(1, nc):  # separate blocks of cells by their first variable
            if cells[j][0] != cells[j - 1][0]:
                ax.axvline(j, color='white', linewidth=5, zorder=2)
        ax.set_xlim(0, nc); ax.set_ylim(nr, 0)
        ax.set_xticks(np.arange(nc) + 0.5)
        ax.set_xticklabels([_cell_name(a, b, var_labels, sep='–') for a, b in cells], rotation=55,
                           ha='right', rotation_mode='anchor', fontsize=12.5)
        ax.set_yticks(np.arange(nr) + 0.5)
        ax.set_yticklabels([labels.get(s, s) for s in samples], fontsize=13)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        for s, vs in reversed_vars.items():
            ax.text(nc + 0.3, ri[s] + 0.5, 'reversed profile: ' + ', '.join(vs), va='center', fontsize=12.5,
                    color=PALETTE['red'], fontweight='bold', clip_on=False)
        sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(-limit, limit))
        cbar = fig.colorbar(sm, ax=ax, orientation='horizontal', fraction=0.025, pad=0.02, aspect=40,
                            location='top', shrink=0.5, anchor=(0.0, 0.0))
        cbar.set_label('Studentized deleted residual', fontsize=14, labelpad=6)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(labelsize=12)
        handles = [Patch(facecolor=PALETTE['missing'], label='Not reported'),
                   Patch(facecolor='white', edgecolor=PALETTE['neutral'], label='Too few samples (k < 4)'),
                   Patch(facecolor='none', edgecolor='black', linewidth=2.2, label='Outlier (|resid| > 2.5)'),
                   Line2D([0], [0], marker='x', color='black', linestyle='', markersize=9, markeredgewidth=2.2,
                          label='Significant sign reversal')]
        fig.legend(handles=handles, loc='upper right', ncols=2, fontsize=12.5, bbox_to_anchor=(0.98, 0.995))
        fig.tight_layout(pad=1.5)
    return fig


# --------------------------------------------------------------------------- funnel
def funnel(data, cells, panel_titles=None, color=None, method='REML', ncols=None):
    """Contour-enhanced funnel plots (Fisher z vs SE) with Egger's test in each title."""
    color = color or PALETTE['blue']
    ncols = ncols or min(len(cells), 5)
    nrows = int(np.ceil(len(cells) / ncols))
    with style(font_size=15, axes_linewidth=2):
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 4.4 * nrows + 0.6), squeeze=False)
        for ax in axes.flat[len(cells):]:
            ax.set_axis_off()
        for ax, (a, b) in zip(axes.flat, cells):
            d = data.cell(a, b)
            z, se = np.arctanh(d['r'].to_numpy(float)), 1 / np.sqrt(d['n'].to_numpy(float) - 3)
            res = pool(d['r'], d['n'], method)
            smax = max(se.max() * 1.1, 0.05)
            s = np.linspace(0, smax, 50)
            ax.fill_betweenx(s, -2.576 * s, 2.576 * s, color='#ECECEC', linewidth=0, zorder=0)
            ax.fill_betweenx(s, -1.96 * s, 1.96 * s, color='white', linewidth=0, zorder=0)
            ax.plot(res.mu_z - 1.96 * s, s, res.mu_z + 1.96 * s, s, color=PALETTE['gray'], linestyle='--', linewidth=1.3)
            ax.axvline(res.mu_z, color=color, linewidth=2, alpha=0.8)
            ax.axvline(0, color='black', alpha=0.3, linewidth=1.5, linestyle=':')
            ax.scatter(z, se, s=46, color=color, edgecolor='white', linewidth=0.8, alpha=0.85, zorder=3)
            ax.set_ylim(smax, 0)
            lim = max(np.abs(z).max(), 2.6 * smax) * 1.05
            ax.set_xlim(-lim, lim)
            ax.set_facecolor('#D6D6D6')
            _, _, p = egger_test(d['r'], d['n'])
            head = (panel_titles or {}).get((a, b), _cell_name(a, b, None))
            ax.set_title(f"{head}\nEgger $p$ = {p:.2f}" if p == p else head, fontsize=15)
            ax.set_xlabel("Fisher's $z$", fontsize=15)
            ax.set_ylabel('Standard error', fontsize=15)
            ax.tick_params(labelsize=12.5)
        handles = [Patch(facecolor='white', edgecolor=PALETTE['gray'], label='$p$ > .05'),
                   Patch(facecolor='#ECECEC', label='.01 < $p$ < .05'),
                   Patch(facecolor='#D6D6D6', label='$p$ < .01'),
                   Line2D([0], [0], color=color, linewidth=2, label='Pooled estimate')]
        fig.legend(handles=handles, loc='lower center', ncols=4, fontsize=13, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(pad=1.5, rect=(0, 0.06, 1, 1))
    return fig


# --------------------------------------------------------------------------- path diagram
def path_diagram(results, var_labels=None, figsize=None):
    """Path diagram for one or more regressions fitted to a pooled matrix (see ``stage2.regress``).

    Arrow width encodes |beta|; blue = positive, red = negative; dashed gray = CI includes 0.
    All results must share the same predictors.
    """
    results = list(results)
    preds = results[0].predictors
    if any(r.predictors != preds for r in results):
        raise ValueError('all results must share the same predictors')
    npred, nout = len(preds), len(results)
    ypred = np.linspace(0.92, 0.08, npred)
    yout = np.linspace(0.75, 0.25, nout) if nout > 1 else np.array([0.5])
    xp, xo, bw, bh = 0.14, 0.84, 0.22, 0.1
    with style(font_size=16):
        fig, ax = plt.subplots(figsize=figsize or (12, 1.25 * npred + 2))
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()

        def box(x, y, text, fc, ec, bold=False):
            ax.add_patch(FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh, boxstyle='round,pad=0.008,rounding_size=0.02',
                                        facecolor=fc, edgecolor=ec, linewidth=2, zorder=3))
            ax.text(x, y, text, ha='center', va='center', fontsize=17, zorder=4, fontweight='bold' if bold else None)

        for v, y in zip(preds, ypred):
            box(xp, y, _name(v, var_labels), '#F4F4F4', PALETTE['gray_dark'])
        for res, yo in zip(results, yout):
            box(xo, yo, _name(res.outcome, var_labels), 'white', 'black', bold=True)
            ax.text(xo, yo - bh / 2 - 0.035, f'$R^2$ = {fmt_r(res.r2)}', ha='center', va='top', fontsize=15,
                    color=PALETTE['gray_dark'])
            sig = res.significant
            for v, y in zip(preds, ypred):
                beta = res.beta[v]
                if sig[v]:
                    col, ls, alpha = (PALETTE['blue'] if beta > 0 else PALETTE['red']), '-', 0.9
                else:
                    col, ls, alpha = PALETTE['neutral'], (0, (4, 3)), 1.0
                start, end = (xp + bw / 2 + 0.005, y), (xo - bw / 2 - 0.005, yo)
                ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=18 + 30 * abs(beta),
                                             linewidth=1.2 + 22 * abs(beta), color=col, linestyle=ls, alpha=alpha,
                                             zorder=1, shrinkA=0, shrinkB=0))
                t = 0.2  # label near the predictor, before arrows cross
                lx, ly = start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1])
                txt = fmt_r(beta) + ('*' if sig[v] else '')
                ax.text(lx, ly, txt, ha='center', va='center', fontsize=14, zorder=5,
                        color=col if sig[v] else PALETTE['gray'], fontweight='bold' if sig[v] else None,
                        bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9))
        ax.text(0.0, -0.02, 'Standardized coefficients from the pooled matrix; * 95% CI excludes 0 '
                f'(effective N = {int(results[0].n_eff):,}). Predictor intercorrelations omitted.',
                fontsize=11.5, color=PALETTE['gray'], transform=ax.transAxes, va='top')
        fig.tight_layout(pad=1)
    return fig
