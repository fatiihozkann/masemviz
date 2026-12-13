<div align="center">

<h1><code>masemviz</code></h1>

**Publication figures and coding audits for meta-analytic correlation matrices.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25143174.svg)](https://doi.org/10.5281/zenodo.25143174)

</div>

Meta-analytic structural equation modeling (MASEM) starts from a stack of correlation
matrices coded from primary studies, many of them incomplete. R has `metaSEM` for the
modeling, but in Python there has been no tool for *looking at* this kind of data:
what each cell rests on, which coded values look wrong, and what the pooled model says.
`masemviz` fills that gap with one `pip install` and a pandas DataFrame.

```python
import masemviz as mv

data   = mv.CorrelationData.from_wide(df, sample='sample', n='n')   # columns like "O_C", "O_Trust"
pooled = mv.pool_matrix(data)                                       # random effects, Fisher z, REML
mv.audit_map(data).savefig('audit.png')                             # find miscoded effect sizes
```

## What is new here

**1. A coding audit for coded effect sizes.** Reverse-scored subscales and transcription errors are
easy to miss in a meta-analysis, and once they are pooled nobody sees them again. `mv.audit` and
`mv.profile_congruence` give every coded correlation three checks:

| Check | What it catches |
|---|---|
| Studentized deleted residual (Viechtbauer & Cheung, 2010) | single values far from the leave-one-out pooled estimate |
| Significant sign reversal | sample and pooled CIs both exclude zero, with opposite signs |
| Profile congruence (Tucker's φ) | a variable whose *whole profile* of correlations runs against the pooled pattern, the signature of a reverse-scored scale |

<img src="docs/gallery/audit_map.png" width="900">

The example data has two planted errors: Study 07 reports its Concern scale reverse-scored, and
Study 19 has a mistyped Extraversion–Trust value. The audit ranks Study 07 first and frames the
Study 19 cell. On a real Big Five × AI-attitude dataset the audit flagged the same rows a careful
manual check found (reverse-scored GAAIS negative subscales and single-trait outliers), plus a
trait intercorrelation of the wrong sign that the manual check missed.

**2. Path diagrams from the pooled matrix.** `mv.regress` fits standardized regressions to the
pooled matrix, a quick stage 2, and `mv.path_diagram` draws them: arrow width shows |β|, color shows
sign, and dashed arrows mark CIs that include zero.

<img src="docs/gallery/path_diagram.png" width="640">

**3. Orchard plots for correlations.** Every sample sits under its pooled estimate, together with the
95% CI and the 95% prediction interval, so heterogeneity is visible rather than buried in an I².

<img src="docs/gallery/orchard.png" width="900">

## Standard figures, done properly

**Pooled matrix with coverage.** The lower triangle shows pooled r, the upper triangle shows k and N for
each cell, and cells with no data are hatched.

<img src="docs/gallery/pooled_matrix.png" width="560">

**Multi-panel forest plots**, with rows grouped by any metadata column (here, full vs. partial matrices).

<img src="docs/gallery/forest.png" width="900">

**Contour-enhanced funnel plots** with Egger's test in each panel title.

<img src="docs/gallery/funnel.png" width="900">

## Install

```bash
pip install git+https://github.com/fatiihozkann/masemviz
```

## Gallery from scratch

```bash
python examples/make_example_data.py   # synthetic dataset with two planted coding errors
python examples/gallery.py             # writes docs/gallery/*.png and *.pdf
```

## API

| Function | Purpose |
|---|---|
| `CorrelationData.from_wide / from_long` | load coded correlations; checks ranges, merges duplicates, rejects conflicts |
| `pool`, `pool_cell`, `pool_matrix` | random effects on Fisher z (REML, DL or FE), CI, prediction interval, τ², Q, I² |
| `egger_test` | funnel asymmetry |
| `audit`, `profile_congruence`, `summarize` | coding audit, as a tidy DataFrame plus a per-sample ranking |
| `regress` | standardized regression from the pooled matrix |
| `orchard`, `forest`, `matrix_heatmap`, `audit_map`, `funnel`, `path_diagram` | figures; each returns a matplotlib `Figure` |
| `save(fig, stem)` | 300-dpi PNG and vector PDF with editable text |

Plot functions use a local style context, so they never change your global matplotlib settings.

## Scope and validation

* Pooling is univariate (one cell at a time). It is meant for description, audits and figures.
  For inference on the structural model, fit TSSEM or OSMASEM in
  [`metaSEM`](https://github.com/mikewlcheung/metasem); its stage-1 estimates pool all cells
  jointly and can differ slightly.
* `regress` uses an effective N (the harmonic mean of the cell Ns) for its standard errors, which
  is an approximation.
* Tests check REML τ² against direct likelihood maximization, recover OLS betas from a
  simulated matrix, and confirm that the audit finds the planted errors (`pytest`).

## License

MIT

## Citation

If you use masemviz, please cite the version you used. For v0.1.0:

> Ozkan, F. (2026). *masemviz: Visualization and coding audit tools for meta-analytic structural equation modeling* (Version 0.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25143175

The concept DOI [10.5281/zenodo.25143174](https://doi.org/10.5281/zenodo.25143174) always resolves to the latest version.
