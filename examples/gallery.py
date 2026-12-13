"""Build every gallery figure from the synthetic example data.

    python examples/gallery.py            # writes docs/gallery/*.png and *.pdf
"""
import os

import pandas as pd

import masemviz as mv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'docs', 'gallery')

TRAITS = ['O', 'C', 'E', 'A', 'N']
NAMES = {'O': 'Openness', 'C': 'Conscientiousness', 'E': 'Extraversion', 'A': 'Agreeableness',
         'N': 'Neuroticism', 'Trust': 'Trust in AI', 'Concern': 'AI concern'}

wide = pd.read_csv(os.path.join(HERE, 'example_data.csv'))
data = mv.CorrelationData.from_wide(wide, sample='sample', n='n', meta=['country', 'matrix'],
                                    variables=TRAITS + ['Trust', 'Concern'])
pooled = mv.pool_matrix(data)


def save(fig, name):
    print(mv.save(fig, os.path.join(OUT, name)))


# 1. Orchard plot: every sample under every pooled estimate
save(mv.orchard(data, {'Trust in AI': [(t, 'Trust') for t in TRAITS],
                       'AI concern': [(t, 'Concern') for t in TRAITS]},
                category_labels=[NAMES[t] for t in TRAITS],
                ylabel='Correlation with attitude toward AI ($r$)'), 'orchard')

# 2. Pooled matrix with coverage
save(mv.matrix_heatmap(pooled, var_labels=NAMES), 'pooled_matrix')

# 3. Forest plot grouped by matrix completeness
save(mv.forest(data, [(t, 'Trust') for t in TRAITS], group='matrix',
               group_labels={'full': 'Full correlation matrices', 'partial': 'Trait–outcome correlations only'},
               panel_titles={(t, 'Trust'): NAMES[t] for t in TRAITS}, title='Trust in AI'), 'forest')

# 4. Coding audit
aud = mv.audit(data)
cong = mv.profile_congruence(data)
print(mv.summarize(aud, cong).head(5))
save(mv.audit_map(data, aud, cong, var_labels={t: t for t in TRAITS} | {'Trust': 'Tru', 'Concern': 'Con'}),
     'audit_map')

# 5. Funnel plots
save(mv.funnel(data, [(t, 'Trust') for t in TRAITS], panel_titles={(t, 'Trust'): NAMES[t] for t in TRAITS}),
     'funnel')

# 6. Stage-2 path diagram, fitted after removing the flagged sample
clean = mv.pool_matrix(data.subset(data.df['sample'] != 'Study 07'))
models = [mv.regress(clean, outcome, TRAITS) for outcome in ('Trust', 'Concern')]
save(mv.path_diagram(models, var_labels=NAMES), 'path_diagram')
