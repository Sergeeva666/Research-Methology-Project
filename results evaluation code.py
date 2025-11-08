import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import statsmodels.stats.multicomp as mc
from scipy.stats import ttest_ind
from itertools import combinations

# Load data
df = pd.read_csv('simulated_nudge_study.csv')

# Ensure 'group' is a category
df['group'] = df['group'].astype('category')

# Omnibus one-way ANOVA (4 groups)
aov = smf.ols('prop_healthy ~ C(group)', data=df).fit()
anova_table = sm.stats.anova_lm(aov, typ=2)
print('Omnibus ANOVA Results:\n', anova_table)
# Numerator df will be 3 (=4-1), denominator df = 396.

# For post-hoc comparisons (Tukey’s HSD)
comp = mc.MultiComparison(df['prop_healthy'], df['group'])
post_hoc = comp.tukeyhsd()
print('\nPost-hoc Comparisons (Tukey HSD):\n', post_hoc.summary())

# For pairwise t-tests with Bonferroni correction:
for g1, g2 in combinations(df['group'].cat.categories, 2):
    s1 = df[df['group'] == g1]['prop_healthy']
    s2 = df[df['group'] == g2]['prop_healthy']
    tstat, pval = ttest_ind(s1, s2)
    print(f"{g1} vs {g2}: t={tstat:.2f}, p={pval:.4f}")

# Group means
print('\nGroup Means:')
print(df.groupby('group')['prop_healthy'].mean())
