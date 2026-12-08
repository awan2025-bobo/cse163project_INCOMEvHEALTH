"""
Statistical analysis of the income-health relationship, using the joined
Census + PLACES data.

RQ2 - Outliers: fits each health measure on log(income), flags counties
      whose residual is more than 1.5 standard deviations from zero, tests
      whether outliers are spread evenly across regions (chi-square), and
      maps them.
RQ3 - Regions: fits a separate linear regression of each health measure
      on income for each Census region, tests whether the regional lines
      and slopes differ (F-tests on an interaction model), compares every
      pair of regions (slopes and correlations), and finds the regions
      with the strongest and weakest correlation.

All statistics are computed with statsmodels and all figures are made
with plotly. Tables are saved to results/ and figures to figures/. Run
clean_data.py and join_data.py first.
"""
import itertools
import os

import kaleido
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
from plotly.subplots import make_subplots
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.contingency_tables import Table
from statsmodels.stats.multitest import multipletests

import visualize

RESULTS = 'results/'
DATA = 'data/joined/census_places.csv'
INCOME = visualize.INCOME
LABELS = visualize.LABELS
MEASURES = ['DIABETES', 'OBESITY']
REGIONS = ['Northeast', 'Midwest', 'South', 'West']
OUTLIER_SD = 1.5
ALPHA = 0.05

LESS_HEALTHY = 'Less healthy than predicted'
HEALTHIER = 'Healthier than predicted'
AS_PREDICTED = 'As predicted'
CATEGORY_ORDER = [LESS_HEALTHY, HEALTHIER, AS_PREDICTED]
CATEGORY_COLORS = {LESS_HEALTHY: '#d73027', HEALTHIER: '#1a9850',
                   AS_PREDICTED: '#cccccc'}
REGION_COLORS = {'Northeast': '#636efa', 'Midwest': '#ef553b',
                 'South': '#00a67e', 'West': '#ab63fa'}
MEASURE_COLORS = {'DIABETES': '#c0392b', 'OBESITY': '#2471a3'}


# ---------- Data ----------

def load_data(path):
    """
    Reads the joined Census + PLACES data, drops the counties missing
    income or a health measure, and adds income in $10,000s and
    log(income) columns.
    """
    df = pd.read_csv(path, dtype={'FIPS': str})
    df = df.dropna(subset=[INCOME] + MEASURES).copy()
    df['income_10k'] = df[INCOME] / 10000
    df['log_income'] = np.log(df[INCOME])
    return df


# ---------- RQ2: outliers ----------

def flag_outliers(df, measure, predictor='log_income', cutoff=OUTLIER_SD):
    """
    Fits measure ~ predictor by least squares and returns (flagged,
    model). flagged is a copy of df with 'predicted', 'residual', and
    'category' columns. A county whose residual is more than cutoff
    standard deviations of the residuals above zero is less healthy than
    predicted; below zero, healthier than predicted.
    """
    model = smf.ols(f'{measure} ~ {predictor}', data=df).fit()
    flagged = df.copy()
    flagged['predicted'] = model.fittedvalues
    flagged['residual'] = model.resid
    limit = cutoff * flagged['residual'].std()
    flagged['category'] = AS_PREDICTED
    flagged.loc[flagged['residual'] > limit, 'category'] = LESS_HEALTHY
    flagged.loc[flagged['residual'] < -limit, 'category'] = HEALTHIER
    return flagged, model


def outlier_share(flagged, group):
    """
    Returns, for each value of group (e.g., region), the number of
    counties, the number in each outlier category, and the percent of
    the group's counties in each outlier category.
    """
    table = pd.crosstab(flagged[group], flagged['category'])
    for category in CATEGORY_ORDER:
        if category not in table.columns:
            table[category] = 0
    table = table[CATEGORY_ORDER]
    table.insert(0, 'counties', table.sum(axis=1))
    for category in [LESS_HEALTHY, HEALTHIER]:
        table['% ' + category.lower()] = (
            table[category] / table['counties'] * 100).round(1)
    return table


def region_clustering_test(flagged):
    """
    Chi-square test of independence between region and outlier category.
    A small p-value means outliers are not spread across regions in
    proportion to each region's number of counties. Returns (chi2, dof,
    p_value).
    """
    table = pd.crosstab(flagged['region'], flagged['category'])
    # shift_zeros=False: statsmodels otherwise adds 0.5 to empty cells,
    # which would change the standard Pearson chi-square statistic.
    test = Table(table, shift_zeros=False).test_nominal_association()
    return test.statistic, test.df, test.pvalue


# ---------- RQ3: regions ----------

def standardize_within_regions(df, measure):
    """
    Returns a copy of df with z_income and z_<measure> columns: income
    and measure standardized (mean 0, SD 1) within each region. In a
    regression of one on the other within a region, the slope equals
    that region's Pearson correlation r.
    """
    result = df.copy()
    groups = result.groupby('region')
    for column, name in [('income_10k', 'z_income'),
                         (measure, 'z_' + measure)]:
        mean = groups[column].transform('mean')
        sd = groups[column].transform('std')
        result[name] = (result[column] - mean) / sd
    return result


def region_contrast(fit, predictor, region_a, region_b):
    """
    Returns the contrast vector for 'slope of predictor in region_a minus
    slope in region_b' in a statsmodels fit of y ~ predictor * C(region).
    A region's slope is the predictor coefficient plus its interaction
    term (the reference region has no interaction term).
    """
    names = list(fit.params.index)

    def slope_vector(region):
        vector = np.zeros(len(names))
        vector[names.index(predictor)] = 1
        term = f'{predictor}:C(region)[T.{region}]'
        if term in names:
            vector[names.index(term)] = 1
        return vector

    return (slope_vector(region_a) - slope_vector(region_b)).reshape(1, -1)


def region_regressions(df, measure):
    """
    Fits measure ~ income_10k separately for each region with
    statsmodels. Returns one row per region with n, slope (per $10,000),
    its standard error and 95% CI, intercept, R², the slope's p-value,
    and the Pearson correlation r with its 95% CI (the slope of the
    within-region standardized regression).
    """
    standardized = standardize_within_regions(df, measure)
    rows = []
    for region in REGIONS:
        part = df[df['region'] == region]
        model = smf.ols(f'{measure} ~ income_10k', data=part).fit()
        z_part = standardized[standardized['region'] == region]
        z_model = smf.ols(f'z_{measure} ~ z_income', data=z_part).fit()
        r = z_model.params['z_income']
        r_low, r_high = z_model.conf_int().loc['z_income']
        slope_low, slope_high = model.conf_int().loc['income_10k']
        rows.append({
            'measure': measure, 'region': region, 'n': len(part),
            'slope_per_10k': model.params['income_10k'],
            'slope_se': model.bse['income_10k'],
            'slope_ci_low': slope_low, 'slope_ci_high': slope_high,
            'intercept': model.params['Intercept'],
            'r_squared': model.rsquared,
            'slope_p_value': model.pvalues['income_10k'],
            'r': r, 'r_ci_low': r_low, 'r_ci_high': r_high,
        })
    return pd.DataFrame(rows)


def pairwise_region_tests(df, measure):
    """
    Compares every pair of regions on slope and on correlation with
    statsmodels t-tests of contrasts in interaction models with robust
    (HC3) standard errors:
      - slopes: measure ~ income_10k * C(region)
      - correlations: the same model on data standardized within each
        region, whose regional slopes are the regional correlations.
    p-values are Bonferroni-adjusted for the number of pairs.
    """
    standardized = standardize_within_regions(df, measure)
    slope_fit = smf.ols(f'{measure} ~ income_10k * C(region)',
                        data=df).fit(cov_type='HC3')
    r_fit = smf.ols(f'z_{measure} ~ z_income * C(region)',
                    data=standardized).fit(cov_type='HC3')

    rows = []
    for a, b in itertools.combinations(REGIONS, 2):
        slope_test = slope_fit.t_test(
            region_contrast(slope_fit, 'income_10k', a, b))
        r_test = r_fit.t_test(region_contrast(r_fit, 'z_income', a, b))
        rows.append({'measure': measure, 'region_a': a, 'region_b': b,
                     'slope_diff': float(slope_test.effect[0]),
                     'slope_p': float(slope_test.pvalue),
                     'r_diff': float(r_test.effect[0]),
                     'r_p': float(r_test.pvalue)})
    pairs = pd.DataFrame(rows)
    for kind, label in [('slope', 'slopes_differ'),
                        ('r', 'correlations_differ')]:
        reject, adjusted, _, _ = multipletests(pairs[f'{kind}_p'],
                                               alpha=ALPHA,
                                               method='bonferroni')
        pairs[f'{kind}_p_adj'] = adjusted
        pairs[label] = reject
    columns = ['measure', 'region_a', 'region_b', 'slope_diff',
               'slope_p_adj', 'slopes_differ', 'r_diff', 'r_p_adj',
               'correlations_differ']
    return pairs[columns]


def region_difference_tests(df, measure):
    """
    F-tests on nested models of measure on income_10k and region:
      - 'Regional lines differ': one line for all counties vs. a
        separate intercept and slope per region.
      - 'Regional slopes differ': a separate intercept per region with
        one shared slope vs. a separate slope per region (the
        income:region interaction).
      - 'Regional slopes differ (robust)': the same interaction test as
        a Wald test with heteroscedasticity-robust (HC3) errors.
    Returns one row per test with F, degrees of freedom, and p-value.
    """
    single = smf.ols(f'{measure} ~ income_10k', data=df).fit()
    parallel = smf.ols(f'{measure} ~ income_10k + C(region)', data=df).fit()
    formula = f'{measure} ~ income_10k * C(region)'
    full = smf.ols(formula, data=df).fit()

    rows = []
    for name, reduced in [('Regional lines differ', single),
                          ('Regional slopes differ', parallel)]:
        test = anova_lm(reduced, full).iloc[1]
        rows.append({'measure': measure, 'test': name, 'F': test['F'],
                     'df_num': test['df_diff'],
                     'df_denom': full.df_resid,
                     'p_value': test['Pr(>F)']})

    robust = smf.ols(formula, data=df).fit(cov_type='HC3')
    names = list(robust.params.index)
    terms = [i for i, p in enumerate(names) if ':' in p]
    constraints = np.zeros((len(terms), len(names)))
    for row, column in enumerate(terms):
        constraints[row, column] = 1
    wald = robust.wald_test(constraints, use_f=True, scalar=True)
    rows.append({'measure': measure,
                 'test': 'Regional slopes differ (robust)',
                 'F': float(wald.fvalue), 'df_num': len(terms),
                 'df_denom': robust.df_resid,
                 'p_value': float(wald.pvalue)})
    return pd.DataFrame(rows)


def strongest_and_weakest(regional):
    """
    Returns (strongest, weakest): the regions with the largest and
    smallest absolute correlation in regional.
    """
    strength = regional.set_index('region')['r'].abs()
    return strength.idxmax(), strength.idxmin()


# ---------- Figures ----------

def with_counts(categories):
    """Maps each category to a label with its count, e.g. 'X (n = 5)'."""
    counts = categories.value_counts()
    return {c: f'{c} (n = {counts.get(c, 0)})' for c in CATEGORY_ORDER}


def plot_outlier_map(flagged, measure, counties, name):
    """County map of outlier categories; white counties have no data."""
    names = with_counts(flagged['category'])
    df = flagged.assign(category=flagged['category'].map(names))
    fig = px.choropleth(
        df, geojson=counties, locations='FIPS', color='category',
        scope='usa', color_discrete_map={names[c]: CATEGORY_COLORS[c]
                                         for c in CATEGORY_ORDER},
        category_orders={'category': [names[c] for c in CATEGORY_ORDER]},
        labels={'category': 'County'},
        title=f'Counties with {measure.lower()} far from what their income '
              'predicts (white = no data)')
    fig.update_traces(marker_line_width=0)
    fig.update_geos(showland=True, landcolor='white', showsubunits=True,
                    subunitcolor='#555555', subunitwidth=0.6)
    visualize.save(fig, name)


def plot_outlier_scatter(flagged, model, measure, name):
    """
    Scatter of measure vs. income colored by outlier category, with the
    fitted log(income) curve and the ±1.5 SD outlier cutoffs.
    """
    names = with_counts(flagged['category'])
    df = flagged.assign(category=flagged['category'].map(names))
    fig = px.scatter(
        df, x=INCOME, y=measure, color='category', opacity=0.55,
        render_mode='svg', labels={**LABELS, 'category': 'County'},
        color_discrete_map={names[c]: CATEGORY_COLORS[c]
                            for c in CATEGORY_ORDER},
        category_orders={'category': [names[c] for c in CATEGORY_ORDER]},
        title=f'{LABELS[measure]} vs. income: counties far from the '
              'fitted curve')
    xs = np.linspace(df[INCOME].min(), df[INCOME].max(), 200)
    a, b = model.params['Intercept'], model.params['log_income']
    curve = a + b * np.log(xs)
    limit = OUTLIER_SD * flagged['residual'].std()
    fig.add_trace(go.Scatter(x=xs, y=curve, mode='lines',
                             name='Fitted: a + b × ln(income)',
                             line={'color': 'black', 'width': 3}))
    for offset, label in [(limit, '±1.5 SD cutoff'), (-limit, None)]:
        fig.add_trace(go.Scatter(x=xs, y=curve + offset, mode='lines',
                                 name=label, showlegend=label is not None,
                                 line={'color': 'black', 'width': 1.5,
                                       'dash': 'dash'}))
    visualize.save(fig, name)


def plot_by_region(df, measure, regional, name):
    """
    2 x 2 grid of measure vs. income, one panel per region, each with its
    own trend line; the panel title gives n, r, and the slope.
    """
    by_region = regional.set_index('region')
    titles = [f"<b>{region}</b> (n = {by_region.loc[region, 'n']})<br>"
              f"r = {by_region.loc[region, 'r']:.2f}, slope = "
              f"{by_region.loc[region, 'slope_per_10k']:.2f} per $10k"
              for region in REGIONS]
    fig = make_subplots(rows=2, cols=2, subplot_titles=titles,
                        shared_xaxes=True, shared_yaxes=True,
                        horizontal_spacing=0.06, vertical_spacing=0.13)
    for i, region in enumerate(REGIONS):
        row, col = i // 2 + 1, i % 2 + 1
        part = df[df['region'] == region]
        fig.add_trace(go.Scatter(
            x=part[INCOME], y=part[measure], mode='markers',
            marker={'color': REGION_COLORS[region], 'opacity': 0.4,
                    'size': 5},
            name='County', showlegend=i == 0), row=row, col=col)
        xs = np.array([part[INCOME].min(), part[INCOME].max()])
        ys = (by_region.loc[region, 'intercept']
              + by_region.loc[region, 'slope_per_10k'] * xs / 10000)
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode='lines', name='Regional trend',
            line={'color': 'black', 'width': 2.5}, showlegend=i == 0),
            row=row, col=col)
    fig.update_xaxes(title_text=LABELS[INCOME], row=2)
    fig.update_yaxes(title_text=LABELS[measure], col=1)
    fig.update_annotations(font_size=13)
    fig.update_layout(title=f'{LABELS[measure]} vs. median household '
                            'income, by Census region')
    visualize.save(fig, name, height=800)


def plot_region_correlations(regional_all):
    """
    Grouped bar chart of the income-health correlation in each region,
    for both measures, with 95% confidence intervals.
    """
    fig = go.Figure()
    for measure in MEASURES:
        part = regional_all[regional_all['measure'] == measure]
        fig.add_trace(go.Bar(
            x=part['region'], y=part['r'], name=LABELS[measure],
            marker_color=MEASURE_COLORS[measure],
            error_y={'type': 'data', 'symmetric': False,
                     'array': part['r_ci_high'] - part['r'],
                     'arrayminus': part['r'] - part['r_ci_low']}))
    fig.update_layout(barmode='group',
                      title='Correlation between income and health by '
                            'region (bars: 95% confidence intervals)',
                      xaxis_title='Census region',
                      yaxis_title='Pearson r (more negative = stronger)',
                      yaxis_range=[-1, 0])
    visualize.save(fig, 'region_correlations.png')


# ---------- Main ----------

def analyze_outliers(df, measure, counties):
    """Runs, prints, saves, and plots the RQ2 outlier analysis."""
    linear_r2 = smf.ols(f'{measure} ~ income_10k', data=df).fit().rsquared
    flagged, model = flag_outliers(df, measure)
    print(f'\n===== Outliers: {measure} =====')
    print(f'R² linear income: {linear_r2:.3f}, '
          f'R² log income: {model.rsquared:.3f}')
    print(f'Cutoff: ±{OUTLIER_SD * flagged["residual"].std():.2f} '
          'percentage points')
    print(flagged['category'].value_counts().to_string())

    by_region = outlier_share(flagged, 'region')
    print('By region:')
    print(by_region.to_string())
    chi2, dof, p_value = region_clustering_test(flagged)
    # p-values below about 1e-16 are reported by statsmodels as 0.
    p_text = 'p < 1e-15' if p_value < 1e-15 else f'p = {p_value:.2e}'
    print(f'Chi-square (region x category): chi2 = {chi2:.1f}, '
          f'df = {dof}, {p_text}')
    by_state = outlier_share(flagged, 'StateAbbr')
    for category in [LESS_HEALTHY, HEALTHIER]:
        top = by_state[category].sort_values(ascending=False).head(5)
        print(f'Top states, {category.lower()}:',
              ', '.join(f'{s} ({n})' for s, n in top.items()))

    outliers = flagged[flagged['category'] != AS_PREDICTED]
    outliers = outliers.sort_values('residual', ascending=False)
    columns = ['FIPS', 'NAME', 'region', INCOME, measure, 'predicted',
               'residual', 'category']
    outliers[columns].round(2).to_csv(
        f'{RESULTS}outliers_{measure.lower()}.csv', index=False)
    by_region.to_csv(f'{RESULTS}outliers_{measure.lower()}_by_region.csv')

    plot_outlier_map(flagged, measure, counties,
                     f'outlier_map_{measure.lower()}.png')
    plot_outlier_scatter(flagged, model, measure,
                         f'outlier_scatter_{measure.lower()}.png')


def analyze_regions(df, measure):
    """
    Runs, prints, and plots the RQ3 regional analysis. Returns the
    regional regressions, pairwise tests, and difference tests.
    """
    regional = region_regressions(df, measure)
    pairwise = pairwise_region_tests(df, measure)
    differences = region_difference_tests(df, measure)
    strongest, weakest = strongest_and_weakest(regional)

    print(f'\n===== Regions: {measure} =====')
    print(regional.drop(columns='measure').round(3).to_string(index=False))
    print(differences.drop(columns='measure').to_string(index=False))
    print(pairwise.drop(columns='measure').round(4).to_string(index=False))
    print(f'Strongest correlation: {strongest}; weakest: {weakest}')

    plot_by_region(df, measure, regional,
                   f'{measure.lower()}_by_region_scatter.png')
    return regional, pairwise, differences


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(visualize.FIGURES, exist_ok=True)
    kaleido.start_sync_server(silence_warnings=True)

    df = load_data(DATA)
    counties = visualize.load_county_shapes()
    print(f'Counties analyzed: {len(df)}')

    regional_all, pairwise_all, differences_all = [], [], []
    for measure in MEASURES:
        analyze_outliers(df, measure, counties)
        regional, pairwise, differences = analyze_regions(df, measure)
        regional_all.append(regional)
        pairwise_all.append(pairwise)
        differences_all.append(differences)

    regional_all = pd.concat(regional_all)
    plot_region_correlations(regional_all)
    regional_all.round(4).to_csv(f'{RESULTS}region_regressions.csv',
                                 index=False)
    pd.concat(pairwise_all).round(4).to_csv(
        f'{RESULTS}region_pairwise_tests.csv', index=False)
    pd.concat(differences_all).to_csv(
        f'{RESULTS}region_difference_tests.csv', index=False)
    kaleido.stop_sync_server(silence_warnings=True)


if __name__ == '__main__':
    main()
