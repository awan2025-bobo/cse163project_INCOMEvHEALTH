"""
Tests for the EDA code in clean_data.py, join_data.py, eda.py, and
visualize.py.

Part 1 runs each function on small hand-made inputs whose correct
outputs were worked out by hand. Part 2 runs sanity checks on the real
cleaned and joined files, which must already exist (run clean_data.py
and join_data.py first).

Run with:  python test_eda.py   or   python -m pytest test_eda.py
"""
import math

import numpy as np
import pandas as pd
import plotly.express as px

import analysis
import clean_data
import eda
import join_data
import visualize


# ---------- Part 1: small hand-made inputs ----------

def test_parse_census():
    """
    Census API rows: header first, all strings, -666666666 for missing.
    """
    rows = [
        ['NAME', 'S1901_C01_012E', 'state', 'county'],
        ['Autauga County, Alabama', '69841', '01', '001'],
        ['Esmeralda County, Nevada', '-666666666', '32', '009'],
        ['Kalawao County, Hawaii', '-999999999', '15', '005'],
    ]
    df = clean_data.parse_census(rows)
    assert list(df['FIPS']) == ['01001', '32009', '15005']
    assert df.loc[0, 'MEDIAN_HH_INCOME_2023'] == 69841
    assert math.isnan(df.loc[1, 'MEDIAN_HH_INCOME_2023'])
    assert math.isnan(df.loc[2, 'MEDIAN_HH_INCOME_2023'])
    assert len(df) == 3  # header row is not treated as data


def test_clean_food_values():
    """Food Atlas: -9999 and -8888 become NaN; FIPS keeps leading zero."""
    df = pd.DataFrame({
        'FIPS': ['1001', '01003', '02010'],
        'Value': ['12.5', '-9999', '-8888'],
    })
    result = clean_data.clean_food_values(df)
    assert list(result['FIPS']) == ['01001', '01003', '02010']
    assert result.loc[0, 'Value'] == 12.5
    assert result['Value'].isna().sum() == 2


def test_to_wide():
    """
    Long to wide: one row per county, one column per variable, and a
    county whose values are all missing is kept (not silently dropped).
    """
    long = pd.DataFrame({
        'FIPS': ['01001', '01001', '01003', '01003', '01005', '01005'],
        'Variable_Code': ['A', 'B', 'A', 'B', 'A', 'B'],
        'Value': [1.0, 2.0, 3.0, np.nan, np.nan, np.nan],
    })
    wide = clean_data.to_wide(long, ['FIPS'], 'Variable_Code', 'Value')
    assert list(wide['FIPS']) == ['01001', '01003', '01005']
    assert list(wide.columns) == ['FIPS', 'A', 'B']
    assert wide.loc[0, 'A'] == 1.0 and wide.loc[0, 'B'] == 2.0
    assert wide.loc[1, 'A'] == 3.0 and math.isnan(wide.loc[1, 'B'])
    assert wide.loc[2, ['A', 'B']].isna().all()


def test_add_region():
    """One state from each region, plus Puerto Rico (no region)."""
    df = pd.DataFrame({'FIPS': ['53033', '36061', '17031', '48201',
                                '72001']})
    result = join_data.add_region(df)
    assert list(result['region'][:4]) == ['West', 'Northeast', 'Midwest',
                                          'South']
    assert pd.isna(result.loc[4, 'region'])


def test_regions_cover_all_states():
    """50 states + DC, each in exactly one region."""
    states = [s for codes in join_data.REGIONS.values() for s in codes]
    assert len(states) == 51
    assert len(set(states)) == 51


def test_joins_and_unmatched():
    """
    Census has 3 counties, PLACES has 2 of them plus one Census lacks.
    The inner join keeps exactly the 2 shared counties.
    """
    census = pd.DataFrame({'FIPS': ['01001', '01003', '21001'],
                           'NAME': ['A', 'B', 'Adair County, Kentucky'],
                           'MEDIAN_HH_INCOME_2023': [50000, 60000, 40000]})
    places = pd.DataFrame({'FIPS': ['01001', '01003', '99999'],
                           'StateAbbr': ['AL', 'AL', 'ZZ'],
                           'LocationName': ['A', 'B', 'Z'],
                           'DIABETES': [12.0, 10.0, 9.0]})
    food = pd.DataFrame({'FIPS': ['01001'], 'State': ['AL'],
                         'County': ['A'], 'PCT_LACCESS_POP19': [20.0]})

    joined = join_data.join_census_places(census, places)
    assert list(joined['FIPS']) == ['01001', '01003']
    assert list(joined['DIABETES']) == [12.0, 10.0]
    assert list(joined['region']) == ['South', 'South']
    assert 'LocationName' not in joined.columns

    missing = join_data.unmatched(census, places, 'Census', 'PLACES')
    assert list(missing['Census']['FIPS']) == ['21001']
    assert list(missing['PLACES']['FIPS']) == ['99999']

    with_food = join_data.join_with_food(joined, food)
    assert list(with_food['FIPS']) == ['01001']
    assert 'State' not in with_food.columns


def test_missing_summary():
    """Column a: 1 of 4 missing (25%); b: 2 of 4 (50%); c: none."""
    df = pd.DataFrame({'a': [1, np.nan, 3, 4],
                       'b': [np.nan, np.nan, 1, 2],
                       'c': [1, 2, 3, 4]})
    summary = eda.missing_summary(df)
    assert list(summary.index) == ['b', 'a', 'c']
    assert summary.loc['a', 'missing'] == 1
    assert summary.loc['a', 'percent_missing'] == 25.0
    assert summary.loc['b', 'percent_missing'] == 50.0
    assert summary.loc['c', 'missing'] == 0


def test_seven_number_summary():
    """
    For 1, 2, 3, 4, 5 (and one NaN, which must be ignored), by hand:
    mean 3, std 1.58, min 1, Q1 2, median 3, Q3 4, max 5.
    """
    df = pd.DataFrame({'x': [1, 2, 3, 4, 5, np.nan]})
    summary = eda.seven_number_summary(df, ['x'])
    row = summary.loc['x']
    assert list(summary.columns) == ['mean', 'std_dev', 'min', 'Q1',
                                     'median', 'Q3', 'max']
    assert row['mean'] == 3
    assert row['std_dev'] == 1.58
    assert (row['min'], row['Q1'], row['median']) == (1, 2, 3)
    assert (row['Q3'], row['max']) == (4, 5)


def test_category_counts():
    """Counts include missing values as their own category."""
    df = pd.DataFrame({'region': ['South', 'South', 'West', None]})
    counts = eda.category_counts(df, 'region')
    as_dict = dict(zip(counts['region'].fillna('NaN'), counts['count']))
    assert as_dict == {'South': 2, 'West': 1, 'NaN': 1}


def test_ols_trendline():
    """
    plotly's statsmodels OLS trend line through points exactly on
    y = 2x + 1 has intercept 1, slope 2, and r = 1, and is shown in the
    legend.
    """
    df = pd.DataFrame({'x': [0.0, 1.0, 2.0, 3.0]})
    df['y'] = 2 * df['x'] + 1
    fig = px.scatter(df, x='x', y='y', trendline='ols')
    visualize.style_trendlines(fig)
    intercept, slope, r = visualize.fit_line(visualize.ols_fits(fig)[0])
    assert np.allclose([intercept, slope, r], [1, 2, 1])
    line = fig.data[1]
    assert line.showlegend and line.name == 'Linear trend (OLS)'


def test_trendline_label():
    """
    A slope of -0.0000848 per dollar is -0.848 per $10,000; r = -0.5
    gives R² = 0.25.
    """
    label = visualize.trendline_label(-0.0000848, 16.8, -0.5)
    assert label == ('y = 16.80 − 0.848 × (income / $10,000)<br>'
                     'r = -0.500,  R² = 0.250')


def test_flag_outliers():
    """
    Eight points on y = x plus one point far above the line: only that
    point is flagged, as less healthy than predicted (high residual).
    """
    df = pd.DataFrame({'x': [1, 2, 3, 4, 5, 6, 7, 8, 9],
                       'DIABETES': [1, 2, 3, 4, 5, 6, 7, 8, 30]})
    flagged, _ = analysis.flag_outliers(df, 'DIABETES', predictor='x')
    categories = flagged['category']
    assert categories.iloc[-1] == analysis.LESS_HEALTHY
    assert (categories.iloc[:-1] == analysis.AS_PREDICTED).all()
    # Residuals of a least-squares fit always sum to zero.
    assert abs(flagged['residual'].sum()) < 1e-9


def test_outlier_share():
    """Region A: 1 of 2 counties less healthy (50%); B: 1 of 1 healthier."""
    flagged = pd.DataFrame({
        'region': ['A', 'A', 'B'],
        'category': [analysis.LESS_HEALTHY, analysis.AS_PREDICTED,
                     analysis.HEALTHIER]})
    table = analysis.outlier_share(flagged, 'region')
    assert table.loc['A', 'counties'] == 2
    assert table.loc['A', '% less healthy than predicted'] == 50.0
    assert table.loc['B', '% healthier than predicted'] == 100.0


def test_region_clustering_test():
    """
    Region A's counties are all less healthy and B's all healthier. By
    hand, each expected count is 5, so chi2 = 4 x (10 - 5)² / 5 = 20
    with (2 - 1) x (2 - 1) = 1 degree of freedom.
    """
    flagged = pd.DataFrame({
        'region': ['A'] * 10 + ['B'] * 10,
        'category': [analysis.LESS_HEALTHY] * 10
        + [analysis.HEALTHIER] * 10})
    chi2, dof, p_value = analysis.region_clustering_test(flagged)
    assert np.isclose(chi2, 20) and dof == 1
    assert p_value < 0.001


def test_regional_r_matches_pearson():
    """
    The r from the within-region standardized statsmodels regression
    equals the ordinary Pearson correlation computed by pandas.
    """
    rng = np.random.default_rng(163)
    df = pd.DataFrame({'region': np.repeat(analysis.REGIONS, 50),
                       'income_10k': rng.normal(6, 2, 200)})
    df['DIABETES'] = 15 - 0.7 * df['income_10k'] + rng.normal(0, 1, 200)
    regional = analysis.region_regressions(df, 'DIABETES')
    for _, row in regional.iterrows():
        part = df[df['region'] == row['region']]
        assert np.isclose(row['r'], part['income_10k'].corr(
            part['DIABETES']))
        assert row['r_ci_low'] < row['r'] < row['r_ci_high']


def test_region_regressions_and_strongest():
    """
    Each region's points lie near its own line (slopes -1, -2, -3, -4
    per $10,000). The offsets +0.1, -0.1, -0.1, +0.1 sum to zero and are
    uncorrelated with income, so the slopes are recovered exactly while
    r stays just above -1.
    """
    rows = []
    for slope, region in zip([-1, -2, -3, -4], analysis.REGIONS):
        for income_10k, offset in zip([3, 5, 7, 9], [0.1, -0.1, -0.1, 0.1]):
            rows.append({'region': region, 'income_10k': income_10k,
                         'DIABETES': 50 + slope * income_10k + offset})
    df = pd.DataFrame(rows)
    regional = analysis.region_regressions(df, 'DIABETES')
    assert np.allclose(regional['slope_per_10k'], [-1, -2, -3, -4])
    assert (regional['r'] < -0.99).all()
    pairwise = analysis.pairwise_region_tests(df, 'DIABETES')
    assert len(pairwise) == 6  # 4 regions -> 6 pairs
    # Northeast (-1) minus Midwest (-2) = 1; South (-3) minus West
    # (-4) = 1; Northeast minus West = 3.
    diffs = pairwise.set_index(['region_a', 'region_b'])['slope_diff']
    assert np.isclose(diffs[('Northeast', 'Midwest')], 1)
    assert np.isclose(diffs[('South', 'West')], 1)
    assert np.isclose(diffs[('Northeast', 'West')], 3)
    assert pairwise['slopes_differ'].all()
    strongest, weakest = analysis.strongest_and_weakest(
        regional.assign(r=[-0.4, -0.58, -0.68, -0.46]))
    assert (strongest, weakest) == ('South', 'Northeast')


# ---------- Part 2: sanity checks on the real data ----------

def load(path):
    """
    Reads a cleaned or joined CSV file, keeping FIPS codes as strings.

    Parameters:
        path (str): path to the CSV file.

    Returns:
        DataFrame: the file's contents.
    """
    return pd.read_csv(path, dtype={'FIPS': str})


def test_real_fips_codes():
    """Every dataset has unique, 5-digit FIPS codes."""
    for path in ['data/core/census_income.csv',
                 'data/core/places_health.csv',
                 'data/core/food_atlas.csv',
                 'data/joined/census_places.csv',
                 'data/joined/census_places_food.csv']:
        df = load(path)
        assert df['FIPS'].str.fullmatch(r'\d{5}').all(), path
        assert df['FIPS'].is_unique, path


def test_real_values_in_range():
    """
    No missing-value codes survived cleaning: percentages are between
    0 and 100, and income is positive and realistic.
    """
    df = load('data/joined/census_places_food.csv')
    percents = ['DIABETES', 'OBESITY', 'BPHIGH', 'CHD', 'CSMOKING', 'LPA',
                'ACCESS2', 'CHECKUP', 'GHLTH', 'MHLTH', 'DEPRESSION',
                'PCT_LACCESS_POP19', 'POVRATE21', 'PCT_SNAP22']
    for column in percents:
        values = df[column].dropna()
        assert values.between(0, 100).all(), column
    income = df['MEDIAN_HH_INCOME_2023'].dropna()
    assert income.between(10000, 300000).all()
    numbers = df.select_dtypes('number')
    assert (numbers < 0).sum().sum() == 0  # no -9999/-8888 codes left


def test_real_join_counts():
    """
    The joins lose exactly the counties we expect: all of Kentucky (21),
    Pennsylvania (42), and Puerto Rico (72), and nothing else. Loving
    County, TX, which has no PLACES estimates, is kept with NaN values.
    """
    census = load('data/core/census_income.csv')
    places = load('data/core/places_health.csv')
    joined = load('data/joined/census_places.csv')
    joined_food = load('data/joined/census_places_food.csv')

    assert len(joined) == len(places) == 2957
    assert len(joined_food) == len(joined)
    lost = census[~census['FIPS'].isin(joined['FIPS'])]
    lost_states = lost['FIPS'].str[:2].value_counts().to_dict()
    assert lost_states == {'21': 120, '72': 78, '42': 67}
    assert joined['region'].notna().all()
    loving = joined[joined['FIPS'] == '48301']
    assert len(loving) == 1 and loving['DIABETES'].isna().all()


def main():
    """
    Runs every function in this file whose name starts with 'test_'
    and prints each one's name as it passes. Each test takes no
    parameters, returns None, and raises AssertionError if a check
    fails, which stops the run.

    Parameters:
        None.

    Returns:
        None.
    """
    tests = [value for name, value in globals().items()
             if name.startswith('test_') and callable(value)]
    for test in tests:
        test()
        print('passed', test.__name__)
    print(f'All {len(tests)} tests passed.')


if __name__ == '__main__':
    main()
