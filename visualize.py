"""
Creates the EDA visualizations for the two joined datasets with plotly
and saves them as PNG files in figures/.

Census + PLACES (RQ1-RQ3):
    1. diabetes_vs_income.png    - scatter with OLS trend line
    2. obesity_vs_income.png     - scatter with OLS trend line
    3. diabetes_by_region.png    - box plot per Census region
    4. diabetes_map.png          - county map of diabetes prevalence
Census + PLACES + Food Atlas:
    5. food_access_vs_diabetes.png - scatter colored by metro status
    6. income_vs_food_access.png   - scatter colored by metro status

All trend lines are ordinary least squares fits made by plotly's
trendline='ols' option, which uses statsmodels.

Run clean_data.py and join_data.py first.
"""
import json
import os
import urllib.request
import warnings

import kaleido
import numpy as np
import pandas as pd
import plotly.express as px

FIGURES = 'figures/'
CENSUS_PLACES = 'data/joined/census_places.csv'
CENSUS_PLACES_FOOD = 'data/joined/census_places_food.csv'
COUNTY_SHAPES = 'data/counties.geojson'
COUNTY_SHAPES_URL = ('https://raw.githubusercontent.com/plotly/datasets/'
                     'master/geojson-counties-fips.json')

INCOME = 'MEDIAN_HH_INCOME_2023'
REGION_ORDER = ['Northeast', 'Midwest', 'South', 'West']
METRO_LABELS = {1: 'Metro', 0: 'Nonmetro'}
METRO_COLORS = {'Metro': '#1f4e9c', 'Nonmetro': '#e07b00'}
LABELS = {
    INCOME: 'Median household income ($)',
    'DIABETES': 'Diagnosed diabetes (% of adults)',
    'OBESITY': 'Obesity (% of adults)',
    'PCT_LACCESS_POP19': 'Population with low access to a store (%)',
    'region': 'Census region',
    'METRO23': 'County type',
}
WIDTH = 900
HEIGHT = 550


def load_joined(path):
    """
    Reads a joined dataset for plotting.

    Parameters:
        path (str): path to a joined CSV file.

    Returns:
        DataFrame: the file's contents with FIPS read as a string, rows
        missing income or diabetes dropped (no plot can use them), and,
        if present, METRO23 relabeled from 1/0 to 'Metro'/'Nonmetro'.
    """
    df = pd.read_csv(path, dtype={'FIPS': str})
    df = df.dropna(subset=[INCOME, 'DIABETES'])
    if 'METRO23' in df.columns:
        df['METRO23'] = df['METRO23'].map(METRO_LABELS)
    return df


def load_county_shapes():
    """
    Loads U.S. county boundaries for maps, downloading the file to
    data/counties.geojson the first time.

    Parameters:
        None.

    Returns:
        dict: the county boundaries as GeoJSON, with each county's
        5-digit FIPS code as its id.
    """
    if not os.path.exists(COUNTY_SHAPES):
        urllib.request.urlretrieve(COUNTY_SHAPES_URL, COUNTY_SHAPES)
    with open(COUNTY_SHAPES, encoding='utf-8') as f:
        return json.load(f)


def save(fig, name, height=HEIGHT):
    """
    Saves a plotly figure as a PNG in the figures folder. kaleido's
    headless browser occasionally fails to start a render, so a failed
    save is retried up to two more times.

    Parameters:
        fig (plotly Figure): the figure to save.
        name (str): file name, such as 'diabetes_map.png'.
        height (int): image height in pixels before 2x scaling; the
            width is always WIDTH.

    Returns:
        None.

    Raises:
        Exception: whatever error kaleido raised, if all three attempts
            fail.
    """
    for attempt in range(3):
        try:
            with warnings.catch_warnings():
                # plotly warns that export options go unused when a
                # shared kaleido server is running; this is harmless.
                warnings.simplefilter('ignore', UserWarning)
                fig.write_image(FIGURES + name, width=WIDTH,
                                height=height, scale=2)
            print('Saved', FIGURES + name)
            return
        except Exception:
            if attempt == 2:
                raise


def ols_fits(fig):
    """
    Gets the statsmodels results behind the trend lines of a plotly
    express figure made with trendline='ols'.

    Parameters:
        fig (plotly Figure): a figure made by px.scatter with
            trendline='ols'.

    Returns:
        list: one statsmodels OLS results object per trend line (one per
        color group, or a single one if the figure has no color groups).
    """
    return list(px.get_trendline_results(fig)['px_fit_results'])


def fit_line(fit):
    """
    Extracts the line and correlation from a one-predictor OLS fit.

    Parameters:
        fit (statsmodels OLS results): a fit of y on one x variable plus
            an intercept, such as an element of ols_fits(fig).

    Returns:
        tuple: (intercept, slope, r), where r is the Pearson correlation,
        computed as the square root of the fit's R² with the sign of the
        slope.
    """
    intercept, slope = fit.params
    return intercept, slope, np.sign(slope) * np.sqrt(fit.rsquared)


def style_trendlines(fig, width=3):
    """
    Thickens a plotly express figure's OLS trend lines and shows them in
    the legend. Modifies fig in place.

    Parameters:
        fig (plotly Figure): a figure made by px.scatter with
            trendline='ols'.
        width (int): trend line width in pixels.

    Returns:
        None. Each line is named '<group> trend (OLS)' after its color
        group, or 'Linear trend (OLS)' if there are no groups.
    """
    for trace in fig.data:
        if trace.mode == 'lines':
            group = trace.legendgroup
            trace.update(line_width=width, showlegend=True,
                         name=f'{group} trend (OLS)' if group
                         else 'Linear trend (OLS)')


def trendline_label(slope, intercept, r):
    """
    Formats a trend line's equation and fit statistics as text for a
    figure annotation.

    Parameters:
        slope (float): slope per dollar of income.
        intercept (float): intercept of the line.
        r (float): Pearson correlation coefficient.

    Returns:
        str: two lines separated by '<br>': the equation with the slope
        given per $10,000 of income (so it is readable), and r and R².
    """
    slope_10k = slope * 10000
    sign = '−' if slope_10k < 0 else '+'
    return (f'y = {intercept:.2f} {sign} {abs(slope_10k):.3f} × '
            f'(income / $10,000)<br>r = {r:.3f},  R² = {r * r:.3f}')


def plot_health_vs_income(df, measure, name):
    """
    Saves a scatter plot of a health measure against median household
    income, with an OLS trend line and a box showing its equation, r,
    and R².

    Parameters:
        df (DataFrame): joined data with income and the measure, and no
            missing values in either.
        measure (str): health column to plot, such as 'DIABETES'.
        name (str): output file name.

    Returns:
        None.
    """
    fig = px.scatter(df, x=INCOME, y=measure, opacity=0.35,
                     render_mode='svg', labels=LABELS, trendline='ols',
                     trendline_color_override='red',
                     title=f'{LABELS[measure]} vs. median household '
                           'income by county')
    fig.data[0].update(name='County', showlegend=True)
    style_trendlines(fig)
    intercept, slope, r = fit_line(ols_fits(fig)[0])
    fig.add_annotation(text=trendline_label(slope, intercept, r),
                       xref='paper', yref='paper', x=0.98, y=0.98,
                       xanchor='right', yanchor='top', showarrow=False,
                       align='left', font={'size': 14},
                       bgcolor='white', bordercolor='red', borderwidth=1,
                       borderpad=6)
    save(fig, name)


def plot_diabetes_by_region(df):
    """
    Saves a box plot of county diabetes prevalence for each Census
    region, with each region's number of counties in its label, as
    diabetes_by_region.png.

    Parameters:
        df (DataFrame): joined data with 'region' and 'DIABETES' columns.

    Returns:
        None.
    """
    counts = df['region'].value_counts()
    names = {region: f'{region} (n = {counts[region]})'
             for region in REGION_ORDER}
    df = df.assign(region=df['region'].map(names))
    fig = px.box(df, x='region', y='DIABETES', color='region',
                 category_orders={'region': list(names.values())},
                 labels=LABELS,
                 title='Diagnosed diabetes prevalence by Census region')
    save(fig, 'diabetes_by_region.png')


def plot_diabetes_map(df, counties):
    """
    Saves a county map colored by diagnosed diabetes prevalence as
    diabetes_map.png. Counties without data are gray.

    Parameters:
        df (DataFrame): joined data with 'FIPS' and 'DIABETES' columns.
        counties (dict): county boundaries from load_county_shapes.

    Returns:
        None.
    """
    fig = px.choropleth(df, geojson=counties, locations='FIPS',
                        color='DIABETES', scope='usa',
                        color_continuous_scale='Reds', labels=LABELS,
                        title='Diagnosed diabetes prevalence by county '
                              '(gray = no data)')
    fig.update_traces(marker_line_width=0)
    fig.update_geos(bgcolor='white', landcolor='lightgray',
                    showland=True)
    save(fig, 'diabetes_map.png')


def plot_food_access_vs_diabetes(df):
    """
    Saves a scatter plot of diabetes against the percent of people with
    low access to a store, colored by metro status, with a separate OLS
    trend line for metro and nonmetro counties, as
    food_access_vs_diabetes.png.

    Parameters:
        df (DataFrame): Census + PLACES + Food Atlas data. Rows missing
            food access or metro status are left out.

    Returns:
        None.
    """
    df = df.dropna(subset=['PCT_LACCESS_POP19', 'METRO23'])
    fig = px.scatter(df, x='PCT_LACCESS_POP19', y='DIABETES',
                     color='METRO23', color_discrete_map=METRO_COLORS,
                     opacity=0.35, render_mode='svg', labels=LABELS,
                     trendline='ols',
                     title='Diagnosed diabetes vs. low food access, '
                           'metro and nonmetro counties')
    style_trendlines(fig)
    save(fig, 'food_access_vs_diabetes.png')


def plot_income_vs_food_access(df):
    """
    Saves a scatter plot of low food access against median household
    income, colored by metro status, as income_vs_food_access.png.

    Parameters:
        df (DataFrame): Census + PLACES + Food Atlas data. Rows missing
            food access or metro status are left out.

    Returns:
        None.
    """
    df = df.dropna(subset=['PCT_LACCESS_POP19', 'METRO23'])
    fig = px.scatter(df, x=INCOME, y='PCT_LACCESS_POP19', color='METRO23',
                     color_discrete_map=METRO_COLORS, opacity=0.35,
                     render_mode='svg', labels=LABELS,
                     title='Low food access vs. median household income, '
                           'metro and nonmetro counties')
    save(fig, 'income_vs_food_access.png')


def main():
    """
    Creates and saves all six EDA figures.

    Parameters:
        None.

    Returns:
        None.
    """
    os.makedirs(FIGURES, exist_ok=True)
    # One shared headless browser for all PNG exports; starting a new
    # one for every figure fails intermittently on Windows.
    kaleido.start_sync_server(silence_warnings=True)

    census_places = load_joined(CENSUS_PLACES)
    plot_health_vs_income(census_places, 'DIABETES',
                          'diabetes_vs_income.png')
    plot_health_vs_income(census_places.dropna(subset=['OBESITY']),
                          'OBESITY', 'obesity_vs_income.png')
    plot_diabetes_by_region(census_places)
    plot_diabetes_map(census_places, load_county_shapes())

    census_places_food = load_joined(CENSUS_PLACES_FOOD)
    plot_food_access_vs_diabetes(census_places_food)
    plot_income_vs_food_access(census_places_food)
    kaleido.stop_sync_server(silence_warnings=True)


if __name__ == '__main__':
    main()
