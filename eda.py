"""
Exploratory data analysis for the three cleaned datasets and the two
joined datasets. For each dataset, prints and saves to results/:
    - its size (rows x columns)
    - missing values per column (count and percent)
    - a seven-number summary of each quantitative variable of interest
    - value counts for each categorical variable of interest

Run clean_data.py and join_data.py first.
"""
import os

import pandas as pd

RESULTS = 'results/'

INCOME = 'MEDIAN_HH_INCOME_2023'
HEALTH = ['DIABETES', 'OBESITY']
FOOD = ['PCT_LACCESS_POP19', 'GROCPTH20', 'FFRPTH20']

# name: (path, quantitative variables, categorical variables)
DATASETS = {
    'census_income': ('data/core/census_income.csv', [INCOME], []),
    'places_health': ('data/core/places_health.csv', HEALTH, []),
    'food_atlas': ('data/core/food_atlas.csv', FOOD, ['METRO23']),
    'census_places': ('data/joined/census_places.csv',
                      [INCOME] + HEALTH, ['region']),
    'census_places_food': ('data/joined/census_places_food.csv',
                           [INCOME] + HEALTH + FOOD,
                           ['region', 'METRO23']),
}

# Food Atlas codes METRO23 as 1 for metro counties and 0 otherwise.
METRO_LABELS = {1: 'Metro', 0: 'Nonmetro'}


def load_dataset(path):
    """
    Reads a cleaned or joined CSV file.

    Parameters:
        path (str): path to a CSV file with a 'FIPS' column.

    Returns:
        DataFrame: the file's contents, with FIPS read as a string and,
        if present, METRO23 relabeled from 1/0 to 'Metro'/'Nonmetro'.
    """
    df = pd.read_csv(path, dtype={'FIPS': str})
    if 'METRO23' in df.columns:
        df['METRO23'] = df['METRO23'].map(METRO_LABELS)
    return df


def missing_summary(df):
    """
    Counts the missing values in each column.

    Parameters:
        df (DataFrame): any dataset.

    Returns:
        DataFrame: indexed by column name, with 'missing' (number of
        missing values) and 'percent_missing' (rounded to 2 decimals)
        columns, sorted from most to least missing.
    """
    counts = df.isna().sum()
    summary = pd.DataFrame({
        'missing': counts,
        'percent_missing': (counts / len(df) * 100).round(2),
    })
    return summary.sort_values('missing', ascending=False)


def seven_number_summary(df, columns):
    """
    Computes the seven-number summary of quantitative columns, ignoring
    missing values.

    Parameters:
        df (DataFrame): dataset containing the columns.
        columns (list of str): names of quantitative columns.

    Returns:
        DataFrame: one row per column with mean, std_dev, min, Q1,
        median, Q3, and max, rounded to 2 decimals.
    """
    summary = df[columns].describe().drop('count').T
    summary = summary.rename(columns={'std': 'std_dev', '25%': 'Q1',
                                      '50%': 'median', '75%': 'Q3'})
    return summary.round(2)


def category_counts(df, column):
    """
    Counts how often each value of a categorical column appears.

    Parameters:
        df (DataFrame): dataset containing the column.
        column (str): name of a categorical column.

    Returns:
        DataFrame: one row per unique value (missing values counted as
        their own category), with columns column and 'count', sorted
        from most to least common.
    """
    counts = df[column].value_counts(dropna=False)
    return counts.rename_axis(column).reset_index(name='count')


def describe_dataset(name, df, quantitative, categorical):
    """
    Prints the EDA tables for one dataset (size, missing values,
    seven-number summary, category counts) and saves them as CSV files
    in results/, named after the dataset.

    Parameters:
        name (str): dataset name, used in printed headings and file
            names.
        df (DataFrame): the dataset.
        quantitative (list of str): quantitative variables to summarize.
        categorical (list of str): categorical variables to count.

    Returns:
        None.
    """
    print(f'\n===== {name} =====')
    print(f'Size: {df.shape[0]} rows x {df.shape[1]} columns')

    missing = missing_summary(df)
    rows_missing = df.isna().any(axis=1).sum()
    print(f'Rows with any missing value: {rows_missing} '
          f'({rows_missing / len(df) * 100:.2f}%)')
    print('Columns with missing values:')
    print(missing[missing['missing'] > 0].to_string())
    missing.to_csv(f'{RESULTS}{name}_missing.csv')

    summary = seven_number_summary(df, quantitative)
    print('Seven-number summary:')
    print(summary.to_string())
    summary.to_csv(f'{RESULTS}{name}_summary.csv')

    for column in categorical:
        counts = category_counts(df, column)
        print(f'Counts of {column}:')
        print(counts.to_string(index=False))
        counts.to_csv(f'{RESULTS}{name}_counts_{column}.csv', index=False)


def main():
    """
    Runs the EDA for every dataset in DATASETS.

    Parameters:
        None.

    Returns:
        None.
    """
    os.makedirs(RESULTS, exist_ok=True)
    for name, (path, quantitative, categorical) in DATASETS.items():
        df = load_dataset(path)
        describe_dataset(name, df, quantitative, categorical)


if __name__ == '__main__':
    main()
