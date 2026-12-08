# Does Income Shape Health? County-Level Income, Obesity, and Diabetes in the U.S.

**Authors:** Alex Wang, Ryan Zhao (CSE 163)

This project measures how county median household income relates to adult diabetes and obesity prevalence across U.S. counties. It finds counties that are much healthier or less healthy than their income predicts, and compares the relationship across the four Census regions. It joins three public datasets on the 5-digit county FIPS code:

Datasets:

1) Census ACS 2019–2023 5-year estimates (table S1901) from U.S. Census Bureau API (Median household income per county)
2) CDC PLACES: Local Data for Better Health, County Data, 2025 release (Age-adjusted diabetes, obesity, and 9 other health measures)
3) USDA Food Environment Atlas, 2025 from USDA Economic Research Service (Food access, store density, and metro/nonmetro status)


## Installation

Install the libraries from the project folder:

```
python -m pip install -r requirements.txt
```

Libraries

1) `pandas` --- Loading, cleaning, reshaping, and joining the data; summary statistics
2) `numpy` --- Missing values, logarithms, and contrast vectors
3) `plotly` --- All figures, including the county maps
4) `kaleido` --- Lets plotly save figures as PNG files
5) `statsmodels` --- All statistical analysis: every regression and trend line (plotly's `trendline='ols'` uses statsmodels), residuals, correlations, F-tests, robust t-tests, the chi-square test, and the Bonferroni adjustment

> **Windows note:** if `import statsmodels` fails with "An Application Control policy has blocked this file," Windows Smart App Control is blocking scipy, which statsmodels depends on. `visualize.py`, `analysis.py`, and the tests need statsmodels, so turn off Smart App Control in Windows Security → App & browser control, or run them on another computer.


## How to run the project

Run every command from the project folder (the folder containing this README). Each script uses the main method pattern and prints a short summary of what it did.

The cleaned data is already included in `data/core/` and `data/joined/`, so **you can start at step 3.** Steps 1 and 2 are only needed to rebuild the data from the raw downloads.

**1. (Optional) Download the raw data** into the `data/` folder. These files are too large, so they are not in the repository:
- `data/StateAndCountyData.csv`: from the Food Environment Atlas (https://www.ers.usda.gov/data-products/food-environment-atlas/data-access-and-documentation-downloads) (in the CSV zip file).
- `data/PLACES__Local_Data_for_Better_Health,_County_Data,_2025_release_<date>.csv`: from (https://catalog.data.gov/dataset/places-local-data-for-better-health-county-data-2025-release-e4b8f) (export as CSV). The script finds any file whose name starts with `PLACES__`.
- The Census data does not need a manual download. Its raw API response is already saved at `data/census_median/census_median_income_2023_raw.json`, and `clean_data.py` downloads it again if that file is missing.

**2. (Optional) Clean and join the data:**
```
python clean_data.py
python join_data.py
```

**3. Compute the EDA statistics** (sizes, missing values, seven-number summaries, category counts). Results are printed and saved to `results/`:
```
python eda.py
```

**4. Create the figures.** Six PNG files are saved to `figures/`:
```
python visualize.py
```

**5. Run the statistical analysis** (outlier counties, regional regressions, and significance tests). Tables are saved to `results/` and seven PNG figures to `figures/`:
```
python analysis.py
```

**6. Run the tests:**
```
python test_eda.py
```
or `python -m pytest test_eda.py`. All 19 tests should pass.


## Python files

Included Files and their Functions

1) `clean_data.py` --- Turns the three raw datasets into small, clean tables with one row per county. Parses the Census API response, reads the large PLACES and Food Atlas files in chunks, keeps only the variables we use, replaces missing-value codes (`-666666666`, `-9999`, `-8888`) with `NA`, reshapes long data to wide, and keeps FIPS codes as 5-digit strings.
    Inputs: Raw files in `data/` folder
    Outputs: Cleaned data files in `data/core/*.csv`
2) `join_data.py` --- Joins the cleaned datasets on FIPS, adds a Census `region` column (Northeast, Midwest, South, West), and prints the counties that fail to match in each join.
    Inputs: Cleaned data files in `data/core/*.csv`
    Outputs: Joined data in `data/joined/` folder
3) `eda.py` --- For each dataset and each joined table, reports the number of rows and columns, missing values per column, a seven-number summary of the variables of interest, and value counts for the categorical variables. 
    Inputs: Cleaned and joined data from `data/core/*.csv`, `data/joined/*.csv`
    Ouptuts: Terminal printed output and `results/*.csv`
4) `visualize.py` --- Creates six plotly figures: diabetes and obesity vs. income (with trend lines), diabetes by region (box plot), a county map of diabetes, and two food-access scatter plots. Downloads the county boundary file the first time it runs, if it is missing.
    Inputs: Joined data from and geographical county data in `data/joined/*.csv`, `data/counties.geojson` 
    Outputs: Figures saved in `figures/*.png`
5) `analysis.py` --- Answers RQ2 and RQ3. Outliers: fits each health measure on log(income), flags counties more than 1.5 standard deviations of the residuals from the fitted curve, tests whether outliers are spread evenly across regions (chi-square), and maps them. Regions: fits a separate regression on income for each region, tests whether the regional lines and slopes differ (F-tests on an `income × region` interaction model, plus a robust HC3 version), compares every pair of regions on slope and correlation (robust t-tests, Bonferroni-adjusted), and reports the strongest and weakest correlation. All statistics use statsmodels and all figures use plotly.
    Inputs: Joined data and county boundaries in `data/joined/census_places.csv`, `data/counties.geojson`
    Outputs: Terminal printed output, `results/outliers_*.csv`, `results/region_*.csv`, and 7 figures in `figures/`
6) `test_eda.py` --- Tests the functions above with `assert` statements: 16 tests on small hand-made inputs with hand-computed answers, and 3 sanity checks on the real cleaned data (5-digit unique FIPS codes, values in valid ranges, expected counties dropped by the joins). 
    Inputs: Functions from the other files, `data/core/`, `data/joined/` 
    Outputs: Pass/fail terminal output



## Other files and folders

1) `requirements.txt`: list of libraries
2) `data/VariableList_cleaned.csv`: The 26 Food Atlas variables sorted
3) `data/census_median/census_median_income_2023_raw.json`: Raw Census API data
4) `data/core/census_income.csv`: Cleaned median household income per county (3,222 rows)
5) `data/core/places_health.csv`: Cleaned PLACES health measures per county (2,957 rows)
6) `data/core/food_atlas.csv`: Cleaned Food Atlas variables per county (3,156 rows)
7) `data/joined/census_places.csv`: Income + health, used for all three research questions (2,957 rows)
8) `data/joined/census_places_food.csv`: Income + health + food environment (2,957 rows)
9) `data/counties.geojson`: U.S. county boundaries for the map
10) `results/`: EDA tables created by `eda.py` (missing values, summaries, counts) and analysis tables created by `analysis.py` (outlier county lists, outlier shares by region, regional regressions, pairwise region tests, F-tests)
11) `figures/`: PNG figures, six created by `visualize.py` and seven by `analysis.py` (outlier maps and scatter plots, regional scatter grids, regional correlations)

---

## Notes on the data

- **Missing values** are written as `NA` in every cleaned file. pandas reads them back as missing automatically.
- **Kentucky and Pennsylvania** are not in the 2025 PLACES release for diabetes and obesity, because neither state collected enough 2023 survey data. **Puerto Rico** is not covered by PLACES. These areas drop out of the joined tables.
- **Census API key:** the script works without one. To use a key, set the `CENSUS_API_KEY` environment variable instead of putting the key in the code.
