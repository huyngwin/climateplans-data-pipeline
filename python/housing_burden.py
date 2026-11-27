# Auto-generated from Jupyter notebook
#
# For Climate Equity Over Time (2015-2023): Housing burden needs multi-year data in
# housing_burden_renter and owner_housing_burden. Use housing_burden_by_year.py
# to generate those from Census B25070/B25091 or from combined ACS5 CSV.

# %%
import pandas as pd
import numpy as np

# %%
# Read in data
data = pd.read_csv('/content/drive/Shareddrives/climateplans/raw_data/people/housing_burden/housing_all_geo.csv')

# Restructure dataframe
data = data[data.columns.drop(list(data.filter(regex='Unnamed')))]
data = data.melt(id_vars=['GEOID', 'location_name', 'geography_type', 'year'], value_vars=[col for col in data.columns if col!='Geography'],
                         var_name='income_metric', value_name='value')

# Extract income groups & burden percentages
data[['income_group', 'burden_percent']] = data['income_metric'].str.extract(r'^(.*?[09e]+)([L2345N]{1}.*)*$')
data = data.drop(columns={'income_metric'})
data = data.rename(columns={'value':'count'})

# %%
# Functions for cleaning & standardizing columns
# Clean variable names & location_name
column_name_map = {'GEOID':'geofips', 'geoid':'geofips', 'GeoID':'geofips', 'places_fips':'geofips', 'county_fips':'geofips', 'geo_id':'geofips',
                   'location':'location_name', 'name':'location_name', 'Geographic Area Name': 'location_name', 'geo_name':'location_name',
                   'geographic area name': 'location_name', 'place_name':'location_name', 'county_name':'location_name',
                   'geo_level':'geography_type', 'geography':'geography_type', 'Geography Type':'geography_type',
                   'geography_level':'geography_type', 'level': 'geography_type', 'period':'year'}

def rename_columns(df):
  # Renames columns as per naming guidelines
  renamed_cols = {col: column_name_map.get(col.lower(), col) for col in df.columns}
  df = df.rename(columns=renamed_cols)
  df.columns = df.columns.str.lower() # Convert all columns to lowercase
  df.columns = df.columns.str.replace(' ', '_') # Replace all spaces with _

  # Standardize location_name if needed
  df['location_name'] = df['location_name'].str.replace(' city, California$', '', regex=True)
  df['location_name'] = df['location_name'].str.replace(' County, California$', ' County', regex=True)
  df['location_name'] = df['location_name'].str.replace(' CDP, California$', '', regex=True)
  df['location_name'] = df['location_name'].str.replace(' town, California$', '', regex=True)
  df['location_name'] = df['location_name'].str.replace(', CA', '', regex=True)
  df['location_name'] = df['location_name'].str.replace(' city', '', regex=True)
  df['location_name'] = df['location_name'].str.replace(' County', '', regex=True)
  df['location_name'] = df['location_name'].str.replace(' CDP', '', regex=True)
  df['location_name'] = df['location_name'].str.replace(' town', '', regex=True)
  df['location_name'] = df['location_name'].str.replace(' california', '', regex=True)
  df['location_name'] = df['location_name'].str.replace(r'\s+(CDP)\s+\([^)]+\)*$', '', regex=True)

  # Fixing the 3 different location names
  df['location_name'] = df['location_name'].str.replace('El Paso de Robles (Paso Robles)', 'Paso Robles')
  df['location_name'] = df['location_name'].str.replace('Angels', 'Angels Camp')
  df['location_name'] = df['location_name'].str.replace('San Buenaventura (Ventura)', 'Ventura')

  df['location_name'] = df['location_name'].str.strip()
  df['location_name'] = df['location_name'].str.replace('california', 'California')
  return df

from types import NoneType
# Add county and state columns
city_county = pd.read_csv('/content/drive/MyDrive/equity/data/FA24/city_to_county.csv') # Reading in mapping data

def add_county_state(df):
  # Adds county and state columns
  df = df.merge(city_county, left_on='location_name', right_on='Name', how='outer')
  df['county'] = None

  df.loc[df['geography_type']=='state', 'county'] = None
  df.loc[df['geography_type']=='county', 'county'] = df['location_name'] + ' County'
  df.loc[df['geography_type']=='place', 'county'] = df['County'] + ' County'
  df = df.drop(columns=['Type', 'Name', 'County'])
  df['state'] = 'California'

  df['location_name'] = df.apply(
    lambda row: row['location_name'] + ' County' if row['geography_type'] == 'county' else row['location_name'],
    axis=1)

  df = df.loc[(df['county'].notna()) | (df['geography_type'] == 'state') | (df['geography_type'] == 'zipcode')]
  return df

# Add percentile column
def add_percentile(df, var_name, group=[]):
  grouping = ['geography_type', 'year']
  if len(group) > 0:
    grouping = grouping + group
  df['percentile'] = df.groupby(grouping)[var_name].rank(pct=True)
  df.loc[df['geography_type'] == 'state', 'percentile'] = np.nan
  return df

def sort(df):
    beg_cols = ['geofips', 'location_name', 'county', 'state', 'geography_type', 'year']
    end_cols = ['percentile']

    # Ensure geofips is string for length checking
    df['geofips'] = df['geofips'].astype(str)

    # Create a column for custom geofips length, using 99 for NaNs
    df['geofips_len'] = df['geofips'].apply(lambda x: 99 if x.lower() == 'nan' else len(x))

    # Create a custom sort key for geography_type
    geo_type_order = {'state': 0, 'county': 1, 'place': 2}
    df['geo_sort'] = df['geography_type'].map(geo_type_order).fillna(99)

    # Clean year
    df = df[df['year'].notna()]
    try:
        df['year'] = df['year'].astype(int)
    except ValueError:
        pass

    # Sort based on geography type, geofips length, location name, year
    df = df.sort_values(['geo_sort', 'geofips_len', 'location_name', 'year'])

    # Convert geofips back to numeric, preserving NaNs
    df['geofips'] = pd.to_numeric(df['geofips'], errors='coerce').astype('Int64')

    # Drop helper columns
    df = df.drop(columns=['geofips_len', 'geo_sort'])

    # Reorder columns
    other = [col for col in df.columns if col not in beg_cols + end_cols]
    order = beg_cols + other + end_cols
    df = df[[col for col in order if col in df.columns]]  # In case of missing columns

    return df

# %%
data = rename_columns(data)
data = add_county_state(data)
data = add_percentile(data, 'count', ['income_group', 'burden_percent'])
data = data[['geofips', 'location_name', 'county', 'state', 'geography_type', 'year', 'income_group', 'burden_percent', 'count', 'percentile']]
data = sort(data)

data.to_csv('/content/drive/MyDrive/equity/data/FA24/bay area equity atlas indicators/housing burden/clean data/db.housing_burden.csv', index=False)
