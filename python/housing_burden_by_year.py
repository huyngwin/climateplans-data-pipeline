#!/usr/bin/env python3
"""
Generate housing_burden_renter and owner_housing_burden data for years 2015-2023
for use in livability_index_precalculated (Climate Equity Over Time chart).

Sources: Census ACS 5-Year B25070 (renter) and B25091 (owner).

Usage:
  1. With existing combined CSV from census_query get_data():
     python housing_burden_by_year.py --input 2009_2023_ACS5_scp_housing_burden.csv
  2. Fetch from Census API (requires CENSUS_API_KEY env):
     python housing_burden_by_year.py --years 2015 2023
  3. Output CSVs for manual Supabase upload:
     python housing_burden_by_year.py --input combined.csv --output-dir ./output
"""
import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# Census B25070 (renter): 001E=total, 007E=30-34.9%, 008E=35-39.9%, 009E=40-49.9%, 010E=50%+
# "35.0 percent or more" = 008 + 009 + 010
RENTER_35PLUS_COLS = ['B25070_008E', 'B25070_009E', 'B25070_010E']
RENTER_TOTAL_COL = 'B25070_001E'

# Census B25091 (owner): 001E=total, with mortgage 008-011, without 019-022
# "35.0 percent or more" = 009+010+011 (with) + 020+021+022 (without)
OWNER_35PLUS_COLS = ['B25091_009E', 'B25091_010E', 'B25091_011E', 'B25091_020E', 'B25091_021E', 'B25091_022E']
OWNER_TOTAL_COL = 'B25091_001E'

REQUIRED_RENTER_COLS = [RENTER_TOTAL_COL] + RENTER_35PLUS_COLS
REQUIRED_OWNER_COLS = [OWNER_TOTAL_COL] + OWNER_35PLUS_COLS


def _clean_location_name(df):
    """Standardize location names to match Supabase population table."""
    df = df.copy()
    if 'location_name' not in df.columns:
        return df
    df['location_name'] = df['location_name'].astype(str).str.strip()
    df['location_name'] = df['location_name'].str.replace(' city, California$', '', regex=True)
    df['location_name'] = df['location_name'].str.replace(' County, California$', ' County', regex=True)
    df['location_name'] = df['location_name'].str.replace(', CA', '', regex=True)
    df['location_name'] = df['location_name'].str.replace('El Paso de Robles (Paso Robles)', 'Paso Robles')
    df['location_name'] = df['location_name'].str.replace('San Buenaventura (Ventura)', 'Ventura')
    df['location_name'] = df['location_name'].str.replace('Angels(?! Camp)', 'Angels Camp', regex=True)
    return df


def build_housing_burden_renter(df: pd.DataFrame) -> pd.DataFrame:
    """Build housing_burden_renter rows from Census B25070 data."""
    for c in REQUIRED_RENTER_COLS:
        if c not in df.columns:
            raise ValueError(f"Missing column {c}. Need Census B25070 variables.")
    df = df.copy()
    df[RENTER_35PLUS_COLS] = df[RENTER_35PLUS_COLS].fillna(0).astype(float)
    df[RENTER_TOTAL_COL] = df[RENTER_TOTAL_COL].fillna(0).astype(float)

    # Rows for "All" and "35.0 percent or more"
    rows = []
    for _, r in df.iterrows():
        geofips = r.get('geofips')
        if pd.isna(geofips):
            continue
        geoid = int(float(geofips)) if geofips else None
        year = int(r['year']) if 'year' in r else None
        loc = r.get('location_name', '')
        geo_type = r.get('geography_type', 'place')
        total = float(r[RENTER_TOTAL_COL]) or 0
        count_35plus = sum(float(r[c]) or 0 for c in RENTER_35PLUS_COLS)
        rows.append({
            'geoid': geoid,
            'location_name': loc,
            'geography_type': geo_type,
            'year': year,
            'housing_burden': 'All',
            'count': int(round(total)),
            'percentile': None
        })
        rows.append({
            'geoid': geoid,
            'location_name': loc,
            'geography_type': geo_type,
            'year': year,
            'housing_burden': '35.0 percent or more',
            'count': int(round(count_35plus)),
            'percentile': None
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # Compute percentile within (geography_type, year) for "35.0 percent or more"
    mask_35 = out['housing_burden'] == '35.0 percent or more'
    sub = out[mask_35].copy()
    sub['percentile'] = sub.groupby(['geography_type', 'year'])['count'].rank(pct=True) * 100
    out.loc[mask_35, 'percentile'] = sub['percentile'].values
    out.loc[out['geography_type'] == 'state', 'percentile'] = np.nan
    return out[['geoid', 'location_name', 'geography_type', 'year', 'housing_burden', 'count', 'percentile']]


def build_owner_housing_burden(df: pd.DataFrame) -> pd.DataFrame:
    """Build owner_housing_burden rows from Census B25091 data."""
    for c in REQUIRED_OWNER_COLS:
        if c not in df.columns:
            raise ValueError(f"Missing column {c}. Need Census B25091 variables.")
    df = df.copy()
    df[OWNER_35PLUS_COLS] = df[OWNER_35PLUS_COLS].fillna(0).astype(float)
    df[OWNER_TOTAL_COL] = df[OWNER_TOTAL_COL].fillna(0).astype(float)

    rows = []
    for _, r in df.iterrows():
        geofips = r.get('geofips')
        if pd.isna(geofips):
            continue
        geofips_int = int(float(geofips))
        year = int(r['year']) if 'year' in r else None
        loc = r.get('location_name', '')
        geo_type = r.get('geography_type', 'place')
        total = float(r[OWNER_TOTAL_COL]) or 0
        count_35plus = sum(float(r[c]) or 0 for c in OWNER_35PLUS_COLS)
        percent = (100 * count_35plus / total) if total > 0 else 0
        rows.append({
            'geofips': geofips_int,
            'location_name': loc,
            'geography_type': geo_type,
            'year': year,
            'owner_housing_burden_level': 'All',
            'mortgage_status': 'All',
            'percent': round(percent, 2),
            'percentile': None
        })
        rows.append({
            'geofips': geofips_int,
            'location_name': loc,
            'geography_type': geo_type,
            'year': year,
            'owner_housing_burden_level': '35.0 percent or more',
            'mortgage_status': 'All',
            'percent': round(percent, 2),
            'percentile': None
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    mask_35 = out['owner_housing_burden_level'] == '35.0 percent or more'
    sub = out[mask_35].copy()
    sub['percentile'] = sub.groupby(['geography_type', 'year'])['percent'].rank(pct=True) * 100
    out.loc[mask_35, 'percentile'] = sub['percentile'].values
    out.loc[out['geography_type'] == 'state', 'percentile'] = np.nan
    return out[['geofips', 'location_name', 'geography_type', 'year', 'owner_housing_burden_level', 'mortgage_status', 'percent', 'percentile']]


def fetch_census_housing_burden(start_year: int, end_year: int, api_key: str) -> pd.DataFrame:
    """Fetch B25070 and B25091 from Census API for place and county, California."""
    import requests
    var_str = ','.join(['NAME'] + REQUIRED_RENTER_COLS + REQUIRED_OWNER_COLS)
    all_data = []
    for year in range(start_year, end_year + 1):
        for level in ['place', 'county']:
            params = {
                'get': var_str,
                'for': f'{level}:*',
                'in': 'state:06',
            }
            if api_key:
                params['key'] = api_key
            url = f'https://api.census.gov/data/{year}/acs/acs5'
            resp = requests.get(url, params=params, timeout=60)
            if resp.status_code != 200:
                print(f"Warning: Census API {year} {level} returned {resp.status_code}")
                continue
            data = resp.json()
            df = pd.DataFrame(data[1:], columns=data[0])
            df['year'] = year
            df['geography_type'] = level
            if level == 'place':
                df['geofips'] = df['state'] + df['place']
            else:
                df['geofips'] = df['state'] + df['county']
            df = df.rename(columns={'NAME': 'location_name'})
            all_data.append(df)
    if not all_data:
        return pd.DataFrame()
    combined = pd.concat(all_data, ignore_index=True)
    combined = _clean_location_name(combined)
    for c in REQUIRED_RENTER_COLS + REQUIRED_OWNER_COLS:
        if c in combined.columns:
            combined[c] = pd.to_numeric(combined[c], errors='coerce')
    return combined


def main():
    parser = argparse.ArgumentParser(description='Build housing_burden_renter and owner_housing_burden for 2015-2023')
    parser.add_argument('--input', '-i', help='Path to combined ACS5 housing burden CSV (from census_query get_data)')
    parser.add_argument('--years', nargs=2, type=int, default=[2015, 2023],
                        metavar=('START', 'END'), help='Year range when fetching from Census API')
    parser.add_argument('--output-dir', '-o', default='.',
                        help='Directory for output CSVs')
    parser.add_argument('--census-key', default=os.environ.get('CENSUS_API_KEY'),
                        help='Census API key (or set CENSUS_API_KEY)')
    args = parser.parse_args()

    if args.input:
        path = Path(args.input)
        if not path.exists():
            print(f"Error: Input file not found: {path}")
            sys.exit(1)
        df = pd.read_csv(path, dtype=str)
        df = _clean_location_name(df)
        if 'year' in df.columns:
            df['year'] = pd.to_numeric(df['year'], errors='coerce')
        else:
            print("Error: Input CSV must have 'year' column")
            sys.exit(1)
        # Filter to 2015-2023 for livability
        df = df[(df['year'] >= 2015) & (df['year'] <= 2023)]
        for c in REQUIRED_RENTER_COLS + REQUIRED_OWNER_COLS:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
    else:
        api_key = args.census_key or ''
        df = fetch_census_housing_burden(args.years[0], args.years[1], api_key)
        if df.empty:
            print("Error: No data fetched from Census API")
            sys.exit(1)

    if df.empty:
        print("Error: No rows in data after filtering")
        sys.exit(1)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    renter = build_housing_burden_renter(df)
    owner = build_owner_housing_burden(df)

    renter_path = out_dir / 'housing_burden_renter.csv'
    owner_path = out_dir / 'owner_housing_burden.csv'
    renter.to_csv(renter_path, index=False)
    owner.to_csv(owner_path, index=False)

    years_renter = renter['year'].nunique() if not renter.empty else 0
    years_owner = owner['year'].nunique() if not owner.empty else 0
    print(f"✅ Wrote {renter_path} ({len(renter)} rows, {years_renter} years)")
    print(f"✅ Wrote {owner_path} ({len(owner)} rows, {years_owner} years)")
    print("\nNext: Upload to Supabase housing_burden_renter and owner_housing_burden, then run:")
    print("  psql $POSTGRES_URL -f sql/populate_livability_index_precalculated_stepwise.sql")


if __name__ == '__main__':
    main()
