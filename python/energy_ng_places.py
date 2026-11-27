#!/usr/bin/env python3
"""
Electricity and Natural Gas consumption in California Cities (2005–2024)
Natural Gas script translation from R to Python.

Original author (R): Kaihui Song (kaihuis@berkeley.edu)
Latest update (R): June 2025

This script focuses on *natural gas* (NG) consumption for California places and counties,
using utility-provided datasets (PG&E, SoCalGas, SDGE) plus supplemental modeled data (NREL),
then fills gaps with:
  1) Linear interpolation within each place's observed year span (requires >=2 observed points)
  2) Extrapolation using a mean ratio model (NG per population for Residential; NG per workers for Commercial)
Finally, it merges in CEC county totals for completeness and exports "final" tidy tables.

Notes vs R version:
- The Python version is designed to be *configuration-driven* and runnable end-to-end once
  the input file paths are set correctly.
- The transformation logic closely follows the R code, but the exact column naming in your
  input files must match. Where vendors change column headers, you may need to adjust mappings.

Dependencies:
  pip install pandas numpy openpyxl

Usage:
  python energy_ng_places.py --config config.json
or simply edit the PATHS section at the bottom and run:
  python energy_ng_places.py
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from upsert_energy_tables import canonical_geofips_series, upsert_dataframe_to_supabase

# Import Supabase client for employment and population data
try:
    from supabase_config import get_supabase_client
    SUPABASE_AVAILABLE = True
except ImportError:
    SUPABASE_AVAILABLE = False
    print("Warning: supabase_config not available, will use CSV fallback")


# -----------------------------
# Logging
# -----------------------------
def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )


# -----------------------------
# Helpers
# -----------------------------
def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    logging.info("Reading CSV: %s", path)
    return pd.read_csv(path, **kwargs)


def read_excel(path: Path, sheet_name=0, **kwargs) -> pd.DataFrame:
    logging.info("Reading Excel: %s (sheet=%s)", path, sheet_name)
    return pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl", **kwargs)


def title_case(s: pd.Series) -> pd.Series:
    # R's str_to_title approximation (handles NaN)
    return s.astype("string").str.title()


def pad_geofips(s: pd.Series, width: int = 7) -> pd.Series:
    return s.astype("string").str.zfill(width)


def linear_interpolate_group(
    df: pd.DataFrame,
    group_cols: list[str],
    year_col: str,
    value_col: str,
    min_points: int = 2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mimics the R logic:
      - For groups with >= min_points observed (non-NA) values: interpolate linearly across year range
        and flag filled values as 'estimated' (observed stay 'observed').
      - For groups with < min_points: keep as-is (no interpolation), but still return as 'singleyear' bucket.

    Returns:
      (interpolated_df, singleyear_df)
    """
    df = df.copy()
    df[year_col] = pd.to_numeric(df[year_col], errors="coerce").astype("Int64")

    # Ensure sorted
    df = df.sort_values(group_cols + [year_col])

    # Count observed per group
    obs_count = (
        df.groupby(group_cols, dropna=False)[value_col]
        .apply(lambda x: x.notna().sum())
        .rename("obs_n")
        .reset_index()
    )
    df = df.merge(obs_count, on=group_cols, how="left")

    # Interpolate where obs_n >= min_points
    mask_interp = df["obs_n"] >= min_points
    interp_df = df.loc[mask_interp].copy()
    single_df = df.loc[~mask_interp].copy()

    def _interp_one(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values(year_col).copy()
        orig_na = g[value_col].isna()
        g[value_col] = g[value_col].astype(float).interpolate(method="linear", limit_direction="both")
        g["measurement"] = np.where(orig_na, "estimated", g.get("measurement", "observed"))
        g["method_note"] = np.where(orig_na, "Interpolation", g.get("method_note", pd.NA))
        return g

    if not interp_df.empty:
        interp_df = interp_df.groupby(group_cols, dropna=False, group_keys=False).apply(_interp_one)

    # For single-year / low-observation groups: keep measurement as observed/estimated based on NA
    if not single_df.empty:
        single_df["measurement"] = np.where(single_df[value_col].isna(), "estimated", single_df.get("measurement", "observed"))

    # Cleanup helper
    interp_df = interp_df.drop(columns=["obs_n"], errors="ignore")
    single_df = single_df.drop(columns=["obs_n"], errors="ignore")
    return interp_df, single_df


def extrapolate_by_ratio(
    panel: pd.DataFrame,
    group_key: str,
    year_col: str,
    value_col: str,
    denom_col: str,
    measurement_col: str = "measurement",
) -> pd.DataFrame:
    """
    For each group (geofips):
      ratio = value / denom for observed years
      mean_ratio = mean(ratio) over available years
      fill missing value as denom * mean_ratio when denom exists

    Matches R:
      - measurement becomes 'estimated' when it was missing (and now filled)
      - method_note becomes 'extrapolation' for those filled values
    """
    df = panel.copy()
    df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df[denom_col] = pd.to_numeric(df[denom_col], errors="coerce")

    def _fill(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values(year_col).copy()
        ratio = np.where(g[value_col].notna() & g[denom_col].notna() & (g[denom_col] != 0),
                         g[value_col] / g[denom_col], np.nan)
        mean_ratio = np.nanmean(ratio)
        filled = g[value_col].isna() & g[denom_col].notna() & np.isfinite(mean_ratio)
        g.loc[filled, value_col] = g.loc[filled, denom_col] * mean_ratio
        g.loc[filled, measurement_col] = "estimated"
        g.loc[filled, "method_note"] = "extrapolation"
        return g

    df = df.groupby(group_key, dropna=False, group_keys=False).apply(_fill)
    return df


def percent_rank(s: pd.Series) -> pd.Series:
    # Similar to dplyr::percent_rank * 100
    s = pd.to_numeric(s, errors="coerce")
    return s.rank(pct=True) * 100

def _replace_many(series: pd.Series, mapping: dict) -> pd.Series:
    return series.replace(mapping)


# -----------------------------
# Configuration
# -----------------------------
@dataclass
class Paths:
    # Supplementary / relationship data (using trct_place_20 because it has stplcname)
    relationship_trct_place_20: Path


    # Utility data
    pge_ng_xlsx: Path
    pge_ng_xlsx_historical: Path
    socalgas_xlsx: Path
    sdge_xlsx: Path
    sdge_sheet_name_gas: str

    # NREL data
    nrel_city_profiles_xlsx: Path

    # CEC county totals
    cec_gas_county_res_csv: Path
    cec_gas_county_com_csv: Path

    # Output directory
    out_dir: Path


def load_paths_from_json(config_path: Path) -> Paths:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    def P(x: str) -> Path:
        return Path(x).expanduser().resolve()

    return Paths(
        relationship_trct_place_20=P(cfg["relationship_trct_place_20"]),
        pge_ng_xlsx=P(cfg["pge_ng_xlsx"]),
        pge_ng_xlsx_historical=P(cfg["pge_ng_xlsx_historical"]),
        socalgas_xlsx=P(cfg["socalgas_xlsx"]),
        sdge_xlsx=P(cfg["sdge_xlsx"]),
        sdge_sheet_name_gas=str(cfg.get("sdge_sheet_name_gas", "GAS")),
        nrel_city_profiles_xlsx=P(cfg["nrel_city_profiles_xlsx"]),
        cec_gas_county_res_csv=P(cfg["cec_gas_county_res_csv"]),
        cec_gas_county_com_csv=P(cfg["cec_gas_county_com_csv"]),
        out_dir=P(cfg["out_dir"]),
    )


# -----------------------------
# Core pipeline
# -----------------------------
def build_ca_place_and_county_lists(paths: Paths) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rel = read_csv(paths.relationship_trct_place_20)

    # ca_places_list
    ca_places_list = (
        rel.loc[:, ["cty", "ctyname", "stplc", "stplcname"]]
        .drop_duplicates()
        .assign(
            ctyname=lambda d: d["ctyname"].astype("string").str.slice(0, -11),
            place_type=lambda d: d["stplcname"].astype("string").str.slice(-8, -4),
            stplcname=lambda d: d["stplcname"].astype("string").str.slice(0, -9),
        )
    )
    ca_places_list = ca_places_list.loc[ca_places_list["place_type"].isin(["city", "town"]), :]
    ca_places_list = ca_places_list.drop(columns=["place_type"])

    # ca_county_list
    ca_county_list = (
        rel.loc[:, ["cty", "ctyname"]]
        .drop_duplicates()
        .assign(ctyname=lambda d: d["ctyname"].astype("string").str.slice(0, -11))
    )

    # Ensure types
    ca_places_list["stplc"] = ca_places_list["stplc"].astype("string")
    ca_places_list["cty"] = ca_places_list["cty"].astype("string")
    return ca_places_list, ca_county_list


def load_employment(paths: Paths) -> pd.DataFrame:
    """
    Load employee/worker data from Supabase lodes_employees_workplace table.
    This matches the data used in the People page Total workers chart.
    Uses LODES8 data (2002-2022).
    """
    if not SUPABASE_AVAILABLE:
        raise ValueError("Supabase is required but not available. Cannot load employee data.")
    
    print("📊 Loading employee data from Supabase lodes_employees_workplace (LODES8)...")
    supabase = get_supabase_client()
    
    # Fetch ALL available lodes_employees_workplace data for all geography types
    # LODES data covers 2002-2022 for place, county, and state
    # Use pagination to fetch all rows
    all_data = []
    page_size = 10000
    offset = 0
    
    while True:
        response = supabase.table('lodes_employees_workplace')\
            .select('geofips, location_name, county, state, geography_type, year, total_worker')\
            .in_('geography_type', ['place', 'county', 'state'])\
            .range(offset, offset + page_size - 1)\
            .execute()
        
        if not response.data or len(response.data) == 0:
            break
            
        all_data.extend(response.data)
        offset += page_size
        
        if len(response.data) < page_size:
            break
    
    if not all_data:
        raise ValueError("No data returned from Supabase lodes_employees_workplace")
    
    bp_all = pd.DataFrame(all_data)
    print(f"   Fetched {len(bp_all)} rows from Supabase")
    
    # Convert total_worker to numeric (may be stored as string)
    bp_all["total_worker"] = pd.to_numeric(bp_all["total_worker"], errors="coerce").fillna(0)
    
    # Handle geofips padding based on geography type
    # Places: 6-digit to 7-digit (add leading zero, e.g., 606000 -> 0606000)
    # Counties: 4-digit to 7-digit (add "06" prefix, e.g., 6001 -> 0606001)
    # State: keep as "6" (single digit for California)
    def pad_geofips_by_type(row):
        geofips = str(row["geofips"])
        geo_type = row["geography_type"]
        if geo_type == "place":
            return geofips.zfill(7)
        elif geo_type == "county":
            # County geofips in LODES are 4-digit (e.g., "6001"), need 7-digit with "06" prefix
            # e.g., "6001" -> "0606001"
            return "06" + geofips.zfill(5)
        elif geo_type == "state":
            # State geofips is "6" for California, keep as is
            return "6"
        return geofips.zfill(7)
    
    bp_all["geofips"] = bp_all.apply(pad_geofips_by_type, axis=1)
    
    # name fixes (only for places)
    place_mask = bp_all["geography_type"] == "place"
    bp_all.loc[place_mask, "location_name"] = _replace_many(
        bp_all.loc[place_mask, "location_name"],
        {
            "Ventura": "San Buenaventura (Ventura)",
            "Paso Robles": "El Paso de Robles (Paso Robles)",
        }
    )
    bp_all.loc[(bp_all["geofips"] == "0639003") & place_mask, "location_name"] = "La Cañada Flintridge"
    bp_all.loc[(bp_all["location_name"] == "Angels Camp") & place_mask, "location_name"] = "Angels"
    
    # Get year range
    year_min = bp_all["year"].min()
    year_max = bp_all["year"].max()
    print(f"✅ Loaded {len(bp_all)} records for years {year_min}-{year_max}")
    print(f"   Geography types: {bp_all['geography_type'].value_counts().to_dict()}")
    
    # Extrapolate worker data to cover 2005-2024
    # LODES data covers 2002-2022, but we need 2005-2024 for energy calculations
    if year_min > 2005 or year_max < 2024:
        print(f"   Extrapolating worker data to cover 2005-2024 for all geography types...")
        
        # For each geography (place, county, state), interpolate/extrapolate total_worker
        geography_list = bp_all[["geofips", "location_name", "county", "state", "geography_type"]].drop_duplicates()
        
        extended_data = []
        for _, geo in geography_list.iterrows():
            geo_data = bp_all[
                (bp_all["geofips"] == geo["geofips"]) &
                (bp_all["geography_type"] == geo["geography_type"])
            ].copy()
            
            # For places, also match on location_name
            if geo["geography_type"] == "place":
                geo_data = geo_data[geo_data["location_name"] == geo["location_name"]].copy()
            
            if len(geo_data) > 0:
                # Create full year range 2005 to 2024
                all_years = pd.DataFrame({"year": range(2005, 2025)})
                geo_full = all_years.merge(geo_data, on="year", how="left")
                
                # Fill in geography metadata
                for col in ["geofips", "location_name", "county", "state", "geography_type"]:
                    geo_full[col] = geo[col]
                
                # Interpolate/extrapolate total_worker
                # Sort by year for interpolation
                geo_full = geo_full.sort_values("year")
                
                # Interpolate (fill gaps between known values)
                geo_full["total_worker"] = geo_full["total_worker"].interpolate(method="linear", limit_direction="both")
                
                # Extrapolate backwards if needed (fill 2005 to year_min-1 using linear trend)
                known_values = geo_full[geo_full["total_worker"].notna()]
                if len(known_values) >= 2 and year_min > 2005:
                    first_year = known_values.iloc[0]["year"]
                    first_value = known_values.iloc[0]["total_worker"]
                    second_year = known_values.iloc[1]["year"]
                    second_value = known_values.iloc[1]["total_worker"]
                    
                    # Calculate trend (slope)
                    if second_year != first_year:
                        slope = (second_value - first_value) / (second_year - first_year)
                        
                        # Extrapolate backwards
                        for idx, row in geo_full.iterrows():
                            if pd.isna(row["total_worker"]) and row["year"] < first_year:
                                years_back = first_year - row["year"]
                                geo_full.loc[idx, "total_worker"] = first_value - (slope * years_back)
                
                # Extrapolate forward if needed (fill year_max+1 to 2024 using linear trend)
                if len(known_values) >= 2 and year_max < 2024:
                    last_year = known_values.iloc[-1]["year"]
                    last_value = known_values.iloc[-1]["total_worker"]
                    second_last_year = known_values.iloc[-2]["year"]
                    second_last_value = known_values.iloc[-2]["total_worker"]
                    
                    # Calculate trend (slope)
                    if last_year != second_last_year:
                        slope = (last_value - second_last_value) / (last_year - second_last_year)
                        
                        # Extrapolate forward
                        for idx, row in geo_full.iterrows():
                            if pd.isna(row["total_worker"]) and row["year"] > last_year:
                                years_forward = row["year"] - last_year
                                geo_full.loc[idx, "total_worker"] = last_value + (slope * years_forward)
                
                extended_data.append(geo_full)
        
        if extended_data:
            bp_all = pd.concat(extended_data, ignore_index=True)
            print(f"   Extended to {len(bp_all)} records covering years 2005-2024")
            
            # Verify extension worked
            extended_years = sorted(bp_all["year"].unique())
            print(f"   Years now available: {extended_years[:5]}...{extended_years[-5:]}")
    
    return bp_all


def load_population(paths: Paths, ca_places_list: pd.DataFrame, ca_county_list: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load population data from Supabase population table.
    Returns place-level and county-level population data for years 2005-2024.
    Falls back to Excel if Supabase is not available.
    """
    if SUPABASE_AVAILABLE:
        try:
            import logging
            logging.info("📊 Loading population data from Supabase population table...")
            supabase = get_supabase_client()
            
            # Load place population
            all_place_data = []
            page_size = 10000
            offset = 0
            
            while True:
                response = supabase.table('population')\
                    .select('geofips, location_name, county, geography_type, year, population')\
                    .eq('geography_type', 'City')\
                    .range(offset, offset + page_size - 1)\
                    .execute()
                
                if not response.data or len(response.data) == 0:
                    break
                    
                all_place_data.extend(response.data)
                offset += page_size
                
                if len(response.data) < page_size:
                    break
            
            if not all_place_data:
                raise ValueError("No data returned from Supabase population table for places")
            
            pop_place_data = pd.DataFrame(all_place_data)
            print(f"   Fetched {len(pop_place_data)} place population rows from Supabase")
            
            # Convert population to numeric
            pop_place_data["population"] = pd.to_numeric(pop_place_data["population"], errors="coerce").fillna(0)
            pop_place_data["year"] = pd.to_numeric(pop_place_data["year"], errors="coerce")

            # Convert geofips to string and pad to 7 digits
            pop_place_data["geofips"] = pop_place_data["geofips"].astype(str).str.zfill(7)
            
            # Name fixes to match ca_places
            pop_place_data["location_name"] = _replace_many(
                pop_place_data["location_name"],
                {
                    "Ventura": "San Buenaventura (Ventura)",
                    "Paso Robles": "El Paso de Robles (Paso Robles)",
                    "Angels Camp": "Angels",
                }
            )
            pop_place_data.loc[pop_place_data["geofips"] == "06039003", "location_name"] = "La Cañada Flintridge"
            
            # Special geofips mappings for cities with mismatches between population and energy files
            geofips_mapping = {
                "0630987": "0630994",  # Greenfield: pop=0630987, energy=0630994
                "0641922": "0641936",  # Live Oak: pop=0641922, energy=0641936
                "0649651": "0649670",  # Mountain View: pop=0649651, energy=0649670
            }
            
            # Apply geofips mapping for specific cities
            for pop_geofips, energy_geofips in geofips_mapping.items():
                city_rows = pop_place_data[pop_place_data["geofips"] == pop_geofips]
                if len(city_rows) > 0:
                    city_name = city_rows["location_name"].iloc[0]
                    pop_place_data.loc[pop_place_data["geofips"] == pop_geofips, "geofips"] = energy_geofips
                    print(f"   Mapped {city_name}: population geofips {pop_geofips} -> energy geofips {energy_geofips}")
            
            # Filter out Eastvale and Jurupa Valley (as in original R script)
            pop_place_data = pop_place_data[~pop_place_data["location_name"].isin(["Eastvale", "Jurupa Valley"])].copy()
            
            # Interpolate/extrapolate place population to cover 2005-2024
            if len(pop_place_data) > 0:
                place_list = pop_place_data[["geofips", "location_name", "county"]].drop_duplicates()
                extended_place_data = []
                
                for _, place in place_list.iterrows():
                    place_data = pop_place_data[
                        (pop_place_data["geofips"] == place["geofips"]) &
                        (pop_place_data["location_name"] == place["location_name"])
                    ].copy()
                    
                    if len(place_data) > 0:
                        all_years = pd.DataFrame({"year": range(2005, 2025)})
                        place_full = all_years.merge(place_data, on="year", how="left")
                        
                        for col in ["geofips", "location_name", "county", "geography_type"]:
                            if col in place.index:
                                place_full[col] = place[col]
                            elif len(place_data) > 0 and col in place_data.columns:
                                place_full[col] = place_data[col].iloc[0]
                        
                        place_full = place_full.sort_values("year")
                        place_full["population"] = pd.to_numeric(place_full["population"], errors="coerce")
                        place_full["population"] = place_full["population"].interpolate(method="linear", limit_direction="both")
                        
                        extended_place_data.append(place_full)
                
                if extended_place_data:
                    pop_place_data = pd.concat(extended_place_data, ignore_index=True)
                    print(f"   Extended place population to {len(pop_place_data)} records covering years 2005-2024")
            
            # Return place population in expected format
            ca_pop_place_tidy = pop_place_data.loc[:, ["geofips", "location_name", "county", "year", "population"]].copy()
            
            # Load county population
            all_county_data = []
            offset = 0
            
            while True:
                response = supabase.table('population')\
                    .select('geofips, location_name, year, population')\
                    .eq('geography_type', 'County')\
                    .range(offset, offset + page_size - 1)\
                    .execute()
                
                if not response.data or len(response.data) == 0:
                    break
                    
                all_county_data.extend(response.data)
                offset += page_size
                
                if len(response.data) < page_size:
                    break
            
            if all_county_data:
                county_pop_df = pd.DataFrame(all_county_data)
                county_pop_df["year"] = pd.to_numeric(county_pop_df["year"], errors="coerce")
                county_pop_df["population"] = pd.to_numeric(county_pop_df["population"], errors="coerce")
                
                # Format county geofips as 4 digits (e.g., "6001", not "0606001")
                county_pop_df["geofips"] = county_pop_df["geofips"].astype(str).str.lstrip("0")
                county_pop_df["geofips"] = county_pop_df["geofips"].apply(
                    lambda x: x if x.startswith("6") and len(x) == 4 else ("6" + x.zfill(3) if len(x) <= 3 else x)
                )
                
                # Merge with county list to get ctyname
                ca_counties_key = ca_county_list.rename(columns={"cty": "geofips"}).loc[:, ["geofips", "ctyname"]]
                # Format county list geofips to match
                ca_counties_key["geofips"] = ca_counties_key["geofips"].astype(str).str.lstrip("0")
                ca_counties_key["geofips"] = ca_counties_key["geofips"].apply(
                    lambda x: x if x.startswith("6") and len(x) == 4 else ("6" + x.zfill(3) if len(x) <= 3 else x)
                )
                
                ca_county_pop_long = county_pop_df.merge(
                    ca_counties_key,
                    on="geofips",
                    how="left"
                )
                ca_county_pop_long = ca_county_pop_long.rename(columns={"population": "Pop"})
                
                print(f"   Fetched {len(ca_county_pop_long)} county population rows from Supabase")
            else:
                # Fallback: create empty dataframe with expected structure
                ca_county_pop_long = pd.DataFrame(columns=["geofips", "ctyname", "year", "Pop"])

            return ca_pop_place_tidy, ca_county_pop_long

        except Exception as e:
            raise ValueError(f"Could not load population from Supabase: {e}. Supabase is required for this script.")
    else:
        # Fallback if Supabase not available
        raise ValueError("Supabase is required for this script. SUPABASE_AVAILABLE is False.")


def load_utility_data(paths: Paths, ca_places_list: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # PG&E NG (combine historical 2005-2022 with 2023-2024 update)
    def _read_pge(path: Path) -> pd.DataFrame:
        df = read_excel(path, dtype=str)
        if "USAGE_YEAR" in df.columns and "YEAR" not in df.columns:
            df = df.rename(columns={"USAGE_YEAR": "YEAR"})
        return df

    pge_ng = pd.concat(
        [_read_pge(paths.pge_ng_xlsx_historical), _read_pge(paths.pge_ng_xlsx)],
        ignore_index=True
    )
    # Some columns should be numeric; do best-effort conversion later.
    pge_ng = pge_ng[pge_ng["SVC_TYP"] == "G"].copy()
    pge_ng["County"] = title_case(pge_ng["TOT_COUNTY"])
    pge_ng["City"] = title_case(pge_ng["TOT_CITY"])
    pge_ng = pge_ng[~pge_ng["City"].astype("string").str.contains("Uninc", na=False)].copy()

    pge_ng["City"] = pge_ng["City"].replace(
        {
            "Suisun": "Suisun City",
            "Carmel": "Carmel-by-the-Sea",
            "Paso Robles": "El Paso de Robles (Paso Robles)",
            "Saint Helena": "St. Helena",
            "Mcfarland": "McFarland",
        }
    )

    # SoCalGas
    socal = read_excel(paths.socalgas_xlsx)
    socal = socal[~socal["City"].astype("string").str.contains("COUNTY", na=False)].copy()
    socal["County"] = title_case(socal["County"])
    socal["City"] = title_case(socal["City"])
    socal["Sector"] = title_case(socal["Sector"])
    # R: City = substr(City, 9, ...)
    socal["City"] = socal["City"].astype("string").str.slice(8)

    socal = socal.rename(columns={"City": "location", "year": "Year"})
    socal["location"] = socal["location"].replace(
        {
            "Ventura": "San Buenaventura (Ventura)",
            "La Canada": "La Cañada Flintridge",
            "Palos Verdes Ests": "Palos Verdes Estates",
            "Twenty Nine Palms": "Twentynine Palms",
            "Mcfarland": "McFarland",
        }
    )

    # SDGE gas sheet
    sdge = read_excel(paths.sdge_xlsx, sheet_name=paths.sdge_sheet_name_gas)
    sdge["COUNTY"] = title_case(sdge["COUNTY"])
    sdge["CITY"] = title_case(sdge["CITY"])
    sdge = sdge.rename(columns={"CITY": "location_name", "COUNTY": "county"})

    # join to places list by county and place name
    sdge = sdge.merge(
        ca_places_list,
        left_on=["county", "location_name"],
        right_on=["ctyname", "stplcname"],
        how="left",
    )
    sdge = sdge[sdge["stplc"].notna()].copy()

    return pge_ng, socal, sdge


def build_ng_place_series(
    ca_places_list: pd.DataFrame,
    employee_data: pd.DataFrame,
    ca_pop_place: pd.DataFrame,
    pge_ng: pd.DataFrame,
    socal: pd.DataFrame,
    sdge_raw: pd.DataFrame,
    nrel_city_profiles_xlsx: Path,
    sector: str,
    county_data: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Build NG time series for one sector ('Residential' or 'Commercial'), at place level,
    including observed utility data + NREL modeled 2016 fill, then interpolation/extrapolation to 2005–2024.
    """
    sector_key = "RES" if sector.lower().startswith("res") else "COM"

    # --------------------------
    # Observed utility data
    # --------------------------
    # PG&E
    # Convert relevant numeric columns if present
    for col in ["USAGE", "USAGE_AVERAGE", "USERYEARS", "YEAR"]:
        if col in pge_ng.columns:
            pge_ng[col] = pd.to_numeric(pge_ng[col], errors="coerce")
    pge_sector = pge_ng[(pge_ng["SECTOR"] == sector_key) & (pge_ng["USERYEARS"] > 0)].copy()
    pge_sector = pge_sector.merge(ca_places_list[["stplc", "stplcname"]], left_on="City", right_on="stplcname", how="left")
    pge_sector = pge_sector.rename(columns={"stplc": "geofips", "City": "location_name", "County": "county", "YEAR": "year"})
    # Filter out rows where merge failed (geofips is null) or USAGE is 0/null (same as electricity file)
    pge_sector = pge_sector.loc[(pge_sector["geofips"].notna()) & (pd.to_numeric(pge_sector["USAGE"], errors="coerce") > 0)].copy()
    pge_sector = pge_sector.assign(
        geography_type="place",
        sector=sector,
        total_therms=pge_sector["USAGE"],
        user_average=pge_sector["USAGE_AVERAGE"],
        data_source="PG&E",
        measurement="observed",
        method_note=pd.NA,
    )
    pge_sector = pge_sector.loc[:, ["geofips", "location_name", "geography_type", "county", "year",
                                   "sector", "total_therms", "user_average", "data_source", "measurement", "method_note"]]

    # SoCalGas (aggregate numeric columns by City/County/Year/Sector)
    # Note: socal comes from load_utility_data which renames 'City' to 'location' and 'year' to 'Year'
    socal_agg = (
        socal.rename(columns={"location": "City"})  # Rename back to City for consistency
        .groupby(["City", "County", "Year", "Sector"], dropna=False)
        .sum(numeric_only=True)
        .reset_index()
    )
    socal_sector = socal_agg[socal_agg["Sector"].astype("string").str.lower() == sector.lower()].copy()
    if "Therms" in socal_sector.columns and "Number of Customers" in socal_sector.columns:
        socal_sector["user_average"] = socal_sector["Therms"] / socal_sector["Number of Customers"]
    else:
        socal_sector["user_average"] = np.nan

    # Normalize city names: strip whitespace and remove "CITY OF" / "TOWN OF" prefix
    def normalize_city_name(name):
        name = str(name).strip().upper()
        for prefix in ["CITY OF ", "TOWN OF ", "CITY ", "TOWN "]:
            if name.startswith(prefix):
                name = name[len(prefix):].strip()
        return name
    
    socal_sector["City_normalized"] = socal_sector["City"].apply(normalize_city_name)
    ca_places_list["stplcname_normalized"] = ca_places_list["stplcname"].astype("string").apply(normalize_city_name)
    
    # Match on normalized names
    socal_sector = socal_sector[socal_sector["City_normalized"].isin(set(ca_places_list["stplcname_normalized"]))].copy()
    socal_sector = socal_sector.merge(
        ca_places_list[["stplc", "stplcname", "stplcname_normalized"]], 
        left_on="City_normalized", 
        right_on="stplcname_normalized", 
        how="left"
    )
    # Drop temporary normalization columns
    socal_sector = socal_sector.drop(columns=["City_normalized", "stplcname_normalized"], errors="ignore")
    socal_sector = socal_sector.rename(columns={"stplc": "geofips", "City": "location_name", "County": "county", "Year": "year", "Sector": "sector"})
    # Filter out rows where merge failed (geofips is null) or Therms is 0/null (same as electricity file)
    before_filter = len(socal_sector)
    socal_sector = socal_sector.loc[
        (socal_sector["geofips"].notna()) & 
        (pd.to_numeric(socal_sector.get("Therms", 0), errors="coerce") > 0)
    ].copy()
    after_filter = len(socal_sector)
    if before_filter > 0:
        logging.info(f"   SoCalGas {sector}: {before_filter} rows before filter, {after_filter} rows after filter (geofips not null and Therms > 0)")
    socal_sector = socal_sector.assign(
        geography_type="place",
        data_source="SoCalGas",
        measurement="observed",
        method_note=pd.NA,
        total_therms=socal_sector.get("Therms", np.nan),
    )
    socal_sector = socal_sector.loc[:, ["geofips", "location_name", "geography_type", "county", "year",
                                        "sector", "total_therms", "user_average", "data_source", "measurement", "method_note"]]

    # SDGE (compute total + user avg similarly to R)
    sdge = sdge_raw.copy()
    for col in ["USAGE", "USAGE_AVG", "YEAR"]:
        if col in sdge.columns:
            sdge[col] = pd.to_numeric(sdge[col], errors="coerce")
    sdge["user"] = sdge["USAGE"] / sdge["USAGE_AVG"]
    sdge_agg = (
        sdge.groupby(["stplc", "location_name", "county", "SECTOR", "YEAR"], dropna=False)
        .agg(total_therms=("USAGE", "sum"), user_sum=("user", "sum"))
        .reset_index()
    )
    sdge_agg["user_average"] = sdge_agg["total_therms"] / sdge_agg["user_sum"]
    sdge_agg = sdge_agg.assign(
        geography_type="place",
        data_source="SDGE",
        measurement="observed",
        method_note=pd.NA,
    ).rename(columns={"stplc": "geofips", "YEAR": "year", "SECTOR": "sector"})
    sdge_sector = sdge_agg[(sdge_agg["sector"] == sector_key) & (sdge_agg["total_therms"] > 0)].copy()
    sdge_sector["sector"] = sector
    sdge_sector = sdge_sector.loc[:, ["geofips", "location_name", "geography_type", "county", "year",
                                      "sector", "total_therms", "user_average", "data_source", "measurement", "method_note"]]
    # Same as electricity: SDG&E file starts mid-2021 — drop observed 2021 for SDGE cities.
    _sd_y = pd.to_numeric(sdge_sector["year"], errors="coerce")
    n_sdge_2021 = int((_sd_y == 2021).sum())
    sdge_sector = sdge_sector.loc[_sd_y != 2021].copy()
    if n_sdge_2021:
        logging.info(
            "   SDGE %s: dropped %s rows for year 2021 (partial calendar year)",
            sector,
            n_sdge_2021,
        )

    observed = pd.concat([pge_sector, socal_sector, sdge_sector], ignore_index=True)
    # Filter out any rows with null geofips before padding (shouldn't happen after above fixes, but safety check)
    observed = observed.loc[observed["geofips"].notna()].copy()
    observed["geofips"] = pad_geofips(observed["geofips"])

    # --------------------------
    # NREL modeled (2016)
    # --------------------------
    nrel = read_excel(nrel_city_profiles_xlsx)
    # Two variants appear in the R script; this implementation uses the one keyed by city_name and state_abbr.
    # You may need to adjust these column names to match your workbook.
    if "state_abbr" in nrel.columns:
        nrel = nrel[nrel["state_abbr"] == "CA"].copy()

    # Clean city name field heuristically (match R intent)
    if "city_name" in nrel.columns:
        city_col = "city_name"
    elif "city_state_name" in nrel.columns:
        city_col = "city_state_name"
    else:
        raise KeyError("NREL workbook must contain 'city_name' or 'city_state_name'")

    nrel[city_col] = nrel[city_col].astype("string").str.strip()
    city_name = nrel[city_col].astype("string")

    # Strip trailing ", CA" or " CA" if present
    city_name = city_name.str.replace(r",\s*CA$", "", regex=True).str.replace(r"\s+CA$", "", regex=True)
    nrel["city_name_clean"] = city_name

    # Convert Mcf -> therms conversion used in R (10.38 therms per Mcf)
    def get_num(col: str) -> pd.Series:
        return pd.to_numeric(nrel.get(col), errors="coerce")

    nrel["res_ng_therms"] = get_num("Residential Natural Gas consumption (Mcf)") * 10.38
    nrel["res_ng_users"] = get_num("Residential Natural Gas utility customers")
    nrel["com_ng_therms"] = get_num("Commercial Natural Gas consumption (Mcf)") * 10.38
    nrel["com_ng_users"] = get_num("Commercial Natural Gas utility customers")
    nrel["year"] = 2016

    # Map to place list (same approach as electricity file - use geofips first)
    # Prefer geofips mapping if city_id exists; else join by name.
    if "city_id" in nrel.columns:
        nrel["geofips"] = pad_geofips(nrel["city_id"])
        # Merge by geofips first (more reliable), then by name as fallback
        ca_places_renamed = ca_places_list.rename(columns={"stplc": "geofips", "stplcname": "location_name"})
        ca_places_renamed["geofips"] = pad_geofips(ca_places_renamed["geofips"])
        nrel_join = nrel.merge(
            ca_places_renamed[["geofips", "location_name", "ctyname"]],
            on="geofips",
            how="left"
        )
        # For rows where geofips merge failed, try name matching
        failed = nrel_join["location_name"].isna()
        if failed.any():
            nrel_failed = nrel[failed].copy()
            nrel_failed = nrel_failed.merge(
                ca_places_renamed[["geofips", "location_name", "ctyname"]],
                left_on="city_name_clean",
                right_on="location_name",
                how="left",
                suffixes=("", "_name")
            )
            # Update failed rows with name-matched results
            for idx in nrel_failed.index:
                if pd.notna(nrel_failed.loc[idx, "location_name"]):
                    nrel_join.loc[idx, "location_name"] = nrel_failed.loc[idx, "location_name"]
                    nrel_join.loc[idx, "ctyname"] = nrel_failed.loc[idx, "ctyname"]
                    nrel_join.loc[idx, "geofips"] = nrel_failed.loc[idx, "geofips"]
    else:
        ca_places_renamed = ca_places_list.rename(columns={"stplc": "geofips", "stplcname": "location_name"})
        ca_places_renamed["geofips"] = pad_geofips(ca_places_renamed["geofips"])
        nrel_join = nrel.merge(
            ca_places_renamed[["geofips", "location_name", "ctyname"]],
            left_on="city_name_clean",
            right_on="location_name",
            how="left"
        )

    # Build tidy NREL for missing cities
    if sector.lower().startswith("res"):
        therm_col, users_col = "res_ng_therms", "res_ng_users"
    else:
        therm_col, users_col = "com_ng_therms", "com_ng_users"

    # Filter to only rows where merge succeeded (have geofips and location_name)
    nrel_join_valid = nrel_join[nrel_join["geofips"].notna() & nrel_join["location_name"].notna()].copy()

    nrel_tidy = (
        nrel_join_valid.loc[:, ["geofips", "location_name", "ctyname", "year", therm_col, users_col]]
        .rename(columns={"ctyname": "county"})
        .assign(
            geography_type="place",
            sector=sector,
            total_therms=lambda d: pd.to_numeric(d[therm_col], errors="coerce"),
            user_average=np.nan,
            data_source="NREL",
            measurement="estimated",
            method_note="modeled by NREL",
        )
        .loc[:, ["geofips", "location_name", "geography_type", "county", "year",
                 "sector", "total_therms", "user_average", "data_source", "measurement", "method_note"]]
    )
    # Filter out rows with null total_therms
    nrel_tidy = nrel_tidy[nrel_tidy["total_therms"].notna() & (nrel_tidy["total_therms"] > 0)].copy()

    # Keep only NREL rows for cities not already present in observed (same as electricity file)
    # Filter by geofips (more reliable than name matching)
    if len(observed) > 0:
        geofips_with_observed = set(observed["geofips"].astype(str).str.zfill(7).unique())
        nrel_tidy["geofips"] = pad_geofips(nrel_tidy["geofips"])
        nrel_tidy["geofips_str"] = nrel_tidy["geofips"].astype(str).str.zfill(7)
        nrel_tidy = nrel_tidy[~nrel_tidy["geofips_str"].isin(geofips_with_observed)].copy()
        nrel_tidy = nrel_tidy.drop(columns=["geofips_str"], errors="ignore")
    else:
        nrel_tidy["geofips"] = pad_geofips(nrel_tidy["geofips"])

    # Use subset to only check geofips, year, sector for duplicates
    # This allows multiple data sources (PG&E, SoCalGas, SDGE) for the same city/year/sector
    ng_before_interp = pd.concat([observed, nrel_tidy], ignore_index=True).drop_duplicates(subset=["geofips", "year", "sector"], keep="first")

    from sdge_2021_synthetic_energy import append_sdge_2021_synthetic_ng_before_interp

    emp_place_ng = employee_data.loc[employee_data["geography_type"] == "place", ["geofips", "year", "total_worker"]].copy()
    emp_place_ng["geofips"] = pad_geofips(emp_place_ng["geofips"])
    denom_ng = (
        ca_pop_place[["geofips", "year", "population"]].copy()
        if sector.lower().startswith("res")
        else emp_place_ng
    )
    ng_before_interp = append_sdge_2021_synthetic_ng_before_interp(
        ng_before_interp,
        ca_places_list,
        county_data,
        denom_ng,
        sector=sector,
    )

    # Log SoCalGas rows before and after drop_duplicates
    socal_before = len(observed[observed["data_source"] == "SoCalGas"])
    socal_after = len(ng_before_interp[ng_before_interp["data_source"] == "SoCalGas"])
    if socal_before > 0:
        logging.info(f"   SoCalGas {sector}: {socal_before} rows in observed, {socal_after} rows after drop_duplicates (subset=['geofips', 'year', 'sector'])")
    ng_before_interp["year"] = pd.to_numeric(ng_before_interp["year"], errors="coerce").astype(int)
    # Ensure geofips are properly formatted as 7-digit strings for merging
    ng_before_interp["geofips"] = pad_geofips(ng_before_interp["geofips"])

    # --------------------------
    # Interpolation (within observed min/max year per place)
    # --------------------------
    # Create full year range per city based on observed min/max years (like R)
    # Use geofips directly from ng_before_interp instead of trying to look it up again
    minmax = (
        ng_before_interp.groupby(["geofips", "location_name", "sector", "geography_type"], dropna=False)
        .agg(min_year=("year", "min"), max_year=("year", "max"))
        .reset_index()
    )
    rows = []
    for _, r in minmax.iterrows():
        years = list(range(int(r["min_year"]), int(r["max_year"]) + 1))
        for y in years:
            rows.append(
                {
                    "geofips": r["geofips"],
                    "location_name": r["location_name"],
                    "sector": r["sector"],
                    "geography_type": r["geography_type"],
                    "year": y,
                }
            )
    full_years = pd.DataFrame(rows)
    # Get county from ca_places_list if needed, but geofips is already correct
    ca_places_key = ca_places_list.rename(columns={"stplc": "geofips", "stplcname": "location_name"})[["geofips", "location_name", "ctyname"]]
    ca_places_key["geofips"] = pad_geofips(ca_places_key["geofips"])
    full_years = full_years.merge(
        ca_places_key[["geofips", "ctyname"]],
        on="geofips",
        how="left",
    ).rename(columns={"ctyname": "county"})
    # Ensure geofips is properly formatted
    full_years["geofips"] = pad_geofips(full_years["geofips"])

    # Ensure geofips are strings and match format for merge
    ng_before_interp_merge = ng_before_interp.drop(columns=["county"], errors="ignore").copy()
    ng_before_interp_merge["geofips"] = ng_before_interp_merge["geofips"].astype(str)
    full_years["geofips"] = full_years["geofips"].astype(str)

    ng_full_span = full_years.merge(
        ng_before_interp_merge,
        on=["geofips", "location_name", "geography_type", "year", "sector"],
        how="left",
        suffixes=("", "_obs"),
    )

    # Interpolate total_therms within span
    interp_df, single_df = linear_interpolate_group(
        ng_full_span,
        group_cols=["location_name", "geofips"],
        year_col="year",
        value_col="total_therms",
        min_points=2,
    )
    ng_before_extrap = pd.concat([interp_df, single_df], ignore_index=True)
    ng_before_extrap["geography_type"] = ng_before_extrap["geography_type"].astype("string").str.lower()
    # Log SoCalGas rows after interpolation
    socal_after_interp = len(ng_before_extrap[ng_before_extrap.get("data_source", pd.Series()) == "SoCalGas"])
    if socal_after > 0:
        logging.info(f"   SoCalGas {sector}: {socal_after} rows after drop_duplicates, {socal_after_interp} rows after interpolation")

    # --------------------------
    # Extrapolation to full 2005–2024 panel
    # --------------------------
    all_years = list(range(2005, 2025))
    # Create panel with properly formatted geofips from the start
    ca_places_panel = ca_places_list.rename(columns={"stplc": "geofips", "stplcname": "location_name", "ctyname": "county"})[
        ["geofips", "location_name", "county"]
    ]
    ca_places_panel["geofips"] = pad_geofips(ca_places_panel["geofips"])
    
    # Create panel by merging places with years, using padded geofips
    panel = ca_places_panel[["geofips"]].drop_duplicates().merge(
        pd.DataFrame({"year": all_years}), how="cross"
    )
    # Merge back to get location_name and county
    panel = panel.merge(
        ca_places_panel[["geofips", "location_name", "county"]],
        on="geofips",
        how="left",
    ).assign(geography_type="place", sector=sector)

    # Ensure geofips are strings and match format for merge
    ng_before_extrap_merge = ng_before_extrap.drop(columns=["county"], errors="ignore").copy()
    # Ensure all merge keys are properly formatted
    ng_before_extrap_merge["geofips"] = pad_geofips(ng_before_extrap_merge["geofips"])
    ng_before_extrap_merge["geofips"] = ng_before_extrap_merge["geofips"].astype(str)
    ng_before_extrap_merge["location_name"] = ng_before_extrap_merge["location_name"].astype(str).str.strip()
    ng_before_extrap_merge["sector"] = ng_before_extrap_merge["sector"].astype(str)
    ng_before_extrap_merge["geography_type"] = ng_before_extrap_merge["geography_type"].astype(str).str.lower()
    ng_before_extrap_merge["year"] = pd.to_numeric(ng_before_extrap_merge["year"], errors="coerce")
    
    panel["geofips"] = panel["geofips"].astype(str)
    panel["location_name"] = panel["location_name"].astype(str).str.strip()
    panel["sector"] = panel["sector"].astype(str)
    panel["geography_type"] = panel["geography_type"].astype(str).str.lower()
    panel["year"] = pd.to_numeric(panel["year"], errors="coerce")

    ng_full = panel.merge(
        ng_before_extrap_merge,
        on=["location_name", "geofips", "sector", "geography_type", "year"],
        how="left",
    )
    # Log SoCalGas rows after panel merge
    socal_after_merge = len(ng_full[ng_full.get("data_source", pd.Series()) == "SoCalGas"])
    if socal_after_interp > 0:
        logging.info(f"   SoCalGas {sector}: {socal_after_interp} rows after interpolation, {socal_after_merge} rows after panel merge")

    # Add denominator for extrapolation
    if sector.lower().startswith("res"):
        ng_full = ng_full.merge(ca_pop_place[["geofips", "year", "population"]], on=["geofips", "year"], how="left")
        denom_col = "population"
    else:
        # employee_data has "total_worker" column from Supabase
        worker_cols = ["geofips", "year"]
        if "total_worker" in employee_data.columns:
            worker_cols.append("total_worker")
        ng_full = ng_full.merge(employee_data[worker_cols], on=["geofips", "year"], how="left")
        denom_col = "total_worker"

    # Calculate county-level user_average ratios if county_data is provided
    county_ratios = None
    if county_data is not None and len(county_data) > 0:
        # Check which denominator column exists in county_data
        actual_denom_col = None
        for col in [denom_col, "total_worker"]:
            if col in county_data.columns:
                actual_denom_col = col
                break
        
        if actual_denom_col:
            # Calculate county-level user_average for each year
            county_agg = county_data.groupby(['geofips', 'year']).agg({
                'total_therms': 'sum',
                actual_denom_col: 'sum'
            }).reset_index()
            
            # Update denom_col to match what we actually used
            denom_col = actual_denom_col
        
        # Calculate user_average for each county-year
        county_agg['user_average'] = np.where(
            (county_agg['total_therms'].notna()) & 
            (county_agg[denom_col].notna()) & 
            (county_agg[denom_col] > 0),
            county_agg['total_therms'] / county_agg[denom_col],
            np.nan
        )
        
        # Calculate year-over-year ratios for each county
        county_ratios_list = []
        for county_geofips in county_agg['geofips'].unique():
            county_df = county_agg[county_agg['geofips'] == county_geofips].sort_values('year')
            for i in range(1, len(county_df)):
                prev_row = county_df.iloc[i-1]
                curr_row = county_df.iloc[i]
                
                if (pd.notna(prev_row['user_average']) and prev_row['user_average'] > 0 and
                    pd.notna(curr_row['user_average']) and curr_row['user_average'] > 0):
                    ratio = curr_row['user_average'] / prev_row['user_average']
                    # Normalize geofips to string for consistency
                    county_ratios_list.append({
                        'geofips': str(county_geofips),
                        'year': curr_row['year'],
                        'user_avg_ratio': ratio
                    })
        
            if county_ratios_list:
                county_ratios = pd.DataFrame(county_ratios_list)
                print(f"   Calculated {len(county_ratios)} county-level user_average ratios")
    
    # Create county lookup for cities (geofips -> county geofips)
    # Get county name from ca_places and map to county geofips
    city_to_county = {}
    if county_ratios is not None and len(county_ratios) > 0:
        # Get county names from ca_places
        for _, row in ng_full.iterrows():
            city_geofips = str(row['geofips']).zfill(7)
            county_name = row.get('county', '')
            
            # Find county geofips from county_data
            if county_name and county_data is not None:
                county_rows = county_data[
                    (county_data['location_name'] == county_name) & 
                    (county_data['geography_type'].str.lower() == 'county')
                ]
                if len(county_rows) > 0:
                    county_geofips = str(county_rows.iloc[0]['geofips'])
                    city_to_county[city_geofips] = county_geofips
    
    # Extrapolate missing using county-level user_average ratios
    # If county ratios are available, use them; otherwise fall back to fixed methodology
    merged = ng_full.copy()
    
    def _extrapolate_by_user_average(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()
        g = g.sort_values("year").reset_index(drop=True)
        
        # Get observed data points (where we have both total_therms and denominator)
        observed_mask = g["total_therms"].notna() & g[denom_col].notna() & (g[denom_col] > 0)
        observed = g[observed_mask].copy()
        
        # If no observed data, check for NREL 2016 data
        if len(observed) == 0:
            # Check if NREL data exists for 2016
            nrel_2016 = g[(g["year"] == 2016) & (g["data_source"] == "NREL") & g[denom_col].notna() & (g[denom_col] > 0)]
            if len(nrel_2016) > 0:
                # Use NREL 2016 as the base year
                nrel_idx = nrel_2016.index[0]
                nrel_energy = g.loc[nrel_idx, "total_therms"]
                nrel_denom = g.loc[nrel_idx, denom_col]
                nrel_user_avg = nrel_energy / nrel_denom if nrel_denom > 0 else np.nan
                
                # Set 2016 as observed
                g.loc[nrel_idx, "total_therms"] = nrel_energy
                g.loc[nrel_idx, "user_average"] = nrel_user_avg
                if "measurement" in g.columns:
                    g.loc[nrel_idx, "measurement"] = "estimated"
                if "method_note" in g.columns:
                    g.loc[nrel_idx, "method_note"] = "NREL 2016"
                
                # Now we have one observed point (2016), proceed with extrapolation
                observed = g[g["year"] == 2016].copy()
            else:
                # No data at all, return as-is
                return g
        
        # Find first and most recent observed years
        first_observed_year = observed["year"].min()
        most_recent_year = observed["year"].max()
        first_observed_idx = g[g["year"] == first_observed_year].index[0]
        most_recent_idx = g[g["year"] == most_recent_year].index[0]
        first_observed_energy = g.loc[first_observed_idx, "total_therms"]
        first_observed_denom = g.loc[first_observed_idx, denom_col]
        most_recent_energy = g.loc[most_recent_idx, "total_therms"]
        most_recent_denom = g.loc[most_recent_idx, denom_col]
        most_recent_user_avg = most_recent_energy / most_recent_denom if most_recent_denom > 0 else np.nan
        
        # Get city geofips and find corresponding county
        city_geofips = str(g["geofips"].iloc[0]).zfill(7)
        county_geofips = city_to_county.get(city_geofips, None)
        
        # Forward extrapolation: years after most recent observed year
        forward_mask = (g["year"] > most_recent_year) & g["total_therms"].isna() & g[denom_col].notna() & (g[denom_col] > 0)
        
        if forward_mask.sum() > 0:
            # Sort by year for sequential calculation
            forward_years = g[forward_mask].sort_values("year")
            prev_year = most_recent_year
            prev_energy = most_recent_energy
            prev_denom = most_recent_denom
            prev_user_avg = most_recent_user_avg
            
            for idx, row in forward_years.iterrows():
                year = row["year"]
                denom_Y = row[denom_col]
                
                # Try to use county ratio for this year
                county_ratio = None
                if county_ratios is not None and county_geofips is not None:
                    # Normalize county_geofips to string for lookup
                    county_geofips_str = str(county_geofips)
                    county_year_ratios = county_ratios[
                        (county_ratios['geofips'] == county_geofips_str) & 
                        (county_ratios['year'] == year)
                    ]
                    if len(county_year_ratios) > 0:
                        county_ratio = county_year_ratios.iloc[0]['user_avg_ratio']
                
                if county_ratio is not None and np.isfinite(county_ratio) and county_ratio > 0:
                    # Use county ratio: city_user_avg_Y = city_user_avg_prev * county_ratio
                    user_avg_Y = prev_user_avg * county_ratio
                    energy_Y = user_avg_Y * denom_Y
                    method_note = f"extrapolation (county ratio: {county_ratio:.4f})"
                else:
                    # Fallback to fixed methodology if county ratio not available
                    EFFICIENCY_IMPROVEMENT = 0.02
                    DENOM_ELASTICITY = 0.2
                    
                    if prev_denom > 0:
                        denom_growth_rate = (denom_Y - prev_denom) / prev_denom
                    else:
                        denom_growth_rate = 0
                    
                    denom_effect = 1 + (DENOM_ELASTICITY * denom_growth_rate)
                    efficiency_effect = 1 - EFFICIENCY_IMPROVEMENT
                    
                    energy_Y = prev_energy * denom_effect * efficiency_effect
                    user_avg_Y = energy_Y / denom_Y if denom_Y > 0 else np.nan
                    method_note = "extrapolation (3% efficiency, 0.2 elasticity, fallback)"
                
                # Ensure positive and finite
                if np.isfinite(energy_Y) and energy_Y > 0:
                    g.loc[idx, "total_therms"] = energy_Y
                    g.loc[idx, "user_average"] = user_avg_Y
                    if "measurement" in g.columns:
                        g.loc[idx, "measurement"] = "estimated"
                    if "method_note" in g.columns:
                        g.loc[idx, "method_note"] = method_note
                    
                    # Update for next iteration
                    prev_year = year
                    prev_energy = energy_Y
                    prev_denom = denom_Y
                    prev_user_avg = user_avg_Y
        
        # Backward extrapolation: years before first observed year
        first_observed_user_avg = first_observed_energy / first_observed_denom if first_observed_denom > 0 else np.nan
        backward_mask = (g["year"] < first_observed_year) & g["total_therms"].isna() & g[denom_col].notna() & (g[denom_col] > 0)
        
        if backward_mask.sum() > 0:
            # Sort by year descending (work backwards from first observed year)
            backward_years = g[backward_mask].sort_values("year", ascending=False)
            next_year = first_observed_year
            next_energy = first_observed_energy
            next_denom = first_observed_denom
            next_user_avg = first_observed_user_avg
            
            for idx, row in backward_years.iterrows():
                year = row["year"]
                denom_Y = row[denom_col]
                
                # Try to use county ratio for this year (backward: ratio from year+1 to year)
                # County ratios are stored as forward ratios: ratio[year] = user_avg[year] / user_avg[year-1]
                # For backward extrapolation from next_year to year:
                #   user_avg[year] = user_avg[next_year] / ratio[next_year]
                #   (because ratio[next_year] = user_avg[next_year] / user_avg[year])
                county_ratio = None
                if county_ratios is not None and county_geofips is not None:
                    # Normalize county_geofips to string for lookup
                    county_geofips_str = str(county_geofips)
                    # Find ratio for next_year (which is year+1 when going backward)
                    # This ratio represents: user_avg[next_year] / user_avg[year]
                    county_year_ratios = county_ratios[
                        (county_ratios['geofips'] == county_geofips_str) & 
                        (county_ratios['year'] == next_year)
                    ]
                    if len(county_year_ratios) > 0:
                        # For backward, use the forward ratio directly (not inverted)
                        # ratio[next_year] = user_avg[next_year] / user_avg[year]
                        # So: user_avg[year] = user_avg[next_year] / ratio[next_year]
                        forward_ratio = county_year_ratios.iloc[0]['user_avg_ratio']
                        county_ratio = forward_ratio if forward_ratio > 0 else None
                
                if county_ratio is not None and np.isfinite(county_ratio) and county_ratio > 0:
                    # Use county ratio: city_user_avg_Y = city_user_avg_next / county_ratio
                    # This correctly applies the county trend going backward
                    user_avg_Y = next_user_avg / county_ratio
                    energy_Y = user_avg_Y * denom_Y
                    method_note = f"extrapolation (county ratio: {county_ratio:.4f}, backward)"
                else:
                    # Fallback to fixed methodology
                    EFFICIENCY_IMPROVEMENT = 0.02
                    DENOM_ELASTICITY = 0.2
                    
                    if denom_Y > 0:
                        denom_growth_rate = (next_denom - denom_Y) / denom_Y
                    else:
                        denom_growth_rate = 0
                    
                    denom_effect = 1 / (1 + (DENOM_ELASTICITY * denom_growth_rate))
                    efficiency_effect = 1 / (1 - EFFICIENCY_IMPROVEMENT)
                    
                    energy_Y = next_energy * denom_effect * efficiency_effect
                    user_avg_Y = energy_Y / denom_Y if denom_Y > 0 else np.nan
                    method_note = "extrapolation (3% efficiency, 0.2 elasticity, backward, fallback)"
                
                # Ensure positive and finite
                if np.isfinite(energy_Y) and energy_Y > 0:
                    g.loc[idx, "total_therms"] = energy_Y
                    g.loc[idx, "user_average"] = user_avg_Y
                    if "measurement" in g.columns:
                        g.loc[idx, "measurement"] = "estimated"
                    if "method_note" in g.columns:
                        g.loc[idx, "method_note"] = method_note
                    
                    # Update for next iteration (moving further back in time)
                    next_year = year
                    next_energy = energy_Y
                    next_denom = denom_Y
                    next_user_avg = user_avg_Y
        
        return g
    
    ng_full_new = merged.groupby("geofips", group_keys=False).apply(_extrapolate_by_user_average).reset_index(drop=True)

    # --------------------------
    # Final tidy + percentile
    # --------------------------
    keep_cols = ["geofips", "location_name", "county", "geography_type", "year", "sector",
                 denom_col, "total_therms", "user_average", "data_source", "measurement", "method_note"]
    ng_full_new = ng_full_new.loc[:, [c for c in keep_cols if c in ng_full_new.columns]].copy()
    ng_full_new["state"] = "California"
    ng_full_new["geography_type"] = ng_full_new["geography_type"].astype("string").str.lower()

    ng_full_new["percentile"] = np.where(
        ng_full_new["geography_type"] == "place",
        ng_full_new.groupby(["geography_type", "year", "sector"], dropna=False)["total_therms"].transform(percent_rank),
        np.nan,
    )

    return ng_full_new


def load_cec_county(paths: Paths, which: str, ca_county_pop_long: Optional[pd.DataFrame] = None, employee_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Load CEC county totals for residential/commercial.
    The R script uses two files and joins population (res) or workers (com).
    """
    if which == "res":
        cec = read_csv(paths.cec_gas_county_res_csv)
        # Filter to counties only (exclude State rows)
        if "geography_type" in cec.columns:
            cec = cec[cec["geography_type"].str.lower() == "county"].copy()
        # Ensure geography_type is set to "county" (lowercase)
        if "geography_type" not in cec.columns:
            cec["geography_type"] = "county"
        else:
            cec["geography_type"] = cec["geography_type"].astype(str).str.lower()
        
        if ca_county_pop_long is not None and len(ca_county_pop_long) > 0:
            tmp = ca_county_pop_long.copy()
            # Supabase data uses "year" (lowercase) and "ctyname" (from county list merge)
            # Ensure year is numeric
            tmp["year"] = pd.to_numeric(tmp["year"], errors="coerce")
            # Merge on ctyname (which should match cec's location_name), year, and geofips
            # Note: ca_county_pop_long has "Pop" column, rename to "population" for consistency
            # Rename ctyname to location_name for merge, but drop location_name if it exists
            if "location_name" in tmp.columns:
                tmp = tmp.drop(columns=["location_name"])
            tmp = tmp.rename(columns={"Pop": "population", "ctyname": "location_name"})
            # Ensure geofips are strings for both dataframes
            tmp["geofips"] = tmp["geofips"].astype(str)
            cec["geofips"] = cec["geofips"].astype(str)
            cec["year"] = pd.to_numeric(cec["year"], errors="coerce")
            cec = cec.merge(tmp[["location_name", "year", "geofips", "population"]], 
                          on=["location_name", "year", "geofips"], 
                          how="left")
        cec = cec.assign(
            method_note="NA",
            county=lambda d: d["location_name"],
            total_therms=lambda d: d.get("MMTherms", np.nan),
            sector="Residential",
            data_source="CEC",
            measurement="observed",
        )
        # Calculate user_average for counties (therms per population)
        cec["user_average"] = np.where(
            (cec["total_therms"].notna()) & 
            (cec["population"].notna()) & 
            (cec["population"] > 0),
            cec["total_therms"] / cec["population"],
            np.nan
        )
        # Keep expected columns
        cols = ["geofips", "location_name", "geography_type", "county", "year", "sector", "population",
                "total_therms", "user_average", "data_source", "measurement", "method_note"]
        return cec.loc[:, [c for c in cols if c in cec.columns]].copy()

    if which == "com":
        cec = read_csv(paths.cec_gas_county_com_csv)
        # Filter to counties only (exclude State rows)
        if "geography_type" in cec.columns:
            cec = cec[cec["geography_type"].str.lower() == "county"].copy()
        # Ensure geography_type is set to "county" (lowercase)
        if "geography_type" not in cec.columns:
            cec["geography_type"] = "county"
        else:
            cec["geography_type"] = cec["geography_type"].astype(str).str.lower()
        
        if employee_data is not None:
            # Filter to county level workers
            county_workers = employee_data[employee_data["geography_type"] == "county"].copy()
            if len(county_workers) > 0:
                # Ensure types match for merge
                # Worker data has 7-digit geofips (e.g., "0606001"), CEC has 4-digit (e.g., "6001")
                # Normalize worker geofips to 4-digit by removing "06" prefix and leading zeros
                county_workers["geofips"] = county_workers["geofips"].astype(str)
                # Remove "06" prefix and any leading zeros to get 4-digit county code
                county_workers["geofips"] = county_workers["geofips"].str.replace("^06", "", regex=True).str.lstrip("0")
                county_workers["year"] = pd.to_numeric(county_workers["year"], errors="coerce")
                cec["geofips"] = cec["geofips"].astype(str)
                cec["year"] = pd.to_numeric(cec["year"], errors="coerce")
                # Merge on geofips and year only (location_name might not match due to "County" suffix)
                # The employee_data has "total_worker" column from Supabase
                worker_cols = ["year", "geofips"]
                if "total_worker" in county_workers.columns:
                    worker_cols.append("total_worker")
                    cec = cec.merge(county_workers[worker_cols], 
                                  on=["year", "geofips"], 
                                  how="left")
                else:
                    # If total_worker doesn't exist, just merge without it
                    cec = cec.merge(county_workers[["year", "geofips"]], 
                                  on=["year", "geofips"], 
                                  how="left")
                    cec["total_worker"] = np.nan
        cec = cec.assign(
            method_note="NA",
            county=lambda d: d["location_name"],
            total_therms=lambda d: d.get("MMTherms", np.nan),
            sector="Commercial",
            data_source="CEC",
            measurement="observed",
        )
        # Calculate user_average for counties (therms per worker)
        cec["user_average"] = np.where(
            (cec["total_therms"].notna()) & 
            (cec["total_worker"].notna()) & 
            (cec["total_worker"] > 0),
            cec["total_therms"] / cec["total_worker"],
            np.nan
        )
        cols = ["geofips", "location_name", "geography_type", "county", "year", "sector", "total_worker",
                "total_therms", "user_average", "data_source", "measurement", "method_note"]
        return cec.loc[:, [c for c in cols if c in cec.columns]].copy()

    raise ValueError("which must be 'res' or 'com'")


def _upload_ng_format_tables_to_supabase(
    ng_res_format: pd.DataFrame,
    ng_com_format: pd.DataFrame,
) -> None:
    """
    Upsert ng_res_format / ng_com_format (same logic as upsert_energy_tables.upsert_dataframe_to_supabase).
    """
    import os

    if not os.getenv("SUPABASE_SERVICE_ROLE_KEY") or not os.getenv("SUPABASE_URL"):
        logging.info(
            "Skipping Supabase upsert: set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in python/.env"
        )
        return
    logging.info("Supabase: upserting ng_res_format / ng_com_format")
    upsert_dataframe_to_supabase(ng_res_format, "ng_res_format")
    upsert_dataframe_to_supabase(ng_com_format, "ng_com_format")


def run(paths: Paths, *, write_csv: bool = True, supabase: bool = True) -> None:
    paths.out_dir.mkdir(parents=True, exist_ok=True)

    ca_places_list, ca_county_list = build_ca_place_and_county_lists(paths)
    employee_data = load_employment(paths)
    ca_pop_place, ca_county_pop_long = load_population(paths, ca_places_list, ca_county_list)
    pge_ng, socal, sdge_raw = load_utility_data(paths, ca_places_list)

    # Load county data FIRST so we can use it for extrapolation ratios
    ng_res_cec = load_cec_county(paths, which="res", ca_county_pop_long=ca_county_pop_long)
    ng_com_cec = load_cec_county(paths, which="com", employee_data=employee_data)
    
    # Residential places (pass county data for extrapolation)
    ng_res_place = build_ng_place_series(
        ca_places_list=ca_places_list,
        employee_data=employee_data,
        ca_pop_place=ca_pop_place,
        pge_ng=pge_ng,
        socal=socal,
        sdge_raw=sdge_raw,
        nrel_city_profiles_xlsx=paths.nrel_city_profiles_xlsx,
        sector="Residential",
        county_data=ng_res_cec,
    )

    # Commercial places (pass county data for extrapolation)
    ng_com_place = build_ng_place_series(
        ca_places_list=ca_places_list,
        employee_data=employee_data,
        ca_pop_place=ca_pop_place,
        pge_ng=pge_ng,
        socal=socal,
        sdge_raw=sdge_raw,
        nrel_city_profiles_xlsx=paths.nrel_city_profiles_xlsx,
        sector="Commercial",
        county_data=ng_com_cec,
    )

    # Match R: rbind(cec, place_estimated) and compute percentiles for places
    ng_res_format = pd.concat([ng_res_cec, ng_res_place], ignore_index=True)
    ng_com_format = pd.concat([ng_com_cec, ng_com_place], ignore_index=True)
    
    # Create state-level aggregations
    # Residential: sum counties and calculate user_average
    if len(ng_res_cec) > 0:
        state_res = ng_res_cec.groupby(['year', 'sector']).agg({
            'total_therms': 'sum',
            'population': 'sum'
        }).reset_index()
        state_res['geofips'] = '6'
        state_res['location_name'] = 'California'
        state_res['geography_type'] = 'state'
        state_res['county'] = 'California'
        state_res['data_source'] = 'CEC'
        state_res['measurement'] = 'observed'
        state_res['method_note'] = 'NA'
        # Calculate user_average for state
        state_res['user_average'] = np.where(
            (state_res['total_therms'].notna()) & 
            (state_res['population'].notna()) & 
            (state_res['population'] > 0),
            state_res['total_therms'] / state_res['population'],
            np.nan
        )
        ng_res_format = pd.concat([ng_res_format, state_res], ignore_index=True)
    
    # Commercial: sum counties and calculate user_average
    if len(ng_com_cec) > 0:
        state_com = ng_com_cec.groupby(['year', 'sector']).agg({
            'total_therms': 'sum',
            'total_worker': 'sum'
        }).reset_index()
        state_com['geofips'] = '6'
        state_com['location_name'] = 'California'
        state_com['geography_type'] = 'state'
        state_com['county'] = 'California'
        state_com['data_source'] = 'CEC'
        state_com['measurement'] = 'observed'
        state_com['method_note'] = 'NA'
        # Calculate user_average for state
        state_com['user_average'] = np.where(
            (state_com['total_therms'].notna()) & 
            (state_com['total_worker'].notna()) & 
            (state_com['total_worker'] > 0),
            state_com['total_therms'] / state_com['total_worker'],
            np.nan
        )
        ng_com_format = pd.concat([ng_com_format, state_com], ignore_index=True)

    _pk = ["geofips", "year", "sector", "geography_type"]
    ng_res_format = ng_res_format.copy()
    ng_com_format = ng_com_format.copy()
    ng_res_format["geofips"] = canonical_geofips_series(ng_res_format["geofips"])
    ng_com_format["geofips"] = canonical_geofips_series(ng_com_format["geofips"])
    ng_res_format = ng_res_format.drop_duplicates(_pk, keep="last")
    ng_com_format = ng_com_format.drop_duplicates(_pk, keep="last")

    if supabase:
        _upload_ng_format_tables_to_supabase(ng_res_format, ng_com_format)

    res_out = paths.out_dir / "db.ng_res_format.csv"
    com_out = paths.out_dir / "db.ng_com_format.csv"
    if write_csv:
        ng_res_format.to_csv(res_out, index=False)
        ng_com_format.to_csv(com_out, index=False)
        logging.info("Wrote: %s", res_out)
        logging.info("Wrote: %s", com_out)


# -----------------------------
# CLI
# -----------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Translate energy_ng_places.R to Python (natural gas).")
    p.add_argument("--config", type=str, default=None, help="Path to JSON config with input/output paths.")
    p.add_argument("--loglevel", type=str, default="INFO", help="Logging level (INFO, DEBUG, ...).")
    p.add_argument("--no-csv", action="store_true", help="Do not write db.ng_*_format.csv files.")
    p.add_argument("--no-supabase", action="store_true", help="Do not upsert ng_*_format tables to Supabase.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.loglevel)

    if args.config:
        paths = load_paths_from_json(Path(args.config))
    else:
        # -----------------------------
        # EDIT THESE PATHS
        # -----------------------------
        # This block is intentionally explicit so you can quickly point to your local folders.
        # If you prefer, create a JSON config and pass --config.
        # Google Drive base path
        base = Path.home() / "Library/CloudStorage/GoogleDrive-cmjones@berkeley.edu/Shared drives/climateplans/raw_data"
        
        paths = Paths(
            relationship_trct_place_20=base / "geographic_data/relationship_files/relationship_trct_place_20.csv",
            pge_ng_xlsx=base / "energy/IOUs/pge_2023_2024_rn1609341524.xlsx",
            pge_ng_xlsx_historical=base / "energy/IOUs/BERKLEY_rn2987026737_OUTPUT.xlsx",
            socalgas_xlsx=base / "energy/IOUs/SoCalGas_2021_2024_correct.xlsx",
            sdge_xlsx=base / "energy/IOUs/SDGE_ELEC_GAS_CONSM_APR2021_THRU_DEC2023.xlsx",
            sdge_sheet_name_gas="GAS",
            nrel_city_profiles_xlsx=base / "energy/NREL/NREL 2016 Energy and Transportation Profiles by City.xlsx",
            cec_gas_county_res_csv=base / "energy/CEC/gas_county_res_cec.csv",
            cec_gas_county_com_csv=base / "energy/CEC/gas_county_com_cec.csv",
            out_dir=Path(__file__).parent / "data/energy_output",
        )

    run(paths, write_csv=not args.no_csv, supabase=not args.no_supabase)


if __name__ == "__main__":
    main()
