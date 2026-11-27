#!/usr/bin/env python3
"""
Electricity & natural gas consumption in California Cities (2005–2024)
Ported from: energy_elec_places.R (Kaihui Song, latest update: June 2025)

Outline 
- Build CA county/place crosswalk
- Load IOU/POU electricity data (PG&E, SCE, SDG&E, eGrid/PCL/NREL)
- Optional: EIA-861 utility 11208 (LADWP) for City of Los Angeles res/com (Paths.eia861_data_dir)
- Harmonize names, aggregate, format
- Interpolate missing years within each place/sector where possible
- Extrapolate remaining missing values using a simple per-capita (residential) or
  per-worker (commercial) mean-ratio model
- Repeat similar workflow for natural gas (PG&E, SoCalGas + county CEC)

Notes
-----
1) You will need to edit PATHS below to match your local project layout.
2) This Python version focuses on producing the key "formatted" outputs:
   - elec_res_format (county + place)
   - elec_com_format (county + place)
   - ng_res_format (county + place)
   - ng_ious_com_format (county + place, if you write it out)
   Optional: upsert elec_* tables to Supabase (see _upload_elec_format_tables_to_supabase).
   Flags: --no-csv, --no-supabase (default: write CSV + upsert when env vars are set).

Dependencies
------------
pip install pandas numpy openpyxl
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from ladwp_eia861_consumption import merge_ladwp_eia861_into_other_elec
from sdge_2021_synthetic_energy import append_sdge_2021_synthetic_electricity_rows
from upsert_energy_tables import canonical_geofips_series, upsert_dataframe_to_supabase

# Import Supabase client for business_establishments
try:
    from supabase_config import get_supabase_client
    SUPABASE_AVAILABLE = True
except ImportError:
    SUPABASE_AVAILABLE = False
    print("Warning: supabase_config not available, will use CSV fallback")

path = "climateplans/raw_data"
# ----------------------------
# Configuration
# ----------------------------

@dataclass(frozen=True)
class Paths:
    # Crosswalks / relationship files (using trct_place_20 because it has stplcname)
    relationship_trct_place_20: Path


    # IOU electricity
    pge_iou_xlsx: Path
    pge_iou_xlsx_historical: Path
    sce_annual_usage_xlsx: Path
    sdge_elec_gas_xlsx: Path

    # POU / other utilities
    other_cities_xlsx: Path
    db_egrid_utilities_xlsx: Path
    pcl_results_xlsx: Path
    nrel_city_profiles_xlsx: Path

    # CEC county totals
    elec_county_res_cec_csv: Path
    elec_county_com_cec_csv: Path
    gas_county_res_cec_csv: Path
    gas_county_com_cec_csv: Path

    # SoCalGas
    socalgas_city_xlsx: Path
    
    # Output directory
    out_dir: Path

    # EIA-861 Sales_Ult_Cust folder (LADWP utility 11208 → City of Los Angeles). Optional.
    eia861_data_dir: Optional[Path] = None


# ----------------------------
# Helpers
# ----------------------------

def _std_title(s: pd.Series) -> pd.Series:
    """R's str_to_title approximation."""
    return (
        s.astype(str)
         .str.strip()
         .str.lower()
         .str.title()
    )

def _squish(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

def _pad_geofips(s: pd.Series, width: int = 7) -> pd.Series:
    return s.astype(str).str.zfill(width)

def _safe_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def _replace_many(series: pd.Series, mapping: dict) -> pd.Series:
    return series.replace(mapping)

def linear_interpolate_group(df: pd.DataFrame, group_cols: list[str], xcol: str, ycol: str) -> pd.DataFrame:
    """
    Linear interpolation on ycol within each group, sorted by xcol.
    Adds:
      - ycol_new
      - measurement (observed/estimated)
      - method_note ("Interpolation" for estimated values)
    """
    df = df.copy()
    df = df.sort_values(group_cols + [xcol])

    def _interp(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values(xcol).copy()
        # need at least 2 points to interpolate; otherwise keep as-is
        non_na = g[ycol].notna().sum()
        if non_na >= 2:
            g[f"{ycol}_new"] = g[ycol].interpolate(method="linear", limit_direction="both")
        else:
            # if only 0/1 point, interpolate will fill via ffill/bfill when limit_direction=both
            # mimic the R code's "singleyear" branch: still use interpolation but flag only missing as estimated
            g[f"{ycol}_new"] = g[ycol].interpolate(method="linear", limit_direction="both")
        g["measurement"] = np.where(g[ycol].isna(), "estimated", "observed")
        g["method_note"] = np.where(g[ycol].isna(), "Interpolation", g.get("method_note", np.nan))
        return g

    return df.groupby(group_cols, dropna=False, as_index=False).apply(_interp).reset_index(drop=True)

def extrapolate_by_mean_ratio(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    denom_col: str,
    measurement_col: str = "measurement",
    method_note_col: str = "method_note",
    extrap_note: str = "extrapolation",
) -> pd.DataFrame:
    """
    For each group (e.g., geofips), compute mean(value/denom) over available years,
    and fill missing value with denom*mean_ratio.
    """
    out = df.copy()

    def _extrap(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()
        ratio = np.where(g[value_col].notna() & g[denom_col].notna() & (g[denom_col] != 0),
                         g[value_col] / g[denom_col],
                         np.nan)
        mean_ratio = np.nanmean(ratio)
        to_fill = g[value_col].isna() & g[denom_col].notna() & np.isfinite(mean_ratio)
        g.loc[to_fill, value_col] = g.loc[to_fill, denom_col] * mean_ratio
        # mark as estimated where we filled
        if measurement_col in g.columns:
            g.loc[to_fill, measurement_col] = "estimated"
        else:
            g[measurement_col] = np.where(to_fill, "estimated", "observed")
        if method_note_col in g.columns:
            g.loc[to_fill, method_note_col] = extrap_note
        else:
            g[method_note_col] = np.where(to_fill, extrap_note, np.nan)
        return g

    return out.groupby(group_col, dropna=False, as_index=False).apply(_extrap).reset_index(drop=True)


# ----------------------------
# Load + prep crosswalks
# ----------------------------

def load_ca_places_and_counties(paths: Paths) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rel = pd.read_csv(paths.relationship_trct_place_20)
    # ca_places_list
    ca_places = (
        rel.loc[:, ["cty", "ctyname", "stplc", "stplcname"]]
           .drop_duplicates()
           .assign(
               ctyname=lambda d: d["ctyname"].astype(str).str[:-11],
               place_type=lambda d: d["stplcname"].astype(str).str[-8:-4],
               stplcname=lambda d: d["stplcname"].astype(str).str[:-9],
           )
    )
    ca_places = ca_places.loc[ca_places["place_type"].isin(["city", "town"]), ["cty", "ctyname", "stplc", "stplcname"]]
    ca_places["stplc"] = _pad_geofips(ca_places["stplc"], 7)

    # ca_county_list
    ca_counties = (
        rel.loc[:, ["cty", "ctyname"]]
           .drop_duplicates()
           .assign(ctyname=lambda d: d["ctyname"].astype(str).str[:-11])
    )
    ca_counties["cty"] = _pad_geofips(ca_counties["cty"], 5)  # counties often 5-digit fips; keep as string
    return ca_places, ca_counties


# ----------------------------
# Employment + population
# ----------------------------

def load_employee_data(paths: Paths) -> pd.DataFrame:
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

def load_place_population(paths: Paths, ca_places: pd.DataFrame) -> pd.DataFrame:
    """
    Load population data from Supabase population table.
    Returns place-level population data for years 2005-2024.
    Falls back to Excel if Supabase is not available.
    """
    if SUPABASE_AVAILABLE:
        try:
            import logging
            logging.info("📊 Loading population data from Supabase population table...")
            supabase = get_supabase_client()
            
            all_data = []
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
                    
                all_data.extend(response.data)
                offset += page_size
                
                if len(response.data) < page_size:
                    break
            
            if not all_data:
                raise ValueError("No data returned from Supabase population table")
            
            pop_data = pd.DataFrame(all_data)
            print(f"   Fetched {len(pop_data)} rows from Supabase")
            
            # Convert population to numeric
            pop_data["population"] = pd.to_numeric(pop_data["population"], errors="coerce").fillna(0)
            pop_data["year"] = pd.to_numeric(pop_data["year"], errors="coerce")
            
            # Convert geofips to string and pad to 7 digits
            # Handle both integer and string geofips from Supabase
            # Convert to string first, then pad to 7 digits (don't strip - just pad)
            pop_data["geofips"] = pop_data["geofips"].astype(str).str.zfill(7)
            
            # Name fixes to match ca_places
            pop_data["location_name"] = _replace_many(
                pop_data["location_name"],
                {
                    "Ventura": "San Buenaventura (Ventura)",
                    "Paso Robles": "El Paso de Robles (Paso Robles)",
                    "Angels Camp": "Angels",
                }
            )
            pop_data.loc[pop_data["geofips"] == "06039003", "location_name"] = "La Cañada Flintridge"
            
            # Special geofips mappings for cities with mismatches between population and energy files
            # These cities have different geofips in population vs energy files
            geofips_mapping = {
                "0630987": "0630994",  # Greenfield: pop=0630987, energy=0630994
                "0641922": "0641936",  # Live Oak: pop=0641922, energy=0641936
                "0649651": "0649670",  # Mountain View: pop=0649651, energy=0649670
            }
            
            # Apply geofips mapping for specific cities
            for pop_geofips, energy_geofips in geofips_mapping.items():
                # Find the city name for this population geofips
                city_rows = pop_data[pop_data["geofips"] == pop_geofips]
                if len(city_rows) > 0:
                    city_name = city_rows["location_name"].iloc[0]
                    # Update geofips to match energy file
                    pop_data.loc[pop_data["geofips"] == pop_geofips, "geofips"] = energy_geofips
                    print(f"   Mapped {city_name}: population geofips {pop_geofips} -> energy geofips {energy_geofips}")
            
            # Filter out Eastvale and Jurupa Valley (as in original R script)
            pop_data = pop_data[~pop_data["location_name"].isin(["Eastvale", "Jurupa Valley"])].copy()
            
            # Interpolate/extrapolate place population to cover 2005-2024
            if len(pop_data) > 0:
                place_list = pop_data[["geofips", "location_name", "county"]].drop_duplicates()
                extended_place_data = []
                
                for _, place in place_list.iterrows():
                    place_data = pop_data[
                        (pop_data["geofips"] == place["geofips"]) &
                        (pop_data["location_name"] == place["location_name"])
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
                    pop_data = pd.concat(extended_place_data, ignore_index=True)
                    print(f"   Extended place population to {len(pop_data)} records covering years 2005-2024")
            
            # Return in expected format
            result = pop_data.loc[:, ["geofips", "location_name", "county", "year", "population"]].copy()
            
            return result
            
        except Exception as e:
            raise ValueError(f"Could not load population from Supabase: {e}. Supabase is required for this script.")
    df = df.rename(columns={"COUNTY/CITY": "Place"})
    # drop various non-city rows
    mask = (
        ~df["Place"].astype(str).str.contains("County", na=False) &
        ~df["Place"].astype(str).str.contains("Incorporated", na=False) &
        ~df["Place"].astype(str).str.contains("Total", na=False)
    )
    df = df.loc[mask].copy()
    df = df.loc[~df["Place"].isin(["Eastvale", "Jurupa Valley"])].copy()

    # standardize place names
    df["Place"] = _replace_many(
        df["Place"],
        {
            "San Buenaventura": "San Buenaventura (Ventura)",
            "El Paso De Robles": "El Paso de Robles (Paso Robles)",
            "La Canada Flintridge": "La Cañada Flintridge",
            "Carmel-By-The-Sea": "Carmel-by-the-Sea",
            "Amador": "Amador City",
            "Angels City": "Angels",
        }
    )

    # long -> wide -> add 2005-2009 as NA -> long again
    year_cols = [c for c in df.columns if str(c).isdigit()]
    long = df.melt(id_vars=[c for c in df.columns if c not in year_cols], value_vars=year_cols,
                   var_name="year", value_name="population")
    long["year"] = pd.to_numeric(long["year"], errors="coerce")

    # Add 2005-2009 for each row group
    add_years = pd.DataFrame({"year": np.arange(2005, 2010)})
    if "County" not in long.columns:
        raise ValueError("Expected a 'County' column in CA_pop_place.xlsx (as in your R workflow).")
    keys = long[["County", "Place"]].drop_duplicates()
    panel = keys.merge(add_years, how="cross")
    long2 = pd.concat([long, panel.assign(population=np.nan)], ignore_index=True)

    # interpolate within each place
    long2 = long2.sort_values(["County", "Place", "year"])
    long2["population"] = (
        long2.groupby(["County", "Place"], dropna=False)["population"]
        .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
    )

    # attach geofips
    ca_places_key = ca_places.rename(columns={"stplc": "geofips"})
    out = (
        long2.merge(ca_places_key.loc[:, ["geofips", "stplcname"]], left_on="Place", right_on="stplcname", how="left")
             .rename(columns={"Place": "location_name", "County": "county"})
             .loc[:, ["geofips", "location_name", "county", "year", "population"]]
    )
    out["geofips"] = _pad_geofips(out["geofips"], 7)
    return out



# ----------------------------
# IOU Electricity: read + harmonize
# ----------------------------

def load_pge_iou(paths: Paths) -> pd.DataFrame:
    # PG&E workbook used for both electricity (SVC_TYP == "E") and gas (SVC_TYP == "G")
    def _read_pge(path: Path) -> pd.DataFrame:
        df = pd.read_excel(path)
        if "USAGE_YEAR" in df.columns and "YEAR" not in df.columns:
            df = df.rename(columns={"USAGE_YEAR": "YEAR"})
        return df

    # Combine historical (2005-2022) with 2023-2024 updates
    df = pd.concat(
        [_read_pge(paths.pge_iou_xlsx_historical), _read_pge(paths.pge_iou_xlsx)],
        ignore_index=True
    )
    numeric_cols = [c for c in df.columns if c in ["USERYEARS", "USAGE", "USAGE_AVERAGE"]]
    df = _safe_numeric(df, numeric_cols)

    df = df.assign(
        County=_std_title(df["TOT_COUNTY"]),
        City=_std_title(df["TOT_CITY"]),
    ).drop(columns=["TOT_COUNTY", "TOT_CITY"], errors="ignore")

    # drop "Uninc"
    df = df.loc[~df["City"].astype(str).str.contains("Uninc", na=False)].copy()

    df["City"] = _replace_many(
        df["City"],
        {
            "Suisun": "Suisun City",
            "Carmel": "Carmel-by-the-Sea",
            "Paso Robles": "El Paso de Robles (Paso Robles)",
            "Saint Helena": "St. Helena",
            "Mcfarland": "McFarland",
        }
    )
    return df

def load_sce(paths: Paths) -> pd.DataFrame:
    df = pd.read_excel(paths.sce_annual_usage_xlsx, skiprows=4)
    # split out comma-suffixed pieces
    if "County" in df.columns:
        df["County"] = df["County"].astype(str).str.split(",", n=1).str[0]
    df["County"] = _std_title(df["County"])
    if "City" in df.columns:
        df["City"] = df["City"].astype(str).str.split(",", n=1).str[0]
    df["City"] = _std_title(df["City"])
    df = df.loc[df["City"] != "Unincorporated City"].copy()

    df["City"] = _replace_many(
        df["City"],
        {
            "Ventura": "San Buenaventura (Ventura)",
            "La Canada": "La Cañada Flintridge",
            "Palos Verdes Ests": "Palos Verdes Estates",
            "Twenty Nine Palms": "Twentynine Palms",
            "Mcfarland": "McFarland",
        }
    )
    return df

def load_sdge_elec(paths: Paths, ca_places: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_excel(paths.sdge_elec_gas_xlsx, sheet_name="ELEC")
    df = df.assign(
        county=_std_title(df["COUNTY"]),
        location_name=_std_title(df["CITY"]),
    )
    # join to places list
    out = df.merge(
        ca_places.rename(columns={"ctyname": "county", "stplcname": "location_name"}),
        on=["county", "location_name"],
        how="left"
    )
    out = out.loc[out["stplc"].notna()].copy()
    out["stplc"] = _pad_geofips(out["stplc"], 7)
    return out


# ----------------------------
# Other utilities (eGrid/PCL/NREL)
# ----------------------------

def load_other_utility_tables(paths: Paths) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    other = pd.read_excel(paths.other_cities_xlsx, sheet_name=None)

    egrid_cities = other["eGrid"].copy()
    egrid_cities = egrid_cities.loc[egrid_cities["stplcname"].notna()].copy()
    egrid_cities["utility_name"] = _squish(egrid_cities["utility_name"])
    egrid_cities["stplcname"] = _squish(egrid_cities["stplcname"])
    egrid_cities = egrid_cities.loc[egrid_cities["get_data"] == "Y"].copy()
    egrid_cities["stplc"] = _pad_geofips(egrid_cities["stplc"], 7)

    pcl_cities = other["PCL"].copy()
    pcl_cities["utility_name"] = _squish(pcl_cities["utility_name"])

    nrel_cities = other["NREL"].copy()
    nrel_cities["utility_name"] = _squish(nrel_cities["utility_name"])

    return egrid_cities, pcl_cities, nrel_cities

def build_pcl_egrid_nrel_electricity(
    paths: Paths,
    ca_places: pd.DataFrame,
    egrid_cities: pd.DataFrame,
    pcl_cities: pd.DataFrame,
) -> pd.DataFrame:
    # eGRID utilities
    # File structure: row 0 is empty, row 1 has column headers, row 2+ has data
    # Read column names from row 1, then read data starting from row 2
    temp_df = pd.read_excel(paths.db_egrid_utilities_xlsx, sheet_name="Utilities_data", nrows=2)
    col_names = temp_df.iloc[1].values  # Get column names from row 1
    # Clean column names: replace spaces with underscores, convert to lowercase
    col_names_clean = []
    for name in col_names:
        if pd.isna(name):
            col_names_clean.append(f"Unnamed_{len(col_names_clean)}")
        else:
            clean_name = str(name).strip().replace(" ", "_").lower()
            col_names_clean.append(clean_name)
    
    # Now read the actual data starting from row 2 with cleaned column names
    db_egrid = pd.read_excel(paths.db_egrid_utilities_xlsx, sheet_name="Utilities_data", skiprows=2, names=col_names_clean)
    
    # Rename to match expected column names (capitalize Subregion_name for consistency with script)
    db_egrid = db_egrid.rename(columns={
        "subregion_name": "Subregion_name",
        "net_generation": "net_generation",  # Keep lowercase for consistency
        "utility_name": "utility_name"  # Keep lowercase for consistency
    })
    
    # Filter for WECC California
    db_egrid = db_egrid.loc[db_egrid["Subregion_name"] == "WECC California"].copy()
    
    db_egrid["utility_name"] = db_egrid["utility_name"].astype(str).str.replace(r"\s*-?\s*\(CA\)$", "", regex=True)
    db_egrid["utility_name"] = _replace_many(
        db_egrid["utility_name"],
        {
            "City of Burbank Water and Power": "City of Burbank",
            "City of Corona DWP": "City of Corona",
            "Los Angeles Department of Water & Power": "Los Angeles City of",
            "City & County of San Francisco": "San Francisco City & County of",
        }
    )
    db_egrid_tomerge = db_egrid.loc[db_egrid["utility_name"].isin(egrid_cities["utility_name"])].copy()
    egrid_cities_new = egrid_cities.merge(
        db_egrid_tomerge.loc[:, ["year", "utility_name", "net_generation"]],
        on="utility_name",
        how="left"
    )
    egrid_cities_new = egrid_cities_new.rename(columns={"net_generation": "total_kwh"}).copy()

    # PCL
    db_pcl = pd.read_excel(paths.pcl_results_xlsx, sheet_name="PCL_Data")
    db_pcl["retail_suppliers"] = _squish(db_pcl["retail_suppliers"])
    db_pcl["retail_suppliers"] = db_pcl["retail_suppliers"].replace(
        {"Biggs Municipal Utilities": "City of Biggs", "City Of Biggs": "City of Biggs"}
    )
    db_pcl = db_pcl.loc[db_pcl["retail_suppliers"].isin(pcl_cities["utility_name"])].copy()
    db_pcl["megawatt_hours"] = pd.to_numeric(db_pcl["megawatt_hours"], errors="coerce")
    db_pcl["total_kwh"] = db_pcl["megawatt_hours"] * 1000.0

    pcl_cities_new = pcl_cities.merge(
        db_pcl.loc[:, ["year", "retail_suppliers", "total_kwh"]].rename(columns={"retail_suppliers": "utility_name"}),
        on="utility_name",
        how="left"
    )
    pcl_cities_new = pcl_cities_new.loc[pcl_cities_new["total_kwh"].notna()].copy()

    # NREL (2016 only)
    nrel = pd.read_excel(paths.nrel_city_profiles_xlsx)
    nrel["city_state_name"] = _squish(nrel["city_state_name"])
    nrel = nrel.loc[nrel["state_abbr"] == "CA"].copy()
    
    # Convert city_id to geofips (7-digit padded)
    nrel["geofips"] = _pad_geofips(nrel["city_id"], 7)
    
    # Clean city name: remove ", CA" suffix (keep " city" or " town" for now)
    nrel["city_state_name"] = nrel["city_state_name"].astype(str).str.replace(r",\s*CA$", "", regex=True).str.replace(r"\s+CA$", "", regex=True)
    
    nrel = nrel.assign(
        res_elec_kwh=pd.to_numeric(nrel["Residential Electricity consumption (MWh)"], errors="coerce") * 1000.0,
        res_elec_users=pd.to_numeric(nrel["Residential Electricity utility customers"], errors="coerce"),
        com_elec_kwh=pd.to_numeric(nrel["Commercial Electricity consumption (MWh)"], errors="coerce") * 1000.0,
        com_elec_users=pd.to_numeric(nrel["Commercial Electricity utility customers"], errors="coerce"),
        year=2016,
    ).loc[:, ["geofips", "city_state_name", "year", "res_elec_kwh", "res_elec_users", "com_elec_kwh", "com_elec_users"]]

    # Melt to Residential/Commercial rows
    nrel_long = nrel.melt(id_vars=["geofips", "city_state_name", "year"],
                          value_vars=["res_elec_kwh", "res_elec_users", "com_elec_kwh", "com_elec_users"],
                          var_name="var", value_name="value")
    nrel_long["sector"] = np.where(nrel_long["var"].str.startswith("res"), "Residential", "Commercial")
    nrel_long["variable"] = np.where(nrel_long["var"].str.contains("kwh"), "total_kwh", "users")
    nrel_wide = (
        nrel_long.pivot_table(index=["geofips", "city_state_name", "year", "sector"], columns="variable", values="value", aggfunc="first")
                 .reset_index()
                 .rename(columns={"city_state_name": "location_name"})
    )
    
    # Match by geofips first (NREL has city_id which maps to geofips)
    # This is more reliable than name matching since names can vary
    ca_places_renamed = ca_places.rename(columns={"stplc": "geofips", "stplcname": "location_name"})
    ca_places_renamed["geofips"] = _pad_geofips(ca_places_renamed["geofips"], 7)
    
    nrel_wide = nrel_wide.merge(
        ca_places_renamed[["geofips", "location_name", "ctyname"]],
        on="geofips",
        how="left"
    )
    
    # Use location_name from ca_places if available, otherwise keep NREL name
    nrel_wide["location_name"] = nrel_wide["location_name_y"].fillna(nrel_wide["location_name_x"])
    nrel_wide = nrel_wide.drop(columns=["location_name_x", "location_name_y"], errors="ignore")
    
    # Filter to only rows that matched (have ctyname from ca_places)
    nrel_wide = nrel_wide[nrel_wide["ctyname"].notna()].copy()
    
    nrel_wide = (
        nrel_wide.assign(
            geography_type="city",
            user_average=np.nan,
            measurement="observed",
            data_source="NREL",
            method_note="modeled by NREL",
        )
        .loc[:, ["geofips", "location_name", "geography_type", "ctyname", "year", "sector", "total_kwh", "user_average", "data_source", "measurement", "method_note"]]
        .rename(columns={"ctyname": "county"})
    )

    # Build PCL+eGRID and split into res/com using NREL ratio where available
    # Compute ratio from NREL for the cities that are PCL/eGRID utilities
    ratio = nrel.assign(res_ratio=lambda d: d["res_elec_kwh"] / (d["res_elec_kwh"] + d["com_elec_kwh"]))
    ratio = ratio.loc[:, ["city_state_name", "res_ratio"]].rename(columns={"city_state_name": "stplcname"})

    pcl_egrid = pd.concat([pcl_cities_new, egrid_cities_new], ignore_index=True).copy()
    pcl_egrid = pcl_egrid.merge(ratio, on="stplcname", how="left")
    # Rename total_kwh temporarily to avoid conflict in melt
    pcl_egrid = pcl_egrid.rename(columns={"total_kwh": "total_kwh_orig"})
    pcl_egrid["res_elec"] = pcl_egrid["total_kwh_orig"] * pcl_egrid["res_ratio"]
    pcl_egrid["com_elec"] = pcl_egrid["total_kwh_orig"] * (1 - pcl_egrid["res_ratio"])
    long = pcl_egrid.melt(
        id_vars=["cty", "ctyname", "stplc", "stplcname", "year", "data_source"],
        value_vars=["res_elec", "com_elec"],
        var_name="sector",
        value_name="total_kwh",
    )
    long["sector"] = np.where(long["sector"].str.startswith("res"), "Residential", "Commercial")
    other_out = (
        long.assign(
            geofips=lambda d: _pad_geofips(d["stplc"], 7),
            location_name=lambda d: d["stplcname"],
            county=lambda d: d["ctyname"],
            geography_type="city",
            user_average=np.nan,
            measurement="observed",
            method_note=np.nan,
        )
        .loc[:, ["geofips", "location_name", "geography_type", "county", "year", "sector", "total_kwh", "user_average", "data_source", "measurement", "method_note"]]
    )

    return pd.concat([other_out, nrel_wide], ignore_index=True)


def build_nrel_natural_gas(
    paths: Paths,
    ca_places: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build city-level NREL natural gas rows (2016 only) for Residential/Commercial.
    Used as fallback for cities with no observed IOU gas years.
    """
    nrel = pd.read_excel(paths.nrel_city_profiles_xlsx)
    nrel["city_state_name"] = _squish(nrel["city_state_name"])
    nrel = nrel.loc[nrel["state_abbr"] == "CA"].copy()
    nrel["year"] = 2016
    nrel["geofips"] = _pad_geofips(nrel["city_id"], 7)
    nrel["city_state_name"] = (
        nrel["city_state_name"]
        .astype(str)
        .str.replace(r",\s*CA$", "", regex=True)
        .str.replace(r"\s+CA$", "", regex=True)
    )

    # Convert Mcf to therms (approx): 1 Mcf ~= 10.37 therms.
    MCF_TO_THERMS = 10.37
    nrel = nrel.assign(
        res_ng_therms=pd.to_numeric(nrel["Residential Natural Gas consumption (Mcf)"], errors="coerce") * MCF_TO_THERMS,
        com_ng_therms=pd.to_numeric(nrel["Commercial Natural Gas consumption (Mcf)"], errors="coerce") * MCF_TO_THERMS,
    )

    nrel_long = nrel.melt(
        id_vars=["geofips", "city_state_name", "year"],
        value_vars=["res_ng_therms", "com_ng_therms"],
        var_name="var",
        value_name="total_therms",
    )
    nrel_long["sector"] = np.where(nrel_long["var"].str.startswith("res"), "Residential", "Commercial")
    nrel_long = nrel_long.drop(columns=["var"], errors="ignore")

    # Match county/location using geofips-to-place crosswalk.
    place_geo = (
        ca_places.loc[:, ["stplc", "stplcname", "ctyname"]]
        .assign(geofips=lambda d: _pad_geofips(d["stplc"], 7))
        .rename(columns={"stplcname": "location_name", "ctyname": "county"})
    )
    nrel_ng = nrel_long.merge(place_geo.loc[:, ["geofips", "location_name", "county"]], on="geofips", how="left")
    nrel_ng["location_name"] = nrel_ng["location_name"].fillna(nrel_ng["city_state_name"])

    nrel_ng = (
        nrel_ng.assign(
            geography_type="city",
            data_source="NREL",
            measurement="observed",
            method_note="modeled by NREL",
        )
        .loc[
            :,
            [
                "geofips",
                "location_name",
                "geography_type",
                "county",
                "year",
                "sector",
                "total_therms",
                "data_source",
                "measurement",
                "method_note",
            ],
        ]
    )
    return nrel_ng[nrel_ng["total_therms"].notna()].copy()


# ----------------------------
# Core build: electricity (res/com)
# ----------------------------

def build_iou_electricity_place(
    pge: pd.DataFrame,
    sce: pd.DataFrame,
    sdge_elec: pd.DataFrame,
    ca_places: pd.DataFrame,
    sector_code: str,
    sector_name: str,
) -> pd.DataFrame:
    """
    Build place-level IOU electricity for one sector (RES/COM).
    Returns standardized columns:
      geofips, location_name, geography_type, county, year, sector, total_kwh, user_average, data_source, measurement, method_note
    """
    # PG&E
    pge_part = (
        pge.loc[(pge["SVC_TYP"] == "E") & (pge["SECTOR"] == sector_code) & (pge["USERYEARS"] > 0)].copy()
    )
    for col in ["USAGE", "USAGE_AVERAGE"]:
        pge_part[col] = pd.to_numeric(pge_part[col], errors="coerce").fillna(0.0)
    pge_part = pge_part.merge(ca_places.rename(columns={"stplcname": "City"}), on="City", how="left")
    pge_part = pge_part.loc[pge_part["USAGE"] > 0].copy()
    pge_part = pge_part.assign(
        geography_type="city",
        sector=sector_name,
        data_source="PG&E",
        measurement="observed",
        method_note=np.nan,
        geofips=lambda d: _pad_geofips(d["stplc"], 7),
        location_name=lambda d: d["City"],
        county=lambda d: d["County"],
        year=lambda d: pd.to_numeric(d["YEAR"], errors="coerce"),
        total_kwh=lambda d: d["USAGE"],
        user_average=lambda d: d["USAGE_AVERAGE"],
    ).loc[:, ["geofips", "location_name", "geography_type", "county", "year", "sector", "total_kwh", "user_average", "data_source", "measurement", "method_note"]]

    # SCE: aggregate first
    numeric_cols = sce.select_dtypes(include=[np.number]).columns.tolist()
    agg_dict = {c: "sum" for c in numeric_cols}
    sce_agg = (
        sce.groupby(["City", "County", "Year", "Sector"], as_index=False)
           .agg(agg_dict)
    )
    sce_part = sce_agg.loc[sce_agg["Sector"] == sector_name].copy()
    sce_part = sce_part.loc[sce_part["City"].isin(set(ca_places["stplcname"]))].copy()
    sce_part = sce_part.merge(ca_places.loc[:, ["stplc", "stplcname"]].rename(columns={"stplcname": "City"}), on="City", how="left")
    sce_part = sce_part.loc[pd.to_numeric(sce_part["Total kwh"], errors="coerce") > 0].copy()
    sce_part = sce_part.assign(
        geography_type="city",
        data_source="SCE",
        measurement="observed",
        method_note=np.nan,
        geofips=lambda d: _pad_geofips(d["stplc"], 7),
        location_name=lambda d: d["City"],
        county=lambda d: d["County"],
        year=lambda d: pd.to_numeric(d["Year"], errors="coerce"),
        sector=lambda d: d["Sector"],
        total_kwh=lambda d: pd.to_numeric(d["Total kwh"], errors="coerce"),
        user_average=lambda d: pd.to_numeric(d.get("Avg kwh", np.nan), errors="coerce"),
    ).loc[:, ["geofips", "location_name", "geography_type", "county", "year", "sector", "total_kwh", "user_average", "data_source", "measurement", "method_note"]]

    sd = sdge_elec.copy()
    # approximate "user" as USAGE/USAGE_AVG then compute weighted average
    sd["USAGE"] = pd.to_numeric(sd["USAGE"], errors="coerce")
    sd["USAGE_AVG"] = pd.to_numeric(sd["USAGE_AVG"], errors="coerce")
    sd["user"] = sd["USAGE"] / sd["USAGE_AVG"]
    sd = (
        sd.groupby(["stplc", "location_name", "county", "SECTOR", "YEAR"], as_index=False)
          .agg(total_kwh=("USAGE", "sum"), user_sum=("user", "sum"))
    )
    sd["user_average"] = sd["total_kwh"] / sd["user_sum"]
    sd = sd.assign(
        geography_type="city",
        data_source="SDGE",
        measurement="observed",
        method_note=np.nan,
        geofips=lambda d: _pad_geofips(d["stplc"], 7),
        year=lambda d: pd.to_numeric(d["YEAR"], errors="coerce"),
    )
    sd = sd.loc[sd["total_kwh"] > 0].copy()
    sd = sd.loc[sd["SECTOR"] == sector_code].copy()
    sd["sector"] = sector_name
    sd_part = sd.loc[:, ["geofips", "location_name", "geography_type", "county", "year", "sector", "total_kwh", "user_average", "data_source", "measurement", "method_note"]]
    # SDG&E extract is APR 2021 – Dec 2023: 2021 city totals are partial calendar years and must
    # not be treated as observed training data (downstream interpolation / extrapolation fills the gap).
    _sd_y = pd.to_numeric(sd_part["year"], errors="coerce")
    n_sdge_2021 = int((_sd_y == 2021).sum())
    sd_part = sd_part.loc[_sd_y != 2021].copy()
    if n_sdge_2021:
        print(f"   Dropped {n_sdge_2021} SDGE electricity rows for year 2021 (partial calendar year).")

    return pd.concat([pge_part, sce_part, sd_part], ignore_index=True)


def build_place_electricity_with_estimation(
    observed: pd.DataFrame,
    ca_places: pd.DataFrame,
    years: range,
    denom: pd.DataFrame,
    denom_col: str,
    county_data: pd.DataFrame = None,
    geography_level: str = "city",
) -> pd.DataFrame:
    """
    - Interpolate within min/max observed years per place
    - Build full 2005–2024 panel
    - Extrapolate remaining missing using elasticity-based method (or constant user_average as fallback)
    """
    # Load elasticity data for elasticity-based extrapolation
    elasticity_data = {}
    try:
        elasticity_res_path = Path(__file__).parent.parent / "data" / "energy_output" / "elec_res_elasticity.csv"
        elasticity_com_path = Path(__file__).parent.parent / "data" / "energy_output" / "elec_com_elasticity.csv"
        if elasticity_res_path.exists():
            elasticity_res = pd.read_csv(elasticity_res_path)
            elasticity_data["elec_res"] = elasticity_res.set_index("geofips")["elasticity"].to_dict() if len(elasticity_res) > 0 else {}
        else:
            elasticity_data["elec_res"] = {}
        if elasticity_com_path.exists():
            elasticity_com = pd.read_csv(elasticity_com_path)
            elasticity_data["elec_com"] = elasticity_com.set_index("geofips")["elasticity"].to_dict() if len(elasticity_com) > 0 else {}
        else:
            elasticity_data["elec_com"] = {}
    except Exception as e:
        print(f"   Warning: Could not load elasticity data: {e}")
        elasticity_data = {"elec_res": {}, "elec_com": {}}
    
    obs = observed.copy()
    obs["year"] = pd.to_numeric(obs["year"], errors="coerce").astype("Int64")
    obs["location_name"] = _squish(obs["location_name"])
    obs["geography_type"] = (
        obs["geography_type"]
        .str.lower()
        .replace({"place": "city"})
    )

    # Calculate user_average as total_kwh / denom_col for observed data
    # Merge with denom data (population or total_worker) to calculate per-capita/per-worker averages
    if denom_col not in obs.columns:
        # Ensure geofips are in the same format (7-digit strings) for merging
        denom_merge = denom.copy()
        denom_merge["geofips"] = denom_merge["geofips"].astype(str).str.zfill(7)
        obs["geofips"] = obs["geofips"].astype(str).str.zfill(7)
        obs = obs.merge(denom_merge.loc[:, ["geofips", "year", denom_col]], on=["geofips", "year"], how="left")
    
    # Calculate user_average as kwh per denom_col (per capita for residential, per worker for commercial)
    if denom_col in obs.columns:
        obs["user_average"] = np.where(
            (obs["total_kwh"].notna()) & (obs[denom_col].notna()) & (obs[denom_col] != 0),
            obs["total_kwh"] / obs[denom_col],
            obs.get("user_average", np.nan)  # Keep existing if calculation not possible
        )
    else:
        # If denom_col merge failed, set user_average to NaN
        obs["user_average"] = obs.get("user_average", np.nan)

    def _checkpoint(tag: str, dfx: pd.DataFrame) -> None:
        try:
            dup = dfx.groupby(["geofips", "year"]).size().value_counts().head(3)
            print(f"[CHECKPOINT] {tag}: shape={dfx.shape}")
            print(f"[CHECKPOINT] {tag}: geofips-year multiplicity top3=\n{dup}")
        except Exception as e:
            print(f"[CHECKPOINT] {tag}: unable to compute duplicate summary: {e}")

    # Build within-range full years per place (min..max)
    span = (
        obs.groupby(["location_name", "sector", "geography_type"], as_index=False)
           .agg(min_year=("year", "min"), max_year=("year", "max"))
    )
    rows = []
    for _, r in span.iterrows():
        for y in range(int(r["min_year"]), int(r["max_year"]) + 1):
            rows.append({"location_name": r["location_name"], "sector": r["sector"], "geography_type": r["geography_type"], "year": y})
    full = pd.DataFrame(rows)
    # join geofips/county
    full = full.merge(
        ca_places.loc[:, ["stplc", "stplcname", "ctyname"]].rename(columns={"stplc": "geofips", "stplcname": "location_name", "ctyname": "county"}),
        on="location_name",
        how="left"
    )
    full["geofips"] = _pad_geofips(full["geofips"], 7)
    # join observed values (keep denom_col for residential/commercial)
    # Only drop county, keep denom_col (population or total_worker)
    cols_to_drop = ["county"]
    obs_to_merge = obs.drop(columns=cols_to_drop, errors="ignore")
    # Ensure denom_col is in obs_to_merge (it should be from the merge earlier)
    full = full.merge(
        obs_to_merge,
        on=["geofips", "location_name", "geography_type", "year", "sector"],
        how="left"
    )
    # Ensure denom_col is in full after merge
    if denom_col not in full.columns:
        # Ensure geofips are in the same format (7-digit strings) for merging
        denom_merge = denom.copy()
        denom_merge["geofips"] = denom_merge["geofips"].astype(str).str.zfill(7)
        full["geofips"] = full["geofips"].astype(str).str.zfill(7)
        full = full.merge(denom_merge.loc[:, ["geofips", "year", denom_col]], on=["geofips", "year"], how="left")

    # interpolate within the span
    interp = linear_interpolate_group(
        full,
        group_cols=["location_name", "geofips", "sector"],
        xcol="year",
        ycol="total_kwh",
    )
    interp["total_kwh"] = interp["total_kwh_new"]
    interp = interp.drop(columns=["total_kwh_new"], errors="ignore")
    interp["geography_type"] = "city"
    # Guarantee one row per merge key before panel join (observed > interpolation > extrapolated)
    interp["_measurement_rank"] = interp["measurement"].map(
        {"observed": 0, "interpolated": 1, "extrapolated": 2}
    ).fillna(9)
    interp = (
        interp.sort_values(
            ["geofips", "year", "_measurement_rank", "total_kwh"],
            ascending=[True, True, True, False]
        )
        .drop_duplicates(
            subset=["geofips", "location_name", "geography_type", "year", "sector"],
            keep="first"
        )
        .drop(columns=["_measurement_rank"], errors="ignore")
    )

    # full panel year range by geography level
    if geography_level == "city":
        valid_years = range(2005, 2025)  # 2005–2024 inclusive
    else:
        valid_years = years  # keep 1990–2024 for county/state

    # full panel
    panel = pd.DataFrame({"geofips": _pad_geofips(ca_places["stplc"], 7).unique()})
    panel = panel.merge(pd.DataFrame({"year": list(valid_years)}), how="cross")
    _checkpoint("after panel creation", panel)
    panel = panel.merge(
        ca_places.loc[:, ["stplc", "stplcname", "ctyname"]].rename(columns={"stplc": "geofips", "stplcname": "location_name", "ctyname": "county"}),
        on="geofips",
        how="left"
    )
    _checkpoint("after merging ca_places", panel)

    # -------------------------------------------------------
    # Create deterministic county_geofips mapping
    # -------------------------------------------------------

    if county_data is not None:

        # Clean county_data geography
        county_lookup = county_data.copy()
        county_lookup["geography_type"] = county_lookup["geography_type"].str.lower()
        county_lookup = county_lookup[
            county_lookup["geography_type"] == "county"
        ].copy()

        # Standardize county naming
        county_lookup["location_name"] = (
            county_lookup["location_name"]
            .str.replace(r"\s*County$", "", regex=True)
            .str.strip()
        )

        # Build county name → geofips mapping
        county_lookup = county_lookup[["location_name", "geofips"]]
        county_lookup = county_lookup.rename(
            columns={"location_name": "county", "geofips": "county_geofips"}
        )
        # Keep deterministic one-to-one county -> county_geofips mapping
        county_lookup["county_geofips"] = county_lookup["county_geofips"].astype(str).str.zfill(7)
        county_lookup = county_lookup.drop_duplicates(subset=["county"], keep="first")

        # Standardize panel county naming
        panel["county"] = (
            panel["county"]
            .str.replace(r"\s*County$", "", regex=True)
            .str.strip()
        )

        # Merge county geofips onto city rows
        panel = panel.merge(
            county_lookup,
            on="county",
            how="left"
        )
    else:
        panel["county_geofips"] = np.nan
    panel = panel.assign(geography_type="city", sector=interp["sector"].iloc[0])
    
    # Merge denom (population or total_worker) into panel FIRST, before merging with interp
    # This ensures ALL places get denom_col, even if they don't have observed data
    # Ensure geofips are in the same format (7-digit strings) for merging
    denom_merge = denom.copy()
    denom_merge["geofips"] = denom_merge["geofips"].astype(str).str.zfill(7)
    panel["geofips"] = panel["geofips"].astype(str).str.zfill(7)
    panel = panel.merge(denom_merge.loc[:, ["geofips", "year", denom_col]], on=["geofips", "year"], how="left")
    _checkpoint("after merging denom into panel", panel)

    merged = panel.merge(
        interp.drop(columns=["county", denom_col], errors="ignore"),  # Drop denom_col from interp to avoid conflicts
        on=["geofips", "location_name", "geography_type", "year", "sector"],
        how="left"
    )
    _checkpoint("after merging interp into panel", merged)

    # Ensure denom_col is always present in output (should already be from panel merge)
    if denom_col not in merged.columns:
        merged[denom_col] = np.nan

    # Residential should use per-capita extrapolation (not worker-oriented M1-M7 stack)
    if denom_col == "population":
        _checkpoint("immediately before residential per-capita extrapolation", merged)
        out = extrapolate_by_mean_ratio(
            merged,
            group_col="geofips",
            value_col="total_kwh",
            denom_col=denom_col,
            measurement_col="measurement",
            method_note_col="method_note",
            extrap_note="residential per-capita extrapolation",
        )
        out["extrapolated_new"] = out["total_kwh"]
        out["extrapolation_model"] = np.where(
            out["measurement"] == "observed",
            "OBSERVED",
            np.where(
                out["method_note"].fillna("").astype(str).str.contains("Interpolation", case=False, na=False),
                "INTERPOLATED",
                "M1_per_capita_residential",
            ),
        )
        out["guardrail_status"] = np.where(
            out["extrapolation_model"] == "M1_per_capita_residential",
            "PASS",
            None,
        )
        _checkpoint("immediately after residential per-capita extrapolation", out)
    else:
        _checkpoint("immediately before apply_electricity_extrapolation_models", merged)
        out = apply_electricity_extrapolation_models(
            merged,
            denom_col=denom_col,
            county_data=county_data
        )
        _checkpoint("immediately after apply_electricity_extrapolation_models", out)

    # Enforce standardized geography labels
    out["geography_type"] = (
        out["geography_type"]
        .str.lower()
        .replace({"place": "city"})
    )

    return out


def apply_electricity_extrapolation_models(
    df: pd.DataFrame,
    denom_col: str,
    county_data: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Model-based electricity extrapolation engine.

    Implements:
    - Depth-based model selection (1–4, 5–9, ≥10 observed years)
    - Guardrail-ready intensity statistics

    No model estimation yet (Stage 1 only).
    """

    df = df.copy()

    # -------------------------------------------------------
    # 1. Identify observed rows
    # -------------------------------------------------------
    observed_mask = (
        (df["measurement"] == "observed") &
        df["total_kwh"].notna() &
        df[denom_col].notna() &
        (df[denom_col] > 0)
    )

    # -------------------------------------------------------
    # 2. Compute observed depth per city
    # -------------------------------------------------------
    obs_depth = (
        df.loc[observed_mask]
          .groupby("geofips")
          .size()
          .rename("observed_years")
    )

    df = df.merge(obs_depth, on="geofips", how="left")
    df["observed_years"] = df["observed_years"].fillna(0).astype(int)

    # -------------------------------------------------------
    # 3. Compute city-level intensity statistics
    # -------------------------------------------------------
    df["intensity"] = np.where(
        observed_mask,
        df["total_kwh"] / df[denom_col],
        np.nan
    )

    city_stats = (
        df.loc[observed_mask]
          .groupby("geofips")["intensity"]
          .agg(
              city_int_min="min",
              city_int_max="max",
              city_int_p05=lambda x: np.nanpercentile(x, 5) if len(x) >= 5 else np.nan,
              city_int_p95=lambda x: np.nanpercentile(x, 95) if len(x) >= 5 else np.nan
          )
          .reset_index()
    )

    df = df.merge(city_stats, on="geofips", how="left")

    # Shrinkage-based city guardrail bounds from observed+interpolated intensity.
    train_mask = (
        (
            (df["measurement"] == "observed") |
            (df["method_note"].astype(str).str.contains("Interpolation", case=False, na=False))
        ) &
        df["total_kwh"].notna() &
        df[denom_col].notna() &
        (df[denom_col] > 0)
    )
    train = df.loc[train_mask, ["geofips", "total_kwh", denom_col]].copy()
    train["intensity_train"] = train["total_kwh"] / train[denom_col]
    train = train[np.isfinite(train["intensity_train"]) & (train["intensity_train"] > 0)].copy()
    train["log_intensity_train"] = np.log(train["intensity_train"])

    if len(train) > 0:
        city_train_stats = (
            train.groupby("geofips")["log_intensity_train"]
                 .agg(city_obs_interp_years="size", city_mu_log="mean", city_sd_log="std")
                 .reset_index()
        )
    else:
        city_train_stats = pd.DataFrame(columns=["geofips", "city_obs_interp_years", "city_mu_log", "city_sd_log"])

    sd_candidates = city_train_stats.loc[city_train_stats["city_sd_log"].notna(), "city_sd_log"] if len(city_train_stats) else pd.Series(dtype=float)
    sd_ref = float(sd_candidates.quantile(0.75)) if len(sd_candidates) else np.nan
    if not np.isfinite(sd_ref) or sd_ref <= 0:
        sd_ref = 0.2

    k_shrink = 5.0
    z_score = 2.0
    if len(city_train_stats) > 0:
        city_train_stats["city_sd_log"] = city_train_stats["city_sd_log"].where(
            city_train_stats["city_sd_log"].notna() & (city_train_stats["city_sd_log"] > 0),
            sd_ref,
        )
        city_train_stats["w_shrink"] = city_train_stats["city_obs_interp_years"] / (city_train_stats["city_obs_interp_years"] + k_shrink)
        city_train_stats["city_sd_eff_log"] = np.sqrt(
            city_train_stats["w_shrink"] * (city_train_stats["city_sd_log"] ** 2) +
            (1.0 - city_train_stats["w_shrink"]) * (sd_ref ** 2)
        )
        city_train_stats["city_int_lo"] = np.exp(city_train_stats["city_mu_log"] - z_score * city_train_stats["city_sd_eff_log"])
        city_train_stats["city_int_hi"] = np.exp(city_train_stats["city_mu_log"] + z_score * city_train_stats["city_sd_eff_log"])
        city_train_stats["city_guardrail_sd_ref_log"] = sd_ref
        city_train_stats["city_guardrail_z"] = z_score

        df = df.merge(
            city_train_stats[
                [
                    "geofips",
                    "city_obs_interp_years",
                    "city_mu_log",
                    "city_sd_log",
                    "city_sd_eff_log",
                    "city_int_lo",
                    "city_int_hi",
                    "city_guardrail_sd_ref_log",
                    "city_guardrail_z",
                ]
            ],
            on="geofips",
            how="left",
        )

    # -------------------------------------------------------
    # 4. Compute global intensity IQR fences
    # -------------------------------------------------------
    global_intensity = df.loc[observed_mask, "intensity"]

    if len(global_intensity) > 0:
        q1 = np.nanpercentile(global_intensity, 25)
        q3 = np.nanpercentile(global_intensity, 75)
        iqr = q3 - q1
        global_lo = q1 - 1.5 * iqr
        global_hi = q3 + 1.5 * iqr
    else:
        global_lo, global_hi = np.nan, np.nan

    df["global_int_lo"] = global_lo
    df["global_int_hi"] = global_hi

    # -------------------------------------------------------
    # 5. Proposed model by depth (no prediction yet)
    # -------------------------------------------------------
    def _assign_proposed_model(n):
        if n >= 10:
            return "M2_log_linear_trend"
        elif 5 <= n <= 9:
            return "M4_ratio_to_county"
        elif 1 <= n <= 4:
            return "M1_mean_intensity"
        else:
            return "INSUFFICIENT_DATA"

    df["proposed_model"] = df["observed_years"].apply(_assign_proposed_model)

    # -------------------------------------------------------
    # 6. Initialize extrapolation output fields
    # -------------------------------------------------------
    df["extrapolated_new"] = df["total_kwh"]
    df["extrapolation_model"] = np.where(
        df["measurement"] == "observed",
        "OBSERVED",
        None
    )
    df["guardrail_status"] = None

    # -------------------------------------------------------
    # 7. MODEL M1 — Mean Intensity
    # -------------------------------------------------------
    # Mean of observed city intensity
    m1_stats = (
        df.loc[observed_mask]
          .groupby("geofips")["intensity"]
          .mean()
          .rename("m1_mean_intensity")
    )
    df = df.merge(m1_stats, on="geofips", how="left")

    df["pred_m1"] = df["m1_mean_intensity"] * df[denom_col]


    # -------------------------------------------------------
    # MODEL M4 — Ratio to County Commercial (Corrected)
    # -------------------------------------------------------

    # Build county totals from df first (preferred), then fallback to county_data.
    county = (
        df[df["geography_type"].astype(str).str.lower() == "county"][["geofips", "year", "total_kwh"]]
        .rename(columns={"geofips": "county_geofips", "total_kwh": "county_total_kwh"})
    )
    if len(county) == 0 and county_data is not None:
        county = county_data.copy()
        county["geography_type"] = county["geography_type"].astype(str).str.lower()
        county = county[county["geography_type"] == "county"].copy()
        if "sector" in county.columns and "sector" in df.columns and len(df["sector"].dropna()) > 0:
            county = county[county["sector"] == df["sector"].iloc[0]].copy()
        county = county[["geofips", "year", "total_kwh"]].rename(
            columns={"geofips": "county_geofips", "total_kwh": "county_total_kwh"}
        )

    if len(county) > 0:
        county["county_geofips"] = county["county_geofips"].astype(str).str.zfill(7)
        df["county_geofips"] = df["county_geofips"].astype(str).str.zfill(7)
        county = county.drop_duplicates(subset=["county_geofips", "year"], keep="first")

        # Merge county totals using normalized county_geofips + year
        df = df.merge(county, on=["county_geofips", "year"], how="left")

        # Compute observed ratio city → county
        df["ratio_city_to_county"] = np.where(
            observed_mask &
            df["county_total_kwh"].notna() &
            (df["county_total_kwh"] > 0),
            df["total_kwh"] / df["county_total_kwh"],
            np.nan
        )

        # Mean ratio per city
        m4_stats = (
            df.loc[observed_mask]
              .groupby("geofips")["ratio_city_to_county"]
              .mean()
              .rename("m4_mean_ratio")
        )

        df = df.merge(m4_stats, on="geofips", how="left")

        # Candidate prediction
        df["pred_m4"] = df["m4_mean_ratio"] * df["county_total_kwh"]

    else:
        df["county_total_kwh"] = np.nan
        df["pred_m4"] = np.nan

    # -------------------------------------------------------
    # MODEL M2 — Log-Linear Per-City Trend
    # -------------------------------------------------------
    df["pred_m2"] = np.nan
    eligible_cities = (
        df.loc[observed_mask]
          .groupby("geofips")
          .size()
    )
    eligible_cities = eligible_cities[eligible_cities >= 10].index.tolist()
    for geoid in eligible_cities:
        g = df[df["geofips"] == geoid].copy()
        obs_g = g[
            (
                (g["measurement"] == "observed") |
                (g["method_note"].astype(str).str.contains("Interpolation", case=False, na=False))
            ) &
            g["total_kwh"].notna() &
            g[denom_col].notna() &
            (g[denom_col] > 0)
        ].copy()
        if len(obs_g) < 10:
            continue
        try:
            X_year = obs_g["year"].values
            X_worker = np.log(obs_g[denom_col].values)
            y = np.log(obs_g["total_kwh"].values)
            X = np.column_stack([np.ones(len(X_year)), X_year, X_worker])
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            valid_rows = g[g[denom_col].notna() & (g[denom_col] > 0)].copy()
            X_pred = np.column_stack([
                np.ones(len(valid_rows)),
                valid_rows["year"].values,
                np.log(valid_rows[denom_col].values),
            ])
            df.loc[valid_rows.index, "pred_m2"] = np.exp(X_pred @ beta)
        except Exception:
            continue

    # -------------------------------------------------------
    # MODEL M3 — County Growth Propagation
    # -------------------------------------------------------
    df["pred_m3"] = np.nan
    for geoid, g in df.groupby("geofips", dropna=False):
        g = g.copy().sort_values("year")
        train = g[
            (
                (g["measurement"] == "observed") |
                (g["method_note"].astype(str).str.contains("Interpolation", case=False, na=False))
            ) &
            g["total_kwh"].notna() &
            g["county_total_kwh"].notna() &
            (g["county_total_kwh"] > 0)
        ]
        if len(train) == 0:
            continue
        anchor = train.iloc[-1]
        c_anchor = anchor["county_total_kwh"]
        if not (np.isfinite(c_anchor) and c_anchor > 0):
            continue
        ratio_anchor = anchor["total_kwh"] / c_anchor
        valid = g["county_total_kwh"].notna() & (g["county_total_kwh"] > 0)
        df.loc[g.index[valid], "pred_m3"] = ratio_anchor * g.loc[valid, "county_total_kwh"].values

    # -------------------------------------------------------
    # MODEL M5 + M6 — Panel FE Models
    # -------------------------------------------------------
    df["pred_m5"] = np.nan
    df["pred_m6"] = np.nan
    try:
        import statsmodels.formula.api as smf
        train_fit = df[
            (
                (df["measurement"] == "observed") |
                (df["method_note"].astype(str).str.contains("Interpolation", case=False, na=False))
            ) &
            df["total_kwh"].notna() &
            df[denom_col].notna() &
            (df["total_kwh"] > 0) &
            (df[denom_col] > 0)
        ].copy()
        if len(train_fit) >= 100 and train_fit["geofips"].nunique() >= 10:
            train_fit["log_kwh"] = np.log(train_fit["total_kwh"])
            train_fit["log_worker"] = np.log(train_fit[denom_col])
            train_fit["year_sq"] = train_fit["year"] ** 2

            m5 = smf.ols("log_kwh ~ log_worker + C(geofips) + C(year)", data=train_fit).fit()
            m6 = smf.ols("log_kwh ~ log_worker + year + year_sq + C(geofips)", data=train_fit).fit()

            pred_base = df[df[denom_col].notna() & (df[denom_col] > 0)].copy()
            pred_base["log_worker"] = np.log(pred_base[denom_col])
            pred_base["year_sq"] = pred_base["year"] ** 2

            # M5 requires both geofips and year categories observed in training.
            m5_rows = pred_base[
                pred_base["geofips"].isin(train_fit["geofips"].unique()) &
                pred_base["year"].isin(train_fit["year"].unique())
            ].copy()
            if len(m5_rows) > 0:
                df.loc[m5_rows.index, "pred_m5"] = np.exp(m5.predict(m5_rows))

            # M6 requires geofips category observed in training.
            m6_rows = pred_base[pred_base["geofips"].isin(train_fit["geofips"].unique())].copy()
            if len(m6_rows) > 0:
                df.loc[m6_rows.index, "pred_m6"] = np.exp(m6.predict(m6_rows))
    except Exception as e:
        print(f"Warning: M5/M6 fit failed: {e}")

    # -------------------------------------------------------
    # MODEL M7 — Statewide Elasticity Scaling
    # -------------------------------------------------------
    df["pred_m7"] = np.nan
    try:
        state_fit = df[
            (
                (df["measurement"] == "observed") |
                (df["method_note"].astype(str).str.contains("Interpolation", case=False, na=False))
            ) &
            df["total_kwh"].notna() &
            df[denom_col].notna() &
            (df["total_kwh"] > 0) &
            (df[denom_col] > 0)
        ].copy()
        state = (
            state_fit.groupby("year", as_index=False)
                     .agg(E_state=("total_kwh", "sum"), W_state=(denom_col, "sum"))
        )
        state = state[(state["E_state"] > 0) & (state["W_state"] > 0)].copy()
        if len(state) >= 3:
            X = np.column_stack([np.ones(len(state)), np.log(state["W_state"].values)])
            y = np.log(state["E_state"].values)
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            elasticity = beta[1]
            for geoid, g in df.groupby("geofips", dropna=False):
                g = g.copy().sort_values("year")
                anchor_rows = g[
                    (
                        (g["measurement"] == "observed") |
                        (g["method_note"].astype(str).str.contains("Interpolation", case=False, na=False))
                    ) &
                    g["total_kwh"].notna() &
                    g[denom_col].notna() &
                    (g["total_kwh"] > 0) &
                    (g[denom_col] > 0)
                ]
                if len(anchor_rows) == 0:
                    continue
                anchor = anchor_rows.iloc[-1]
                e_anchor = anchor["total_kwh"]
                w_anchor = anchor[denom_col]
                if not (np.isfinite(e_anchor) and np.isfinite(w_anchor) and w_anchor > 0):
                    continue
                valid = g[denom_col].notna() & (g[denom_col] > 0)
                df.loc[g.index[valid], "pred_m7"] = e_anchor * (g.loc[valid, denom_col].values / w_anchor) ** elasticity
    except Exception as e:
        print(f"Warning: M7 fit failed: {e}")

    # -------------------------------------------------------
    # STAGE 4 — Guardrails + Averaged Final Model Selection
    # -------------------------------------------------------
    needs_extrap = (
        (df["measurement"] != "observed") &
        (~df.get("method_note", "").fillna("").astype(str).str.contains("Interpolation", case=False, na=False))
    )

    def _safe_intensity(pred_col: str) -> pd.Series:
        return np.where(
            df[pred_col].notna() & df[denom_col].notna() & (df[denom_col] > 0),
            df[pred_col] / df[denom_col],
            np.nan
        )

    for m in ["m1", "m2", "m3", "m4", "m5", "m6", "m7"]:
        df[f"int_{m}"] = _safe_intensity(f"pred_{m}")

    # Fallback if city bounds were not created for a city.
    if "city_int_lo" not in df.columns:
        df["city_int_lo"] = df["city_int_p05"].where(df["city_int_p05"].notna(), df["city_int_min"])
    if "city_int_hi" not in df.columns:
        df["city_int_hi"] = df["city_int_p95"].where(df["city_int_p95"].notna(), df["city_int_max"])

    def _passes_guardrails(intensity: float, city_lo: float, city_hi: float, g_lo: float, g_hi: float) -> bool:
        if not np.isfinite(intensity):
            return False
        if np.isfinite(city_lo) and intensity < city_lo:
            return False
        if np.isfinite(city_hi) and intensity > city_hi:
            return False
        if np.isfinite(g_lo) and intensity < g_lo:
            return False
        if np.isfinite(g_hi) and intensity > g_hi:
            return False
        return True

    df["extrapolated_new"] = df["total_kwh"]
    df["extrapolation_model"] = np.where(
        df["measurement"] == "observed",
        "OBSERVED",
        np.where(
            df.get("method_note", "").fillna("").astype(str).str.contains("Interpolation", case=False, na=False),
            "INTERPOLATED",
            df.get("extrapolation_model", None),
        ),
    )
    df["guardrail_status"] = df.get("guardrail_status", None)

    model_names = ["m1", "m2", "m3", "m4", "m5", "m6", "m7"]
    final_vals = df["extrapolated_new"].copy()
    final_models = df["extrapolation_model"].copy()
    final_status = df["guardrail_status"].copy()
    m_guardrail = {m: pd.Series(index=df.index, dtype="object") for m in model_names}
    models_included = pd.Series(index=df.index, dtype="object")
    models_included_count = pd.Series(index=df.index, dtype="float")

    for i, row in df.loc[needs_extrap].iterrows():
        passed_preds = []
        passed_models = []
        for m in model_names:
            p = row.get(f"pred_{m}", np.nan)
            inten = row.get(f"int_{m}", np.nan)
            if np.isfinite(p) and p > 0:
                passed = _passes_guardrails(
                    inten,
                    row.get("city_int_lo", np.nan),
                    row.get("city_int_hi", np.nan),
                    row.get("global_int_lo", np.nan),
                    row.get("global_int_hi", np.nan),
                )
                m_guardrail[m].loc[i] = "PASS" if passed else "FAIL"
                if passed:
                    passed_preds.append(float(p))
                    passed_models.append(m.upper())
            else:
                m_guardrail[m].loc[i] = "NA"

        if len(passed_preds) > 0:
            final_vals.loc[i] = float(np.mean(passed_preds))
            final_models.loc[i] = "AVERAGE_PASSING_MODELS"
            final_status.loc[i] = "PASS"
            models_included.loc[i] = "|".join(passed_models)
            models_included_count.loc[i] = float(len(passed_models))
        else:
            final_vals.loc[i] = np.nan
            final_models.loc[i] = "FAILED_GUARDRAILS"
            final_status.loc[i] = "FAIL"
            models_included.loc[i] = ""
            models_included_count.loc[i] = 0.0

    df["extrapolated_new"] = final_vals
    df["extrapolation_model"] = final_models
    df["guardrail_status"] = final_status
    for m in model_names:
        df[f"guardrail_{m}"] = m_guardrail[m]
    df["models_included_in_average"] = models_included
    df["models_included_count"] = models_included_count

    # -------------------------------------------------------
    # STAGE 5 — Instrumentation + Review Tables (non-breaking)
    # -------------------------------------------------------
    try:
        from pathlib import Path

        needs_extrap = (
            (df["measurement"] != "observed") &
            (df.get("method_note", "").fillna("") != "Interpolation")
        )

        # ---- (1) M2 vs M4 failure / fallback accounting ----
        proposed_is_m2 = needs_extrap & (df["proposed_model"] == "M2_log_linear_trend")
        proposed_is_m4 = needs_extrap & (df["proposed_model"] == "M4_ratio_to_county")
        proposed_is_m1 = needs_extrap & (df["proposed_model"] == "M1_mean_intensity")

        em = df["extrapolation_model"].fillna("")

        m2_pass = proposed_is_m2 & (em == "M2_log_linear_trend")
        m2_to_m4 = proposed_is_m2 & em.str.contains("M4", na=False)
        m2_to_m1 = proposed_is_m2 & em.str.contains("M1", na=False)
        m2_fail = proposed_is_m2 & (em == "FAILED_GUARDRAILS")

        m4_pass = proposed_is_m4 & (em == "M4_ratio_to_county")
        m4_to_m1 = proposed_is_m4 & em.str.contains("M1", na=False)
        m4_fail = proposed_is_m4 & (em == "FAILED_GUARDRAILS")

        def _rate(n, d):
            return (n / d) if d > 0 else np.nan

        n_m2 = int(proposed_is_m2.sum())
        n_m4 = int(proposed_is_m4.sum())
        n_m1 = int(proposed_is_m1.sum())

        print("\n--- Extrapolation Guardrail Outcomes (target rows only) ---")
        print(f"Proposed M2 rows: {n_m2}")
        print(f"  PASS (M2 kept): {int(m2_pass.sum())}  rate={_rate(int(m2_pass.sum()), n_m2):.3f}")
        print(f"  FALLBACK to M4: {int(m2_to_m4.sum())} rate={_rate(int(m2_to_m4.sum()), n_m2):.3f}")
        print(f"  FALLBACK to M1: {int(m2_to_m1.sum())} rate={_rate(int(m2_to_m1.sum()), n_m2):.3f}")
        print(f"  FAIL:           {int(m2_fail.sum())}  rate={_rate(int(m2_fail.sum()), n_m2):.3f}")

        print(f"\nProposed M4 rows: {n_m4}")
        print(f"  PASS (M4 kept): {int(m4_pass.sum())}  rate={_rate(int(m4_pass.sum()), n_m4):.3f}")
        print(f"  FALLBACK to M1: {int(m4_to_m1.sum())} rate={_rate(int(m4_to_m1.sum()), n_m4):.3f}")
        print(f"  FAIL:           {int(m4_fail.sum())}  rate={_rate(int(m4_fail.sum()), n_m4):.3f}")

        print(f"\nProposed M1 rows: {n_m1} (M1-only; no alternate models)")

        # ---- (2) Review cities table (high fallback/fail rates) ----
        review_fallback_threshold = 0.50
        review_fail_threshold = 0.05

        target = df.loc[needs_extrap].copy()
        target["is_pass"] = (target["guardrail_status"] == "PASS").astype(int)
        target["is_fallback"] = (target["guardrail_status"] == "FALLBACK").astype(int)
        target["is_fail"] = (target["guardrail_status"] == "FAIL").astype(int)

        # dominant final model (mode)
        def _mode(s):
            s = s.dropna()
            return s.value_counts().index[0] if len(s) else None

        city_review = (
            target.groupby(["geofips", "location_name", "county"], dropna=False)
                  .agg(
                      observed_years=("observed_years", "max"),
                      total_target_rows=("year", "count"),
                      pass_rows=("is_pass", "sum"),
                      fallback_rows=("is_fallback", "sum"),
                      fail_rows=("is_fail", "sum"),
                      dominant_final_model=("extrapolation_model", _mode)
                  )
                  .reset_index()
        )

        city_review["fallback_rate"] = city_review["fallback_rows"] / city_review["total_target_rows"]
        city_review["fail_rate"] = city_review["fail_rows"] / city_review["total_target_rows"]

        review_cities = city_review[
            (city_review["fallback_rate"] >= review_fallback_threshold) |
            (city_review["fail_rate"] >= review_fail_threshold)
        ].copy()

        review_cities = review_cities.sort_values(
            ["fail_rate", "fallback_rate", "total_target_rows"],
            ascending=[False, False, False]
        )

        out_dir = Path(__file__).parent / "data" / "energy_output"
        out_dir.mkdir(parents=True, exist_ok=True)

        review_path = out_dir / "review_cities_extrapolation_guardrails.csv"
        review_cities.to_csv(review_path, index=False)

        # ---- (3) Failed city-years table ----
        failed_years = target[target["extrapolation_model"] == "FAILED_GUARDRAILS"].copy()
        keep_cols = [
            "geofips", "location_name", "county", "year",
            "proposed_model", "extrapolation_model",
            denom_col, "extrapolated_new",
            "pred_m1", "pred_m2", "pred_m3", "pred_m4", "pred_m5", "pred_m6", "pred_m7",
            "global_int_lo", "global_int_hi",
            "city_int_lo", "city_int_hi"
        ]
        keep_cols = [c for c in keep_cols if c in failed_years.columns]

        failed_path = out_dir / "review_city_years_failed_guardrails.csv"
        failed_years.loc[:, keep_cols].to_csv(failed_path, index=False)

        print(f"\nWrote review cities table: {review_path}")
        print(f"Wrote failed city-years table: {failed_path}")
        print(f"Failed city-years rows: {len(failed_years)}")

    except Exception as e:
        print(f"\nWarning: review table export failed: {e}")

    return df


# ----------------------------
# Natural gas
# ----------------------------

def load_socalgas(paths: Paths) -> pd.DataFrame:
    df = pd.read_excel(paths.socalgas_city_xlsx)
    df = df.loc[~df["City"].astype(str).str.contains("COUNTY", na=False)].copy()
    df["County"] = _std_title(df["County"])
    df["City"] = _std_title(df["City"])
    df["Sector"] = _std_title(df["Sector"])
    # remove prefix (R: substr(City, 8, nchar(City)))
    df["City"] = df["City"].astype(str).str[7:]
    df = df.rename(columns={"City": "location", "year": "Year"})
    df["location"] = _replace_many(
        df["location"],
        {
            "Ventura": "San Buenaventura (Ventura)",
            "La Canada": "La Cañada Flintridge",
            "Palos Verdes Ests": "Palos Verdes Estates",
            "Twenty Nine Palms": "Twentynine Palms",
            "Mcfarland": "McFarland",
        }
    )
    return df

def build_place_ng(
    pge: pd.DataFrame,
    socalgas: pd.DataFrame,
    ca_places: pd.DataFrame,
    sector_code: str,
    sector_name: str,
) -> pd.DataFrame:
    # PG&E gas
    pge_part = pge.loc[(pge["SVC_TYP"] == "G") & (pge["SECTOR"] == sector_code) & (pge["USERYEARS"] > 0)].copy()
    pge_part["USAGE"] = pd.to_numeric(pge_part["USAGE"], errors="coerce").fillna(0.0)
    pge_part = pge_part.merge(ca_places.rename(columns={"stplcname": "City"}), on="City", how="left")
    pge_part = pge_part.assign(
        geography_type="city",
        sector=sector_name,
        data_source="PG&E",
        measurement="observed",
        method_note=np.nan,
        geofips=lambda d: _pad_geofips(d["stplc"], 7),
        location_name=lambda d: d["City"],
        county=lambda d: d["County"],
        year=lambda d: pd.to_numeric(d["YEAR"], errors="coerce"),
        total_therms=lambda d: d["USAGE"],
    ).loc[:, ["geofips", "location_name", "geography_type", "county", "year", "sector", "total_therms", "data_source", "measurement", "method_note"]]

    # SoCalGas
    sg = socalgas.rename(columns={"location": "City"}).copy()
    # aggregate
    numeric_cols = sg.select_dtypes(include=[np.number]).columns.tolist()
    sg_agg = sg.groupby(["City", "County", "Year", "Sector"], as_index=False).agg({c: "sum" for c in numeric_cols})
    sg_part = sg_agg.loc[sg_agg["Sector"] == sector_name].copy()
    sg_part = sg_part.loc[sg_part["City"].isin(set(ca_places["stplcname"]))].copy()
    sg_part = sg_part.merge(ca_places.loc[:, ["stplc", "stplcname"]].rename(columns={"stplcname": "City"}), on="City", how="left")
    sg_part = sg_part.assign(
        geography_type="city",
        data_source="SolCalGas",
        measurement="observed",
        method_note=np.nan,
        geofips=lambda d: _pad_geofips(d["stplc"], 7),
        location_name=lambda d: d["City"],
        county=lambda d: d["County"],
        year=lambda d: pd.to_numeric(d["Year"], errors="coerce"),
        sector=lambda d: d["Sector"],
        total_therms=lambda d: pd.to_numeric(d["Therms"], errors="coerce"),
    ).loc[:, ["geofips", "location_name", "geography_type", "county", "year", "sector", "total_therms", "data_source", "measurement", "method_note"]]

    return pd.concat([pge_part, sg_part], ignore_index=True)


def build_place_ng_with_extrapolation(
    observed: pd.DataFrame,
    ca_places: pd.DataFrame,
    years: range,
    denom: pd.DataFrame,
    denom_col: str,
    county_data: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    obs = observed.copy()
    obs["year"] = pd.to_numeric(obs["year"], errors="coerce").astype("Int64")
    obs["location_name"] = _squish(obs["location_name"])
    obs["geography_type"] = obs["geography_type"].str.lower()

    # panel 2005–2024 for all places
    panel = pd.DataFrame({"geofips": _pad_geofips(ca_places["stplc"], 7).unique()})
    panel = panel.merge(pd.DataFrame({"year": list(years)}), how="cross")
    panel = panel.merge(
        ca_places.loc[:, ["stplc", "stplcname", "ctyname"]].rename(columns={"stplc": "geofips", "stplcname": "location_name", "ctyname": "county"}),
        on="geofips",
        how="left"
    )
    # Add deterministic county_geofips mapping for county-ratio models.
    if county_data is not None:
        county_lookup = county_data.copy()
        county_lookup["geography_type"] = county_lookup["geography_type"].astype(str).str.lower()
        county_lookup = county_lookup[county_lookup["geography_type"] == "county"].copy()
        county_lookup["location_name"] = county_lookup["location_name"].astype(str).str.replace(r"\s*County$", "", regex=True).str.strip()
        county_lookup = county_lookup[["location_name", "geofips"]].rename(columns={"location_name": "county", "geofips": "county_geofips"})
        county_lookup["county_geofips"] = county_lookup["county_geofips"].astype(str).str.zfill(7)
        county_lookup = county_lookup.drop_duplicates(subset=["county"], keep="first")
        panel["county"] = panel["county"].astype(str).str.replace(r"\s*County$", "", regex=True).str.strip()
        panel = panel.merge(county_lookup, on="county", how="left")
    else:
        panel["county_geofips"] = np.nan
    panel = panel.assign(geography_type="city", sector=obs["sector"].iloc[0])

    merged = panel.merge(
        obs.drop(columns=["county"], errors="ignore"),
        on=["geofips", "location_name", "geography_type", "year", "sector"],
        how="left"
    )
    merged = merged.merge(denom.loc[:, ["geofips", "year", denom_col]], on=["geofips", "year"], how="left")

    if denom_col == "total_worker":
        # Commercial natural gas: run same model stack and averaging guardrails as electricity.
        tmp = merged.rename(columns={"total_therms": "total_kwh"}).copy()
        county_tmp = None
        if county_data is not None:
            county_tmp = county_data.copy()
            if "total_therms" in county_tmp.columns:
                county_tmp = county_tmp.rename(columns={"total_therms": "total_kwh"})
        modeled = apply_electricity_extrapolation_models(
            tmp,
            denom_col="total_worker",
            county_data=county_tmp,
        )
        out = modeled.rename(columns={"total_kwh": "total_therms"})
    else:
        out = extrapolate_by_mean_ratio(
            merged,
            group_col="geofips",
            value_col="total_therms",
            denom_col=denom_col,
            measurement_col="measurement",
            method_note_col="method_note",
            extrap_note="extrapolation",
        )
    return out

# ----------------------------
# Main pipeline
# ----------------------------

def _upload_elec_format_tables_to_supabase(
    elec_res_format: pd.DataFrame,
    elec_com_format: pd.DataFrame,
) -> None:
    """
    Upsert elec_res_format / elec_com_format (same on_conflict + column mapping as
    upsert_energy_tables.upsert_dataframe_to_supabase). Requires service role env vars.
    """
    import os

    if not os.getenv("SUPABASE_SERVICE_ROLE_KEY") or not os.getenv("SUPABASE_URL"):
        print(
            "Skipping Supabase upsert: set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in python/.env"
        )
        return
    print("\n--- Supabase: upserting elec_res_format / elec_com_format ---")
    upsert_dataframe_to_supabase(elec_res_format, "elec_res_format")
    upsert_dataframe_to_supabase(elec_com_format, "elec_com_format")


def main(paths: Paths, *, write_csv: bool = True, supabase: bool = True) -> None:
    paths.out_dir.mkdir(parents=True, exist_ok=True)

    ca_places, ca_counties = load_ca_places_and_counties(paths)
    employee_data = load_employee_data(paths)
    pop_place = load_place_population(paths, ca_places)

    # --- Electricity ---
    pge = load_pge_iou(paths)
    sce = load_sce(paths)
    sdge_elec = load_sdge_elec(paths, ca_places)

    egrid_cities, pcl_cities, _ = load_other_utility_tables(paths)
    other_elec = build_pcl_egrid_nrel_electricity(paths, ca_places, egrid_cities, pcl_cities)
    other_elec = merge_ladwp_eia861_into_other_elec(
        other_elec, ca_places, paths.eia861_data_dir, utility_id="11208"
    )

    # Residential observed (IOU + other utilities, but NOT NREL yet)
    obs_res_iou = build_iou_electricity_place(pge, sce, sdge_elec, ca_places, sector_code="RES", sector_name="Residential")
    # Get other utilities (eGrid, PCL) but NOT NREL yet
    obs_res_other = other_elec.loc[(other_elec["sector"] == "Residential") & (other_elec["data_source"] != "NREL")].copy()
    elec_res_observed = pd.concat([obs_res_other, obs_res_iou], ignore_index=True)
    
    # Only add NREL data for cities that have NO observed data for ANY year
    nrel_res = other_elec.loc[(other_elec["sector"] == "Residential") & (other_elec["data_source"] == "NREL")].copy()
    if len(nrel_res) > 0:
        # Get list of geofips that have observed data (check by geofips, not just name)
        geofips_with_observed = set(elec_res_observed["geofips"].astype(str).str.zfill(7).unique())
        # Filter NREL to only geofips without any observed data
        nrel_res["geofips_str"] = nrel_res["geofips"].astype(str).str.zfill(7)
        nrel_res_filtered = nrel_res[~nrel_res["geofips_str"].isin(geofips_with_observed)].copy()
        nrel_res_filtered = nrel_res_filtered.drop(columns=["geofips_str"], errors="ignore")
        if len(nrel_res_filtered) > 0:
            elec_res_observed = pd.concat([elec_res_observed, nrel_res_filtered], ignore_index=True)
    
    # Calculate user_average as total_kwh / population for observed residential data
    elec_res_observed = elec_res_observed.merge(
        pop_place[["geofips", "year", "population"]], 
        on=["geofips", "year"], 
        how="left"
    )
    elec_res_observed["user_average"] = np.where(
        (elec_res_observed["total_kwh"].notna()) & 
        (elec_res_observed["population"].notna()) & 
        (elec_res_observed["population"] != 0),
        elec_res_observed["total_kwh"] / elec_res_observed["population"],
        elec_res_observed["user_average"]  # Keep existing if calculation not possible
    )
    # Keep population column for residential data
    # Load county data FIRST so we can use it for extrapolation ratios
    # County CEC electricity residential
    elec_county_res = pd.read_csv(paths.elec_county_res_cec_csv)
    
    # Load county population from Supabase
    try:
        from supabase_config import get_supabase_client
        supabase = get_supabase_client()
        county_pop_data = []
        page_size = 10000
        offset = 0
        while True:
            response = supabase.table('population')\
                .select('geofips, location_name, year, population')\
                .eq('geography_type', 'County')\
                .range(offset, offset + page_size - 1)\
                .execute()
            if not response.data or len(response.data) == 0:
                break
            county_pop_data.extend(response.data)
            offset += page_size
            if len(response.data) < page_size:
                break
        
        if county_pop_data:
            county_pop_df = pd.DataFrame(county_pop_data)
            # Format county geofips as 4 digits (e.g., "6001", not "0606001")
            county_pop_df["geofips"] = county_pop_df["geofips"].astype(str).str.lstrip("0")
            county_pop_df["geofips"] = county_pop_df["geofips"].apply(
                lambda x: x if x.startswith("6") and len(x) == 4 else ("6" + x.zfill(3) if len(x) <= 3 else x)
            )
            county_pop_df["year"] = pd.to_numeric(county_pop_df["year"], errors="coerce")
            # Format elec_county_res geofips to match
            elec_county_res["geofips"] = elec_county_res["geofips"].astype(str).str.lstrip("0")
            elec_county_res["geofips"] = elec_county_res["geofips"].apply(
                lambda x: x if x.startswith("6") and len(x) == 4 else ("6" + x.zfill(3) if len(x) <= 3 else x)
            )
            elec_county_res = elec_county_res.merge(
                county_pop_df[["geofips", "year", "population"]],
                on=["geofips", "year"],
                how="left"
            )
        else:
            elec_county_res["population"] = np.nan
            elec_county_res["user_average"] = np.nan
    except Exception as e:
        print(f"Warning: Could not load county population from Supabase: {e}")
        elec_county_res["population"] = np.nan
        elec_county_res["user_average"] = np.nan
    
    elec_county_res = elec_county_res.assign(
        method_note="NA",
        county=elec_county_res["location_name"],
        total_kwh=elec_county_res["total_gwh"] * 1_000_000.0,
        state="California",
        geography_type="county",
        sector="Residential",
    )
    # Calculate user_average for county data if population exists
    if "population" in elec_county_res.columns:
        elec_county_res["user_average"] = np.where(
            (elec_county_res["total_kwh"].notna()) & 
            (elec_county_res["population"].notna()) & 
            (elec_county_res["population"] != 0),
            elec_county_res["total_kwh"] / elec_county_res["population"],
            np.nan
        )
    else:
        elec_county_res["user_average"] = np.nan
        elec_county_res["population"] = np.nan

    elec_res_observed = append_sdge_2021_synthetic_electricity_rows(
        elec_res_observed,
        ca_places,
        elec_county_res,
        pop_place,
        sector="Residential",
        commercial=False,
    )

    elec_res_est = build_place_electricity_with_estimation(
        elec_res_observed,
        ca_places=ca_places,
        years=range(2005, 2025),
        denom=pop_place,
        denom_col="population",
        county_data=elec_county_res,
    )

    # Commercial observed (IOU + other utilities, but NOT NREL yet)
    obs_com_iou = build_iou_electricity_place(pge, sce, sdge_elec, ca_places, sector_code="COM", sector_name="Commercial")
    # Get other utilities (eGrid, PCL) but NOT NREL yet
    obs_com_other = other_elec.loc[(other_elec["sector"] == "Commercial") & (other_elec["data_source"] != "NREL")].copy()
    elec_com_observed = pd.concat([obs_com_other, obs_com_iou], ignore_index=True)
    
    # Only add NREL data for cities that have NO observed data for ANY year
    nrel_com = other_elec.loc[(other_elec["sector"] == "Commercial") & (other_elec["data_source"] == "NREL")].copy()
    if len(nrel_com) > 0:
        # Get list of geofips that have observed data (check by geofips, not just name)
        geofips_with_observed = set(elec_com_observed["geofips"].astype(str).str.zfill(7).unique())
        # Filter NREL to only geofips without any observed data
        nrel_com["geofips_str"] = nrel_com["geofips"].astype(str).str.zfill(7)
        nrel_com_filtered = nrel_com[~nrel_com["geofips_str"].isin(geofips_with_observed)].copy()
        nrel_com_filtered = nrel_com_filtered.drop(columns=["geofips_str"], errors="ignore")
        if len(nrel_com_filtered) > 0:
            elec_com_observed = pd.concat([elec_com_observed, nrel_com_filtered], ignore_index=True)

    # Extrapolate commercial by total_worker (place-level employee_data is 2005–2017; you may choose another denom)
    employee_place = employee_data.loc[employee_data["geography_type"] == "place", ["geofips", "year", "total_worker"]].copy()
    employee_place["geofips"] = _pad_geofips(employee_place["geofips"], 7)

    # Calculate user_average as total_kwh / total_worker for observed commercial data
    elec_com_observed = elec_com_observed.merge(
        employee_place[["geofips", "year", "total_worker"]], 
        on=["geofips", "year"], 
        how="left"
    )
    elec_com_observed["user_average"] = np.where(
        (elec_com_observed["total_kwh"].notna()) & 
        (elec_com_observed["total_worker"].notna()) & 
        (elec_com_observed["total_worker"] != 0),
        elec_com_observed["total_kwh"] / elec_com_observed["total_worker"],
        elec_com_observed["user_average"]  # Keep existing if calculation not possible
    )
    elec_com_observed = elec_com_observed.drop(columns=["total_worker"], errors="ignore")

    # Load county commercial data FIRST so we can use it for extrapolation ratios
    elec_county_com = pd.read_csv(paths.elec_county_com_cec_csv)
    
    # Format geofips: state should be "6", counties should be 4 digits
    elec_county_com["geofips"] = elec_county_com["geofips"].astype(str)
    # State geofips: convert "06" or "6" to "6"
    state_mask = (elec_county_com["geography_type"].str.lower() == "state") | (elec_county_com["geofips"] == "06") | (elec_county_com["geofips"] == "6")
    elec_county_com.loc[state_mask, "geofips"] = "6"
    # County geofips: format as 4 digits (e.g., "6001")
    county_mask = (elec_county_com["geography_type"].str.lower() == "county") & ~state_mask
    elec_county_com.loc[county_mask, "geofips"] = elec_county_com.loc[county_mask, "geofips"].str.lstrip("0")
    elec_county_com.loc[county_mask, "geofips"] = elec_county_com.loc[county_mask, "geofips"].apply(
        lambda x: x if x.startswith("6") and len(x) == 4 else ("6" + x.zfill(3) if len(x) <= 3 else x)
    )
    
    # First assign total_kwh before loading worker data
    elec_county_com = elec_county_com.assign(
        method_note="NA",
        county=elec_county_com["location_name"],
        total_kwh=elec_county_com["total_gwh"] * 1_000_000.0,
        state="California",
        geography_type="county",
        sector="Commercial",
    )
    
    # Load county worker data from Supabase
    try:
        from supabase_config import get_supabase_client
        supabase = get_supabase_client()
        county_worker_data = []
        page_size = 10000
        offset = 0
        while True:
            response = supabase.table('lodes_employees_workplace')\
                .select('geofips, year, total_worker')\
                .eq('geography_type', 'county')\
                .range(offset, offset + page_size - 1)\
                .execute()
            if not response.data or len(response.data) == 0:
                break
            county_worker_data.extend(response.data)
            offset += page_size
            if len(response.data) < page_size:
                break
        
        if county_worker_data:
            county_worker_df = pd.DataFrame(county_worker_data)
            # Format county geofips as 4 digits (e.g., "6001")
            county_worker_df["geofips"] = county_worker_df["geofips"].astype(str).str.lstrip("0")
            county_worker_df["geofips"] = county_worker_df["geofips"].apply(
                lambda x: x if x.startswith("6") and len(x) == 4 else ("6" + x.zfill(3) if len(x) <= 3 else x)
            )
            county_worker_df["year"] = pd.to_numeric(county_worker_df["year"], errors="coerce")
            elec_county_com["year"] = pd.to_numeric(elec_county_com["year"], errors="coerce")
            elec_county_com = elec_county_com.merge(
                county_worker_df[["geofips", "year", "total_worker"]],
                on=["geofips", "year"],
                how="left"
            )
            # Calculate user_average for county commercial data
            elec_county_com["user_average"] = np.where(
                (elec_county_com["total_kwh"].notna()) & 
                (elec_county_com["total_worker"].notna()) & 
                (elec_county_com["total_worker"] != 0),
                elec_county_com["total_kwh"] / elec_county_com["total_worker"],
                np.nan
            )
        else:
            elec_county_com["total_worker"] = np.nan
            elec_county_com["user_average"] = np.nan
    except Exception as e:
        print(f"Warning: Could not load county worker data from Supabase: {e}")
        elec_county_com["total_worker"] = np.nan
        elec_county_com["user_average"] = np.nan

    elec_com_observed = append_sdge_2021_synthetic_electricity_rows(
        elec_com_observed,
        ca_places,
        elec_county_com,
        employee_place,
        sector="Commercial",
        commercial=True,
    )

    elec_com_est = build_place_electricity_with_estimation(
        elec_com_observed,
        ca_places=ca_places,
        years=range(2005, 2025),
        denom=employee_place.rename(columns={"total_worker": "total_worker"}),
        denom_col="total_worker",
        county_data=elec_county_com,
    )

    # County CEC electricity (res/com) - already loaded above, but need to format for final output
    # elec_county_res already loaded and formatted above
    
    # Load county population from Supabase
    try:
        from supabase_config import get_supabase_client
        supabase = get_supabase_client()
        county_pop_data = []
        page_size = 10000
        offset = 0
        while True:
            response = supabase.table('population')\
                .select('geofips, location_name, year, population')\
                .eq('geography_type', 'County')\
                .range(offset, offset + page_size - 1)\
                .execute()
            if not response.data or len(response.data) == 0:
                break
            county_pop_data.extend(response.data)
            offset += page_size
            if len(response.data) < page_size:
                break
        
        if county_pop_data:
            county_pop_df = pd.DataFrame(county_pop_data)
            # Format county geofips as 4 digits (e.g., "6001", not "0606001")
            county_pop_df["geofips"] = county_pop_df["geofips"].astype(str).str.lstrip("0")
            county_pop_df["geofips"] = county_pop_df["geofips"].apply(
                lambda x: x if x.startswith("6") and len(x) == 4 else ("6" + x.zfill(3) if len(x) <= 3 else x)
            )
            county_pop_df["year"] = pd.to_numeric(county_pop_df["year"], errors="coerce")
            # Format elec_county_res geofips to match
            elec_county_res["geofips"] = elec_county_res["geofips"].astype(str).str.lstrip("0")
            elec_county_res["geofips"] = elec_county_res["geofips"].apply(
                lambda x: x if x.startswith("6") and len(x) == 4 else ("6" + x.zfill(3) if len(x) <= 3 else x)
            )
            elec_county_res = elec_county_res.merge(
                county_pop_df[["geofips", "year", "population"]],
                on=["geofips", "year"],
                how="left"
            )
            # Calculate user_average for county data (after total_kwh is set)
            pass  # Will calculate after total_kwh is assigned
        else:
            elec_county_res["population"] = np.nan
            elec_county_res["user_average"] = np.nan
    except Exception as e:
        print(f"Warning: Could not load county population from Supabase: {e}")
        elec_county_res["population"] = np.nan
        elec_county_res["user_average"] = np.nan
    
    elec_county_res = elec_county_res.assign(
        method_note="NA",
        county=elec_county_res["location_name"],
        total_kwh=elec_county_res["total_gwh"] * 1_000_000.0,
        state="California",
    )
    # Calculate user_average for county data if population exists
    if "population" in elec_county_res.columns:
        elec_county_res["user_average"] = np.where(
            (elec_county_res["total_kwh"].notna()) & 
            (elec_county_res["population"].notna()) & 
            (elec_county_res["population"] != 0),
            elec_county_res["total_kwh"] / elec_county_res["population"],
            elec_county_res.get("user_average", np.nan)
        )
    else:
        elec_county_res["user_average"] = np.nan
        elec_county_res["population"] = np.nan
    
    # County data already loaded above for extrapolation ratios
    # Format for final output
    elec_county_res = elec_county_res.loc[:, ["geofips", "location_name", "geography_type", "county", "year", "sector",
                                              "total_kwh", "population", "user_average", "data_source", "measurement", "method_note", "state"]]
    elec_county_com = elec_county_com.loc[:, ["geofips", "location_name", "geography_type", "county", "year", "sector",
                                              "total_kwh", "total_worker", "user_average", "data_source", "measurement", "method_note", "state"]]

    # Ensure elec_res_est has population column
    if "population" not in elec_res_est.columns:
        # Ensure geofips are in the same format (7-digit strings) for merging
        pop_place_merge = pop_place.copy()
        pop_place_merge["geofips"] = pop_place_merge["geofips"].astype(str).str.zfill(7)
        elec_res_est["geofips"] = elec_res_est["geofips"].astype(str).str.zfill(7)
        elec_res_est = elec_res_est.merge(
            pop_place_merge[["geofips", "year", "population"]],
            on=["geofips", "year"],
            how="left"
        )
    
    # Ensure elec_com_est has total_worker column
    if "total_worker" not in elec_com_est.columns:
        elec_com_est = elec_com_est.merge(
            employee_place[["geofips", "year", "total_worker"]],
            on=["geofips", "year"],
            how="left"
        )
    
    # Ensure both have the same columns before concatenating
    # Add missing columns to elec_county_res if needed
    if "population" not in elec_county_res.columns:
        elec_county_res["population"] = np.nan
    if "user_average" not in elec_county_res.columns:
        elec_county_res["user_average"] = np.nan
    
    # Ensure elec_res_est has all required columns
    required_cols = ["geofips", "location_name", "geography_type", "county", "year", "sector", 
                     "total_kwh", "population", "user_average", "data_source", "measurement", "method_note"]
    for col in required_cols:
        if col not in elec_res_est.columns:
            elec_res_est[col] = np.nan if col in ["population", "user_average"] else None
    
    # Ensure elec_res_est has population column before concatenating
    if "population" not in elec_res_est.columns:
        # Ensure geofips are in the same format (7-digit strings) for merging
        pop_place_merge = pop_place.copy()
        pop_place_merge["geofips"] = pop_place_merge["geofips"].astype(str).str.zfill(7)
        elec_res_est["geofips"] = elec_res_est["geofips"].astype(str).str.zfill(7)
        elec_res_est = elec_res_est.merge(
            pop_place_merge[["geofips", "year", "population"]],
            on=["geofips", "year"],
            how="left"
        )
    
    # Ensure population is in the final output columns
    # Concatenate in order: State (California), Counties, Cities
    # First, separate state rows from county rows
    elec_county_res_state = elec_county_res[elec_county_res["geography_type"].str.lower() == "state"].copy()
    elec_county_res_county = elec_county_res[elec_county_res["geography_type"].str.lower() == "county"].copy()

    elec_res_format = pd.concat(
        [
            elec_county_res_state.assign(geography_type=lambda d: d["geography_type"].astype(str).str.lower()),
            elec_county_res_county.assign(geography_type=lambda d: d["geography_type"].astype(str).str.lower()),
            elec_res_est.assign(state="California"),
        ],
        ignore_index=True
    )
    
    # Add state-level population data for California (geofips = "6")
    try:
        from supabase_config import get_supabase_client
        supabase = get_supabase_client()
        state_pop_data = []
        page_size = 10000
        offset = 0
        while True:
            response = supabase.table('population')\
                .select('geofips, location_name, year, population')\
                .eq('geography_type', 'State')\
                .eq('geofips', '6')\
                .range(offset, offset + page_size - 1)\
                .execute()
            if not response.data or len(response.data) == 0:
                break
            state_pop_data.extend(response.data)
            offset += page_size
            if len(response.data) < page_size:
                break
        
        if state_pop_data:
            state_pop_df = pd.DataFrame(state_pop_data)
            state_pop_df["geofips"] = state_pop_df["geofips"].astype(str)  # Keep as "6" (no leading zeros)
            state_pop_df["year"] = pd.to_numeric(state_pop_df["year"], errors="coerce")
            
            # Merge state population into state rows (geofips = "6" or 6)
            elec_res_format["geofips_str"] = elec_res_format["geofips"].astype(str)
            # Convert state geofips to "6" format (no leading zeros)
            state_mask = (elec_res_format["geography_type"].str.lower() == "state") | (elec_res_format["geofips_str"] == "6") | (elec_res_format["geofips_str"] == "0000006")
            elec_res_format.loc[state_mask, "geofips_str"] = "6"
            
            elec_res_format["year"] = pd.to_numeric(elec_res_format["year"], errors="coerce")
            elec_res_format = elec_res_format.merge(
                state_pop_df[["geofips", "year", "population"]].rename(columns={"population": "population_state"}),
                left_on=["geofips_str", "year"],
                right_on=["geofips", "year"],
                how="left"
            )
            # Update population for state rows
            state_rows_mask = (elec_res_format["geography_type"].str.lower() == "state") | (elec_res_format["geofips_str"] == "6")
            elec_res_format.loc[state_rows_mask, "population"] = elec_res_format.loc[state_rows_mask, "population_state"].fillna(elec_res_format.loc[state_rows_mask, "population"])
            elec_res_format = elec_res_format.drop(columns=["geofips_str", "population_state", "geofips_y"], errors="ignore")
            if "geofips_x" in elec_res_format.columns:
                elec_res_format = elec_res_format.rename(columns={"geofips_x": "geofips"})
            
            # Recalculate user_average for state rows with population
            state_rows_mask = (elec_res_format["geography_type"].str.lower() == "state") | (elec_res_format["geofips"].astype(str) == "6")
            elec_res_format.loc[state_rows_mask, "user_average"] = np.where(
                (elec_res_format.loc[state_rows_mask, "total_kwh"].notna()) & 
                (elec_res_format.loc[state_rows_mask, "population"].notna()) & 
                (elec_res_format.loc[state_rows_mask, "population"] != 0),
                elec_res_format.loc[state_rows_mask, "total_kwh"] / elec_res_format.loc[state_rows_mask, "population"],
                elec_res_format.loc[state_rows_mask, "user_average"]
            )
    except Exception as e:
        print(f"Warning: Could not load state population data from Supabase: {e}")
    
    # Ensure population column is included in final output (for place and county rows)
    if "population" not in elec_res_format.columns:
        elec_res_format["population"] = np.nan
    
    # Merge population for place rows that don't have it
    place_rows_mask = elec_res_format["geography_type"].str.lower() == "place"
    place_rows_no_pop = place_rows_mask & (elec_res_format["population"].isna() | (elec_res_format["population"] == 0))
    if place_rows_no_pop.any():
        pop_place_merge = pop_place.copy()
        pop_place_merge["geofips"] = pop_place_merge["geofips"].astype(str).str.zfill(7)
        elec_res_format.loc[place_rows_no_pop, "geofips"] = elec_res_format.loc[place_rows_no_pop, "geofips"].astype(str).str.zfill(7)
        elec_res_format_place = elec_res_format[place_rows_no_pop].merge(
            pop_place_merge[["geofips", "year", "population"]],
            on=["geofips", "year"],
            how="left",
            suffixes=("", "_new")
        )
        if "population_new" in elec_res_format_place.columns:
            elec_res_format.loc[place_rows_no_pop, "population"] = elec_res_format_place["population_new"].fillna(elec_res_format.loc[place_rows_no_pop, "population"])
    # Concatenate in order: State (California), Counties, Cities
    # First, separate state rows from county rows
    elec_county_com_state = elec_county_com[elec_county_com["geography_type"].str.lower() == "state"].copy()
    elec_county_com_county = elec_county_com[elec_county_com["geography_type"].str.lower() == "county"].copy()
    
    elec_com_format = pd.concat(
        [
            elec_county_com_state.assign(geography_type=lambda d: d["geography_type"].astype(str).str.lower()),
            elec_county_com_county.assign(geography_type=lambda d: d["geography_type"].astype(str).str.lower()),
            elec_com_est.assign(state="California"),
        ],
        ignore_index=True
    )
    
    # Add state-level worker data for California (geofips = "6")
    try:
        from supabase_config import get_supabase_client
        supabase = get_supabase_client()
        state_worker_data = []
        page_size = 10000
        offset = 0
        while True:
            response = supabase.table('lodes_employees_workplace')\
                .select('geofips, location_name, year, total_worker')\
                .eq('geography_type', 'state')\
                .eq('geofips', '6')\
                .range(offset, offset + page_size - 1)\
                .execute()
            if not response.data or len(response.data) == 0:
                break
            state_worker_data.extend(response.data)
            offset += page_size
            if len(response.data) < page_size:
                break
        
        if state_worker_data:
            state_worker_df = pd.DataFrame(state_worker_data)
            state_worker_df["geofips"] = state_worker_df["geofips"].astype(str)  # Keep as "6" (no leading zeros)
            state_worker_df["year"] = pd.to_numeric(state_worker_df["year"], errors="coerce")
            
            # Merge state worker data into state rows (geofips = "6" or 6)
            elec_com_format["geofips_str"] = elec_com_format["geofips"].astype(str)
            # Convert state geofips to "6" format (no leading zeros)
            state_mask = (elec_com_format["geography_type"].str.lower() == "state") | (elec_com_format["geofips_str"] == "6") | (elec_com_format["geofips_str"] == "0000006")
            elec_com_format.loc[state_mask, "geofips_str"] = "6"
            
            elec_com_format["year"] = pd.to_numeric(elec_com_format["year"], errors="coerce")
            elec_com_format = elec_com_format.merge(
                state_worker_df[["geofips", "year", "total_worker"]].rename(columns={"total_worker": "total_worker_state"}),
                left_on=["geofips_str", "year"],
                right_on=["geofips", "year"],
                how="left"
            )
            # Update total_worker for state rows
            state_rows_mask = (elec_com_format["geography_type"].str.lower() == "state") | (elec_com_format["geofips_str"] == "6")
            elec_com_format.loc[state_rows_mask, "total_worker"] = elec_com_format.loc[state_rows_mask, "total_worker_state"].fillna(elec_com_format.loc[state_rows_mask, "total_worker"])
            elec_com_format = elec_com_format.drop(columns=["geofips_str", "total_worker_state", "geofips_y"], errors="ignore")
            if "geofips_x" in elec_com_format.columns:
                elec_com_format = elec_com_format.rename(columns={"geofips_x": "geofips"})
            
            # Recalculate user_average for state rows with total_worker
            state_rows_mask = (elec_com_format["geography_type"].str.lower() == "state") | (elec_com_format["geofips"].astype(str) == "6")
            elec_com_format.loc[state_rows_mask, "user_average"] = np.where(
                (elec_com_format.loc[state_rows_mask, "total_kwh"].notna()) & 
                (elec_com_format.loc[state_rows_mask, "total_worker"].notna()) & 
                (elec_com_format.loc[state_rows_mask, "total_worker"] != 0),
                elec_com_format.loc[state_rows_mask, "total_kwh"] / elec_com_format.loc[state_rows_mask, "total_worker"],
                elec_com_format.loc[state_rows_mask, "user_average"]
            )
            
            # For state rows without worker data (years before LODES data starts), 
            # we can extrapolate backwards from the earliest available year
            state_rows_no_workers = elec_com_format[
                state_rows_mask & 
                ((elec_com_format["total_worker"].isna()) | (elec_com_format["total_worker"] == 0))
            ].copy()
            
            if len(state_rows_no_workers) > 0 and len(state_worker_df) > 0:
                # Get the earliest year with worker data
                earliest_year = state_worker_df["year"].min()
                earliest_worker_data = state_worker_df[state_worker_df["year"] == earliest_year]
                
                if len(earliest_worker_data) > 0:
                    earliest_workers = earliest_worker_data["total_worker"].iloc[0]
                    
                    # For years before the earliest available data, use linear extrapolation
                    # based on the trend from earliest to second earliest year
                    if len(state_worker_df) > 1:
                        second_earliest_year = state_worker_df["year"].nsmallest(2).iloc[1]
                        second_earliest_worker_data = state_worker_df[state_worker_df["year"] == second_earliest_year]
                        if len(second_earliest_worker_data) > 0:
                            second_earliest_workers = second_earliest_worker_data["total_worker"].iloc[0]
                            # Calculate annual growth rate
                            years_diff = second_earliest_year - earliest_year
                            if years_diff > 0:
                                growth_rate = (second_earliest_workers - earliest_workers) / years_diff
                                
                                # Apply backward extrapolation for missing years
                                for idx, row in state_rows_no_workers.iterrows():
                                    if pd.isna(row["total_worker"]) or row["total_worker"] == 0:
                                        if row["year"] < earliest_year:
                                            years_back = earliest_year - row["year"]
                                            extrapolated_workers = earliest_workers - (growth_rate * years_back)
                                            # Ensure positive values
                                            if extrapolated_workers > 0:
                                                elec_com_format.loc[idx, "total_worker"] = extrapolated_workers
                                                # Recalculate user_average
                                                if elec_com_format.loc[idx, "total_kwh"] is not None and not pd.isna(elec_com_format.loc[idx, "total_kwh"]):
                                                    elec_com_format.loc[idx, "user_average"] = elec_com_format.loc[idx, "total_kwh"] / extrapolated_workers
                    else:
                        # If only one year of data, use that value for all earlier years
                        for idx, row in state_rows_no_workers.iterrows():
                            if pd.isna(row["total_worker"]) or row["total_worker"] == 0:
                                if row["year"] < earliest_year:
                                    elec_com_format.loc[idx, "total_worker"] = earliest_workers
                                    # Recalculate user_average
                                    if elec_com_format.loc[idx, "total_kwh"] is not None and not pd.isna(elec_com_format.loc[idx, "total_kwh"]):
                                        elec_com_format.loc[idx, "user_average"] = elec_com_format.loc[idx, "total_kwh"] / earliest_workers
                    
                    # Also fill in 2023 if missing (forward extrapolation)
                    state_2023_rows = elec_com_format[
                        state_rows_mask & 
                        (elec_com_format["year"] == 2023) &
                        ((elec_com_format["total_worker"].isna()) | (elec_com_format["total_worker"] == 0))
                    ]
                    
                    if len(state_2023_rows) > 0 and len(state_worker_df) > 0:
                        # Get the latest year with worker data
                        latest_year = state_worker_df["year"].max()
                        latest_worker_data = state_worker_df[state_worker_df["year"] == latest_year]
                        
                        if len(latest_worker_data) > 0:
                            latest_workers = latest_worker_data["total_worker"].iloc[0]
                            
                            # If we have at least 2 years, calculate growth rate for forward extrapolation
                            if len(state_worker_df) > 1:
                                second_latest_year = state_worker_df["year"].nlargest(2).iloc[1]
                                second_latest_worker_data = state_worker_df[state_worker_df["year"] == second_latest_year]
                                if len(second_latest_worker_data) > 0:
                                    second_latest_workers = second_latest_worker_data["total_worker"].iloc[0]
                                    # Calculate annual growth rate
                                    years_diff = latest_year - second_latest_year
                                    if years_diff > 0:
                                        growth_rate = (latest_workers - second_latest_workers) / years_diff
                                        
                                        # Apply forward extrapolation for 2023
                                        for idx, row in state_2023_rows.iterrows():
                                            if pd.isna(row["total_worker"]) or row["total_worker"] == 0:
                                                years_forward = 2023 - latest_year
                                                extrapolated_workers = latest_workers + (growth_rate * years_forward)
                                                # Ensure positive values
                                                if extrapolated_workers > 0:
                                                    elec_com_format.loc[idx, "total_worker"] = extrapolated_workers
                                                    # Recalculate user_average
                                                    if elec_com_format.loc[idx, "total_kwh"] is not None and not pd.isna(elec_com_format.loc[idx, "total_kwh"]):
                                                        elec_com_format.loc[idx, "user_average"] = elec_com_format.loc[idx, "total_kwh"] / extrapolated_workers
                            else:
                                # If only one year of data, use that value for 2023
                                for idx, row in state_2023_rows.iterrows():
                                    if pd.isna(row["total_worker"]) or row["total_worker"] == 0:
                                        elec_com_format.loc[idx, "total_worker"] = latest_workers
                                        # Recalculate user_average
                                        if elec_com_format.loc[idx, "total_kwh"] is not None and not pd.isna(elec_com_format.loc[idx, "total_kwh"]):
                                            elec_com_format.loc[idx, "user_average"] = elec_com_format.loc[idx, "total_kwh"] / latest_workers
    except Exception as e:
        print(f"Warning: Could not load state worker data from Supabase: {e}")
    
    # Ensure total_worker column is included in final output (for place and county rows)
    if "total_worker" not in elec_com_format.columns:
        elec_com_format["total_worker"] = np.nan

    # Canonical geofips (strip leading zeros) so PK matches Supabase / population joins.
    _pk = ["geofips", "year", "sector", "geography_type"]
    elec_res_format = elec_res_format.copy()
    elec_com_format = elec_com_format.copy()
    elec_res_format["geofips"] = canonical_geofips_series(elec_res_format["geofips"])
    elec_com_format["geofips"] = canonical_geofips_series(elec_com_format["geofips"])
    elec_res_format = elec_res_format.drop_duplicates(_pk, keep="last")
    elec_com_format = elec_com_format.drop_duplicates(_pk, keep="last")

    # Final commercial export shaping: drop legacy model column only (keep user_average for DB)
    elec_com_format = elec_com_format.drop(columns=["proposed_model"], errors="ignore")
    if "intensity" in elec_com_format.columns:
        elec_com_format = elec_com_format.rename(columns={"intensity": "worker_intensity"})

    assert elec_res_format.groupby(["geofips", "year", "sector", "geography_type"]).size().max() == 1
    assert elec_com_format.groupby(["geofips", "year", "sector", "geography_type"]).size().max() == 1

    # SDGE 2021 synthetic rows are filled after observed/estimated tagging; keep measurement extrapolated for DB/UI.
    _sdge_2021_syn = (
        elec_res_format["method_note"].astype(str).str.contains("SDGE 2021 synthetic", case=False, na=False)
    )
    elec_res_format.loc[_sdge_2021_syn, "measurement"] = "extrapolated"
    _sdge_2021_syn_c = (
        elec_com_format["method_note"].astype(str).str.contains("SDGE 2021 synthetic", case=False, na=False)
    )
    elec_com_format.loc[_sdge_2021_syn_c, "measurement"] = "extrapolated"

    if supabase:
        _upload_elec_format_tables_to_supabase(elec_res_format, elec_com_format)

    if write_csv:
        elec_res_format.to_csv(paths.out_dir / "db.elec_res_format.csv", index=False)
        elec_com_format.to_csv(paths.out_dir / "db.elec_com_format.csv", index=False)

    # --- Natural Gas ---
    socalgas = load_socalgas(paths)
    ng_res_obs = build_place_ng(pge, socalgas, ca_places, sector_code="RES", sector_name="Residential")
    ng_com_obs = build_place_ng(pge, socalgas, ca_places, sector_code="COM", sector_name="Commercial")
    nrel_ng = build_nrel_natural_gas(paths, ca_places)

    # Match electricity behavior: only inject NREL 2016 rows for geofips
    # that have no observed IOU gas years at all.
    if len(nrel_ng) > 0:
        nrel_ng_res = nrel_ng[nrel_ng["sector"] == "Residential"].copy()
        if len(nrel_ng_res) > 0:
            ng_res_obs_geofips = set(ng_res_obs["geofips"].astype(str).str.zfill(7).unique())
            nrel_ng_res["geofips_str"] = nrel_ng_res["geofips"].astype(str).str.zfill(7)
            nrel_ng_res = nrel_ng_res[~nrel_ng_res["geofips_str"].isin(ng_res_obs_geofips)].drop(columns=["geofips_str"], errors="ignore")
            if len(nrel_ng_res) > 0:
                ng_res_obs = pd.concat([ng_res_obs, nrel_ng_res], ignore_index=True)

        nrel_ng_com = nrel_ng[nrel_ng["sector"] == "Commercial"].copy()
        if len(nrel_ng_com) > 0:
            ng_com_obs_geofips = set(ng_com_obs["geofips"].astype(str).str.zfill(7).unique())
            nrel_ng_com["geofips_str"] = nrel_ng_com["geofips"].astype(str).str.zfill(7)
            nrel_ng_com = nrel_ng_com[~nrel_ng_com["geofips_str"].isin(ng_com_obs_geofips)].drop(columns=["geofips_str"], errors="ignore")
            if len(nrel_ng_com) > 0:
                ng_com_obs = pd.concat([ng_com_obs, nrel_ng_com], ignore_index=True)

    ng_res_est = build_place_ng_with_extrapolation(
        ng_res_obs,
        ca_places=ca_places,
        years=range(2005, 2025),
        denom=pop_place,
        denom_col="population",
    )
    # Load county CEC gas first so county totals can feed NG commercial M3/M4.
    ng_county_com = pd.read_csv(paths.gas_county_com_cec_csv)
    ng_county_com = ng_county_com.assign(
        method_note="NA",
        county=ng_county_com["location_name"],
        total_therms=ng_county_com["MMTherms"] * 1_000_000.0,
    )
    ng_county_com = ng_county_com.loc[:, ["geofips", "location_name", "geography_type", "county", "year", "sector",
                                          "total_therms", "data_source", "measurement", "method_note"]]

    # commercial denom: employees (place), using model-stack + averaged passing models
    ng_com_est = build_place_ng_with_extrapolation(
        ng_com_obs,
        ca_places=ca_places,
        years=range(2005, 2025),
        denom=employee_place.rename(columns={"total_worker": "total_worker"}),
        denom_col="total_worker",
        county_data=ng_county_com,
    )

    # county CEC gas
    ng_county_res = pd.read_csv(paths.gas_county_res_cec_csv)
    ng_county_res = ng_county_res.assign(
        method_note="NA",
        county=ng_county_res["location_name"],
        total_therms=ng_county_res["MMTherms"] * 1_000_000.0,
    )
    ng_county_res = ng_county_res.loc[:, ["geofips", "location_name", "geography_type", "county", "year", "sector",
                                          "total_therms", "data_source", "measurement", "method_note"]]

    ng_res_format = pd.concat([ng_county_res, ng_res_est], ignore_index=True)
    ng_com_format = pd.concat([ng_county_com, ng_com_est], ignore_index=True)

    # Align commercial NG output schema with commercial electricity model outputs.
    ng_com_format = ng_com_format.drop(columns=["proposed_model"], errors="ignore")
    if "intensity" in ng_com_format.columns:
        ng_com_format = ng_com_format.rename(columns={"intensity": "worker_intensity"})

    ng_res_format = ng_res_format.copy()
    ng_com_format = ng_com_format.copy()
    ng_res_format["geofips"] = canonical_geofips_series(ng_res_format["geofips"])
    ng_com_format["geofips"] = canonical_geofips_series(ng_com_format["geofips"])
    ng_res_format = ng_res_format.drop_duplicates(_pk, keep="last")
    ng_com_format = ng_com_format.drop_duplicates(_pk, keep="last")

    if write_csv:
        ng_res_format.to_csv(paths.out_dir / "ng_ious_res_format.csv", index=False)
        ng_com_format.to_csv(paths.out_dir / "ng_ious_com_format.csv", index=False)
        ng_com_format.to_csv(paths.out_dir / "ng_com_format.csv", index=False)

    print("Done.", "CSV ->", paths.out_dir if write_csv else "(no CSV)", "| Supabase elec:", bool(supabase))


if __name__ == "__main__":
    import argparse
    import os

    _cli = argparse.ArgumentParser(description="Electricity + IOU NG pipeline; optional CSV + Supabase.")
    _cli.add_argument("--no-csv", action="store_true", help="Do not write CSV files.")
    _cli.add_argument("--no-supabase", action="store_true", help="Do not upsert electricity tables to Supabase.")
    _args = _cli.parse_args()

    # Google Drive base path
    base = Path.home() / "Library/CloudStorage/GoogleDrive-cmjones@berkeley.edu/Shared drives/climateplans/raw_data"
    eia861 = Path(
        os.environ.get(
            "EIA861_DATA_DIR",
            str(
                Path.home()
                / "Library/CloudStorage/GoogleDrive-cmjones@berkeley.edu/Shared drives/climateplans3/raw_data/buildings/eia-861"
            ),
        )
    ).expanduser()

    PATHS = Paths(
        relationship_trct_place_20=base / "geographic_data/relationship_files/relationship_trct_place_20.csv",


        pge_iou_xlsx=base / "energy/IOUs/pge_2023_2024_rn1609341524.xlsx",
        pge_iou_xlsx_historical=base / "energy/IOUs/BERKLEY_rn2987026737_OUTPUT.xlsx",
        sce_annual_usage_xlsx=base / "energy/IOUs/UCB_SCE_Aggregated_Annual_Usage_Data.xlsx",
        sdge_elec_gas_xlsx=base / "energy/IOUs/SDGE_ELEC_GAS_CONSM_APR2021_THRU_DEC2023.xlsx",

        other_cities_xlsx=base / "energy/POUs/other_cities.xlsx",
        db_egrid_utilities_xlsx=base / "energy/supplementary_data/eGrid_utility_database.xlsx",
        pcl_results_xlsx=base / "energy/supplementary_data/PCLC_results_version2.xlsx",
        nrel_city_profiles_xlsx=base / "energy/NREL/NREL 2016 Energy and Transportation Profiles by City.xlsx",

        elec_county_res_cec_csv=base / "energy/CEC/elec_county_res_cec.csv",
        elec_county_com_cec_csv=base / "energy/CEC/elec_county_com_cec.csv",
        gas_county_res_cec_csv=base / "energy/CEC/gas_county_res_cec.csv",
        gas_county_com_cec_csv=base / "energy/CEC/gas_county_com_cec.csv",

        socalgas_city_xlsx=base / "energy/IOUs/SoCalGas_2021_2024_correct.xlsx",

        out_dir=Path(__file__).parent / "data/energy_output",
        eia861_data_dir=eia861,
    )

    main(PATHS, write_csv=not _args.no_csv, supabase=not _args.no_supabase)
