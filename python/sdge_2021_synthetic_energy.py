"""
Synthetic 2021 place-level rows for SDG&E cities (electricity + natural gas).

SDG&E extracts omit reliable full-year 2021 totals. We drop raw 2021 IOU rows in the
pipelines and insert one row per (geofips, 2021, sector) with:

  total = 0.5 * (population_scaling + county_yoy_scaling)

anchored to the earliest available post-2021 observed year (then 2023, 2020, 2019).

County YoY uses CEC county panels (same frames as build_place_* county_data).
"""

from __future__ import annotations

import logging
from typing import Iterable, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TARGET_YEAR = 2021
DEFAULT_ANCHOR_YEARS: Tuple[int, ...] = (2022, 2023, 2020, 2019)


def _county_geofips4_from_place_cty(cty: object) -> str:
    """Align place `cty` (5-digit padded county FIPS) with county panel geofips (e.g. 6073)."""
    s = str(cty).strip().replace(".0", "")
    s = s.lstrip("0") or "0"
    if s.startswith("6") and len(s) == 4:
        return s
    if len(s) <= 3:
        return "6" + s.zfill(3)
    if len(s) >= 4 and s.startswith("6"):
        return s[-4:] if len(s) > 4 else s
    return s


def _sdge_place_geofips7(observed: pd.DataFrame) -> set[str]:
    if observed.empty or "data_source" not in observed.columns:
        return set()
    m = observed["data_source"].astype(str).str.upper().str.contains("SDGE", na=False)
    if "geofips" not in observed.columns:
        return set()
    out = (
        observed.loc[m, "geofips"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
        .map(lambda x: str(x).lstrip("0") or "0")
    )
    return set(out.unique())


def _lookup_county_totals(
    county_df: pd.DataFrame,
    county_geofips4: str,
    value_col: str,
    years: Iterable[int],
) -> dict[int, float]:
    if county_df is None or len(county_df) == 0 or value_col not in county_df.columns:
        return {}
    cdf = county_df.copy()
    if "geography_type" in cdf.columns:
        cdf = cdf[cdf["geography_type"].astype(str).str.lower() == "county"].copy()
    cdf["geofips"] = cdf["geofips"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    cdf["_cg4"] = cdf["geofips"].map(_county_geofips4_from_place_cty)
    cdf["year"] = pd.to_numeric(cdf["year"], errors="coerce")
    sub = cdf[cdf["_cg4"] == county_geofips4]
    out: dict[int, float] = {}
    for y in years:
        rows = sub[sub["year"] == y]
        if rows.empty:
            continue
        v = float(pd.to_numeric(rows[value_col], errors="coerce").iloc[0])
        if np.isfinite(v) and v > 0:
            out[int(y)] = v
    return out


def _drop_existing_target_year(
    observed: pd.DataFrame,
    geofips_set: set[str],
    year: int,
    sector: str,
    geofips_col: str = "geofips",
) -> pd.DataFrame:
    if not geofips_set:
        return observed
    g = observed[geofips_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    gnorm = g.map(lambda x: str(x).lstrip("0") or "0")
    kill = gnorm.isin(geofips_set) & (pd.to_numeric(observed["year"], errors="coerce") == year)
    if sector and "sector" in observed.columns:
        kill &= observed["sector"].astype(str) == sector
    if not kill.any():
        return observed
    return observed.loc[~kill].copy()


def _anchor_city_value(
    sub: pd.DataFrame,
    value_col: str,
    anchor_years: Tuple[int, ...],
) -> tuple[int, float] | None:
    """Pick first anchor year with utility-observed positive total."""
    for ay in anchor_years:
        r = sub[pd.to_numeric(sub["year"], errors="coerce") == ay]
        if r.empty:
            continue
        obs = r[
            (r["measurement"].astype(str).str.lower() == "observed")
            & pd.to_numeric(r[value_col], errors="coerce").notna()
            & (pd.to_numeric(r[value_col], errors="coerce") > 0)
        ]
        if len(obs):
            return int(ay), float(obs.iloc[0][value_col])
    return None


def _geofips_storage_from_subseries(sub: pd.DataFrame, g_norm: str) -> str:
    if len(sub):
        return str(sub.iloc[0]["geofips"]).strip().replace(".0", "")
    return str(g_norm).strip().replace(".0", "")


def append_sdge_2021_synthetic_electricity_rows(
    observed: pd.DataFrame,
    ca_places: pd.DataFrame,
    county_df: pd.DataFrame,
    denom_long: pd.DataFrame,
    *,
    sector: str,
    commercial: bool,
    anchor_years: Tuple[int, ...] = DEFAULT_ANCHOR_YEARS,
) -> pd.DataFrame:
    """
    Insert / replace 2021 rows for SDG&E cities (residential or commercial electricity).

    `denom_long` has columns geofips, year, population OR total_worker.
    `county_df` has county-level totals in `total_kwh` (CEC merged).
    """
    value_col = "total_kwh"
    denom_col = "total_worker" if commercial else "population"
    if observed.empty:
        return observed

    sdge_geo = _sdge_place_geofips7(observed)
    if not sdge_geo:
        return observed

    out = _drop_existing_target_year(observed, sdge_geo, TARGET_YEAR, sector)
    places = ca_places.loc[:, ["stplc", "stplcname", "cty", "ctyname"]].drop_duplicates().copy()
    places["geofips"] = places["stplc"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    places["geofips_norm"] = places["geofips"].map(lambda x: str(x).lstrip("0") or "0")
    places["county_geofips4"] = places["cty"].map(_county_geofips4_from_place_cty)

    dlong = denom_long.copy()
    dlong["geofips_norm"] = dlong["geofips"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    dlong["geofips_norm"] = dlong["geofips_norm"].map(lambda x: str(x).lstrip("0") or "0")
    dlong["year"] = pd.to_numeric(dlong["year"], errors="coerce")

    rows: list[dict] = []
    for g in sdge_geo:
        sub = out[
            (out["geofips"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).map(lambda x: str(x).lstrip("0") or "0") == g)
            & (out["sector"].astype(str) == sector)
        ]
        anch = _anchor_city_value(sub, value_col, anchor_years)
        if anch is None:
            continue
        anchor_y, anchor_kwh = anch
        pr = places[places["geofips_norm"] == g]
        if pr.empty:
            continue
        county4 = str(pr.iloc[0]["county_geofips4"])
        loc = str(pr.iloc[0]["stplcname"])
        county_name = str(pr.iloc[0]["ctyname"])

        ctot = _lookup_county_totals(county_df, county4, value_col, (TARGET_YEAR, anchor_y))
        c_tgt = ctot.get(TARGET_YEAR)
        c_anc = ctot.get(anchor_y)
        if c_tgt is None or c_anc is None or c_anc <= 0 or c_tgt <= 0:
            county_ratio = np.nan
        else:
            county_ratio = c_tgt / c_anc

        d_sub = dlong[dlong["geofips_norm"] == g]
        pop_a = d_sub[d_sub["year"] == anchor_y][denom_col]
        pop_t = d_sub[d_sub["year"] == TARGET_YEAR][denom_col]
        pa = float(pd.to_numeric(pop_a, errors="coerce").iloc[0]) if len(pop_a) else float("nan")
        pt = float(pd.to_numeric(pop_t, errors="coerce").iloc[0]) if len(pop_t) else float("nan")
        if np.isfinite(pa) and np.isfinite(pt) and pa > 0 and pt > 0:
            pop_model = anchor_kwh * (pt / pa)
        else:
            pop_model = float("nan")

        if np.isfinite(county_ratio):
            county_model = anchor_kwh * county_ratio
        else:
            county_model = float("nan")

        if np.isfinite(pop_model) and np.isfinite(county_model):
            total = 0.5 * (pop_model + county_model)
        elif np.isfinite(pop_model):
            total = pop_model
        elif np.isfinite(county_model):
            total = county_model
        else:
            continue

        denom_v = pt if denom_col == "population" else (
            float(pd.to_numeric(d_sub[d_sub["year"] == TARGET_YEAR][denom_col], errors="coerce").iloc[0])
            if len(d_sub[d_sub["year"] == TARGET_YEAR])
            else float("nan")
        )
        g_store = _geofips_storage_from_subseries(sub, g)
        if commercial:
            tw = denom_v
            ua = total / tw if np.isfinite(tw) and tw > 0 else np.nan
            row = {
                "geofips": g_store,
                "location_name": loc,
                "geography_type": "city",
                "county": county_name,
                "year": TARGET_YEAR,
                "sector": sector,
                "total_kwh": total,
                "total_worker": tw if np.isfinite(tw) else None,
                "user_average": ua if np.isfinite(ua) else None,
                "data_source": "SDGE",
                "measurement": "extrapolated",
                "method_note": "SDGE 2021 synthetic: avg(worker scaling, county commercial YoY vs anchor)",
            }
        else:
            pop_row = pt if np.isfinite(pt) else None
            ua = total / pop_row if pop_row and pop_row > 0 else np.nan
            row = {
                "geofips": g_store,
                "location_name": loc,
                "geography_type": "city",
                "county": county_name,
                "year": TARGET_YEAR,
                "sector": sector,
                "total_kwh": total,
                "population": pop_row,
                "user_average": ua if np.isfinite(ua) else None,
                "data_source": "SDGE",
                "measurement": "extrapolated",
                "method_note": "SDGE 2021 synthetic: avg(population scaling, county YoY vs anchor)",
            }
        rows.append(row)

    if not rows:
        return out
    add = pd.DataFrame(rows)
    merged = pd.concat([out, add], ignore_index=True)
    logger.info("SDGE 2021 synthetic electricity: added %s rows (%s)", len(add), sector)
    return merged


def _ng_geofips_norm_series(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .map(lambda x: str(x).lstrip("0") or "0")
    )


def append_sdge_2021_synthetic_ng_before_interp(
    ng_before_interp: pd.DataFrame,
    ca_places_list: pd.DataFrame,
    county_data: pd.DataFrame,
    denom_long: pd.DataFrame,
    *,
    sector: str,
    anchor_years: Tuple[int, ...] = DEFAULT_ANCHOR_YEARS,
) -> pd.DataFrame:
    """Insert 2021 synthetic rows into NG place panel before year-span interpolation."""
    value_col = "total_therms"
    commercial = sector.lower().startswith("com")
    denom_col = "total_worker" if commercial else "population"

    sdge_geo = _sdge_place_geofips7(ng_before_interp)
    if not sdge_geo:
        return ng_before_interp

    out = _drop_existing_target_year(ng_before_interp, sdge_geo, TARGET_YEAR, sector)

    places = ca_places_list.loc[:, ["stplc", "stplcname", "cty", "ctyname"]].drop_duplicates().copy()
    places["geofips"] = places["stplc"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    places["geofips_norm"] = places["geofips"].map(lambda x: str(x).lstrip("0") or "0")
    places["county_geofips4"] = places["cty"].map(_county_geofips4_from_place_cty)

    dlong = denom_long.copy()
    dlong["geofips_norm"] = _ng_geofips_norm_series(dlong["geofips"])
    dlong["year"] = pd.to_numeric(dlong["year"], errors="coerce")

    rows: list[dict] = []
    for g in sdge_geo:
        sub = out[
            (_ng_geofips_norm_series(out["geofips"]) == g)
            & (out["sector"].astype(str) == sector)
        ]
        anch = _anchor_city_value(sub, value_col, anchor_years)
        if anch is None:
            continue
        anchor_y, anchor_th = anch
        pr = places[places["geofips_norm"] == g]
        if pr.empty:
            continue
        county4 = str(pr.iloc[0]["county_geofips4"])
        loc = str(pr.iloc[0]["stplcname"])
        county_name = str(pr.iloc[0]["ctyname"])

        ctot = _lookup_county_totals(county_data, county4, value_col, (TARGET_YEAR, anchor_y))
        c_tgt = ctot.get(TARGET_YEAR)
        c_anc = ctot.get(anchor_y)
        if c_tgt is None or c_anc is None or c_anc <= 0 or c_tgt <= 0:
            county_ratio = np.nan
        else:
            county_ratio = c_tgt / c_anc

        d_sub = dlong[dlong["geofips_norm"] == g]
        pop_a = d_sub[d_sub["year"] == anchor_y][denom_col]
        pop_t = d_sub[d_sub["year"] == TARGET_YEAR][denom_col]
        pa = float(pd.to_numeric(pop_a, errors="coerce").iloc[0]) if len(pop_a) else float("nan")
        pt = float(pd.to_numeric(pop_t, errors="coerce").iloc[0]) if len(pop_t) else float("nan")
        if np.isfinite(pa) and np.isfinite(pt) and pa > 0 and pt > 0:
            pop_model = anchor_th * (pt / pa)
        else:
            pop_model = float("nan")

        if np.isfinite(county_ratio):
            county_model = anchor_th * county_ratio
        else:
            county_model = float("nan")

        if np.isfinite(pop_model) and np.isfinite(county_model):
            total = 0.5 * (pop_model + county_model)
        elif np.isfinite(pop_model):
            total = pop_model
        elif np.isfinite(county_model):
            total = county_model
        else:
            continue

        tw = (
            float(pd.to_numeric(d_sub[d_sub["year"] == TARGET_YEAR][denom_col], errors="coerce").iloc[0])
            if commercial and len(d_sub[d_sub["year"] == TARGET_YEAR])
            else float("nan")
        )
        pp = (
            float(pd.to_numeric(d_sub[d_sub["year"] == TARGET_YEAR][denom_col], errors="coerce").iloc[0])
            if not commercial and len(d_sub[d_sub["year"] == TARGET_YEAR])
            else float("nan")
        )

        g_store = _geofips_storage_from_subseries(sub, g)
        if commercial:
            ua = total / tw if np.isfinite(tw) and tw > 0 else np.nan
            # Omit total_worker — merged from employee_data later (same as residential/population).
            rows.append(
                {
                    "geofips": g_store,
                    "location_name": loc,
                    "geography_type": "place",
                    "county": county_name,
                    "year": TARGET_YEAR,
                    "sector": sector,
                    "total_therms": total,
                    "user_average": ua if np.isfinite(ua) else np.nan,
                    "data_source": "SDGE",
                    "measurement": "extrapolated",
                    "method_note": "SDGE 2021 synthetic: avg(worker scaling, county commercial YoY vs anchor)",
                }
            )
        else:
            ua = total / pp if np.isfinite(pp) and pp > 0 else np.nan
            # Do not set `population` here — NG pipeline merges ca_pop_place later; an early column breaks merge/denom_col.
            rows.append(
                {
                    "geofips": g_store,
                    "location_name": loc,
                    "geography_type": "place",
                    "county": county_name,
                    "year": TARGET_YEAR,
                    "sector": sector,
                    "total_therms": total,
                    "user_average": ua if np.isfinite(ua) else np.nan,
                    "data_source": "SDGE",
                    "measurement": "extrapolated",
                    "method_note": "SDGE 2021 synthetic: avg(population scaling, county YoY vs anchor)",
                }
            )

    if not rows:
        return out
    add = pd.DataFrame(rows)
    merged = pd.concat([out, add], ignore_index=True)
    merged = merged.drop_duplicates(subset=["geofips", "year", "sector"], keep="last")
    logger.info("SDGE 2021 synthetic NG: added %s rows (%s)", len(add), sector)
    return merged
