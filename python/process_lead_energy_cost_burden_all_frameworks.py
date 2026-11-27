#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd


FRAMEWORK_CONFIG = [
    ("AMI", "AMI150", "CA AMI Census Tracts 2022.csv"),
    ("FPL", "FPL150", "CA FPL Census Tracts 2022.csv"),
    ("LLSI", "LLSI", "CA LLSI Census Tracts 2022.csv"),
    ("SMI", "SMI60", "CA SMI Census Tracts 2022.csv"),
]


def _clean_int_like_string(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    if s == "":
        return ""
    if re.fullmatch(r"\d+\.0+", s):
        s = s.split(".", 1)[0]
    s = re.sub(r"[^\d]", "", s)
    return s


def _strip_leading_zeros_keep_one(s: str) -> str:
    s = str(s).strip()
    s2 = re.sub(r"^0+", "", s)
    return s2 if s2 != "" else "0"


def _to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def build_framework_tract(df: pd.DataFrame, framework: str, band_col: str, year: int) -> pd.DataFrame:
    required = ["STATE", "FIP", band_col, "UNITS", "HINCP*UNITS", "ELEP*UNITS", "GASP*UNITS", "FULP*UNITS"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"[{framework}] Missing required columns: {missing}")

    state_num = _to_num(df["STATE"])
    df = df.loc[state_num == 6].copy()

    tract_geoid_11 = df["FIP"].map(_clean_int_like_string).map(lambda s: s.zfill(11) if s else "")
    out = pd.DataFrame(
        {
            "framework": framework,
            "income_band": df[band_col].astype(str).str.strip(),
            "tract_geoid_11": tract_geoid_11,
            "units": _to_num(df["UNITS"]),
            "total_income": _to_num(df["HINCP*UNITS"]),
            "total_electricity_cost": _to_num(df["ELEP*UNITS"]),
            "total_utility_gas_cost": _to_num(df["GASP*UNITS"]),
            "total_other_fuel_cost": _to_num(df["FULP*UNITS"]),
        }
    )
    out = out.loc[out["tract_geoid_11"].ne("")].copy()
    out["total_energy_cost"] = (
        out["total_electricity_cost"].fillna(0)
        + out["total_utility_gas_cost"].fillna(0)
        + out["total_other_fuel_cost"].fillna(0)
    )

    grouped = (
        out.groupby(["framework", "income_band", "tract_geoid_11"], as_index=False)[
            [
                "units",
                "total_income",
                "total_energy_cost",
                "total_electricity_cost",
                "total_utility_gas_cost",
                "total_other_fuel_cost",
            ]
        ]
        .sum(min_count=1)
        .copy()
    )
    grouped["geofips"] = grouped["tract_geoid_11"].map(_strip_leading_zeros_keep_one)
    grouped["geography_type"] = "tract"
    grouped["year"] = year
    grouped["energy_burden_pct_income"] = np.where(
        grouped["total_income"] > 0, 100.0 * grouped["total_energy_cost"] / grouped["total_income"], np.nan
    )
    grouped["county_geoid_5"] = grouped["tract_geoid_11"].str.slice(0, 5)
    grouped["county_geofips"] = grouped["county_geoid_5"].map(_strip_leading_zeros_keep_one)
    return grouped


def rollup_county(tract_df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        tract_df.groupby(["framework", "income_band", "year", "county_geofips"], as_index=False)[
            [
                "units",
                "total_income",
                "total_energy_cost",
                "total_electricity_cost",
                "total_utility_gas_cost",
                "total_other_fuel_cost",
            ]
        ]
        .sum(min_count=1)
        .copy()
    )
    grouped = grouped.rename(columns={"county_geofips": "geofips"})
    grouped["geography_type"] = "county"
    grouped["energy_burden_pct_income"] = np.where(
        grouped["total_income"] > 0, 100.0 * grouped["total_energy_cost"] / grouped["total_income"], np.nan
    )
    return grouped


def rollup_place(tract_df: pd.DataFrame, relationship_csv: Path) -> pd.DataFrame:
    rel = pd.read_csv(relationship_csv, dtype=str)
    rel.columns = rel.columns.str.strip()
    trct_col = next((c for c in ("trct", "TRCT", "tract", "TRACT") if c in rel.columns), None)
    place_col = next((c for c in ("stplc", "STPLC", "place", "PLACE") if c in rel.columns), None)
    pct_col = next((c for c in ("TRCTPOPPCT", "trctpoppct") if c in rel.columns), None)
    if trct_col is None or place_col is None or pct_col is None:
        raise ValueError("relationship_trct_place file must include trct, stplc, TRCTPOPPCT columns")

    rel2 = rel[[trct_col, place_col, pct_col]].rename(
        columns={trct_col: "tract_geoid_11", place_col: "place_geoid", pct_col: "TRCTPOPPCT"}
    )
    rel2["tract_geoid_11"] = rel2["tract_geoid_11"].map(_clean_int_like_string).map(lambda s: s.zfill(11) if s else "")
    rel2["place_geoid"] = rel2["place_geoid"].map(_clean_int_like_string)
    rel2["weight"] = pd.to_numeric(rel2["TRCTPOPPCT"], errors="coerce") / 100.0
    rel2 = rel2.dropna(subset=["weight"])
    rel2 = rel2.loc[(rel2["tract_geoid_11"].ne("")) & (rel2["place_geoid"].ne(""))].copy()

    merged = tract_df.merge(rel2[["tract_geoid_11", "place_geoid", "weight"]], on="tract_geoid_11", how="inner")
    for c in [
        "units",
        "total_income",
        "total_energy_cost",
        "total_electricity_cost",
        "total_utility_gas_cost",
        "total_other_fuel_cost",
    ]:
        merged[c] = pd.to_numeric(merged[c], errors="coerce") * merged["weight"]

    grouped = (
        merged.groupby(["framework", "income_band", "year", "place_geoid"], as_index=False)[
            [
                "units",
                "total_income",
                "total_energy_cost",
                "total_electricity_cost",
                "total_utility_gas_cost",
                "total_other_fuel_cost",
            ]
        ]
        .sum(min_count=1)
        .copy()
    )
    grouped["geofips"] = grouped["place_geoid"].map(_strip_leading_zeros_keep_one)
    grouped["geography_type"] = "place"
    grouped["energy_burden_pct_income"] = np.where(
        grouped["total_income"] > 0, 100.0 * grouped["total_energy_cost"] / grouped["total_income"], np.nan
    )
    return grouped


def standardize_columns(df: pd.DataFrame, include_county_geofips: bool = False) -> pd.DataFrame:
    cols = [
        "framework",
        "geofips",
        "geography_type",
        "year",
        "income_band",
        "units",
        "total_income",
        "total_energy_cost",
        "energy_burden_pct_income",
        "total_electricity_cost",
        "total_utility_gas_cost",
        "total_other_fuel_cost",
    ]
    if include_county_geofips:
        cols.append("county_geofips")
    return df[cols].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Process all 2022 LEAD framework tract files (AMI/FPL/LLSI/SMI).")
    parser.add_argument("--input-dir", required=True, help="Directory containing CA * Census Tracts 2022.csv files.")
    parser.add_argument("--relationship-trct-place", required=True, help="Path to relationship_trct_place_20.csv.")
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "_out_lead_energy_cost_burden"),
        help="Output directory for combined CSVs.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    rel_path = Path(args.relationship_trct_place).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tract_frames: list[pd.DataFrame] = []
    for framework, band_col, filename in FRAMEWORK_CONFIG:
        src = input_dir / filename
        if not src.exists():
            raise FileNotFoundError(f"Missing required tract file: {src}")
        # Some LEAD exports can include malformed rows; skip bad lines so pipeline can complete.
        df = pd.read_csv(src, dtype=str, on_bad_lines="skip")
        df.columns = df.columns.str.strip()
        tract_frames.append(build_framework_tract(df, framework=framework, band_col=band_col, year=args.year))
        print(f"[{framework}] processed {src.name}")

    tract_all = pd.concat(tract_frames, ignore_index=True)
    county_all = rollup_county(tract_all)
    place_all = rollup_place(tract_all, rel_path)

    tract_out = out_dir / f"lead_energy_cost_burden_tract_all_frameworks_{args.year}.csv"
    county_out = out_dir / f"lead_energy_cost_burden_county_all_frameworks_{args.year}.csv"
    place_out = out_dir / f"lead_energy_cost_burden_place_all_frameworks_{args.year}.csv"

    standardize_columns(tract_all, include_county_geofips=True).to_csv(tract_out, index=False)
    standardize_columns(county_all).to_csv(county_out, index=False)
    standardize_columns(place_all).to_csv(place_out, index=False)

    print("Wrote:")
    print(f"- {tract_out}")
    print(f"- {county_out}")
    print(f"- {place_out}")


if __name__ == "__main__":
    main()
