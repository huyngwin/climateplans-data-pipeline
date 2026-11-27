#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import re
import pandas as pd
import numpy as np


def _strip_leading_zeros_keep_one(s: str) -> str:
    s = str(s).strip()
    s2 = re.sub(r"^0+", "", s)
    return s2 if s2 != "" else "0"


def _clean_int_like_string(x: object) -> str:
    """
    Coerce things like 6001400100, 6001400100.0, ' 6001400100 ' into a digit string.
    """
    if x is None:
        return ""
    s = str(x).strip()
    if s == "":
        return ""
    # common CSV artifact: "123.0"
    if re.fullmatch(r"\d+\.0+", s):
        s = s.split(".", 1)[0]
    s = re.sub(r"[^\d]", "", s)
    return s


def _to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def build_tract_table(df: pd.DataFrame, year: int) -> pd.DataFrame:
    required = ["STATE", "FIP", "AMI150", "UNITS", "HINCP*UNITS", "ELEP*UNITS", "GASP*UNITS", "FULP*UNITS"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    fip_raw = df["FIP"].map(_clean_int_like_string)
    tract_geoid_11 = fip_raw.map(lambda s: s.zfill(11) if s != "" else "")

    # Filter to CA just in case (STATE is 6 for CA)
    state_num = _to_num(df["STATE"])
    df = df.loc[state_num == 6].copy()
    tract_geoid_11 = tract_geoid_11.loc[df.index]

    out = pd.DataFrame(
        {
            "tract_geoid_11": tract_geoid_11,
            "ami_band": df["AMI150"].astype(str).str.strip(),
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

    # Aggregate across tenure/building/fuel rows within each tract+AMI band by summing totals.
    grouped = (
        out.groupby(["tract_geoid_11", "ami_band"], as_index=False)[
            [
                "units",
                "total_income",
                "total_electricity_cost",
                "total_utility_gas_cost",
                "total_other_fuel_cost",
                "total_energy_cost",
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

    # Reorder columns for CSV friendliness
    cols = [
        "geofips",
        "geography_type",
        "year",
        "ami_band",
        "units",
        "total_income",
        "total_energy_cost",
        "energy_burden_pct_income",
        "total_electricity_cost",
        "total_utility_gas_cost",
        "total_other_fuel_cost",
        "county_geofips",
    ]
    return grouped[cols]


def rollup_county(tract: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        tract.groupby(["county_geofips", "ami_band", "year"], as_index=False)[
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
    cols = [
        "geofips",
        "geography_type",
        "year",
        "ami_band",
        "units",
        "total_income",
        "total_energy_cost",
        "energy_burden_pct_income",
        "total_electricity_cost",
        "total_utility_gas_cost",
        "total_other_fuel_cost",
    ]
    return grouped[cols]


def rollup_place(tract: pd.DataFrame, relationship_csv: Path) -> pd.DataFrame:
    rel = pd.read_csv(relationship_csv, dtype=str)
    rel.columns = rel.columns.str.strip()
    needed_any = {"trct", "TRCT", "tract", "TRACT"}
    if not any(c in rel.columns for c in needed_any):
        raise ValueError(
            f"relationship file must include tract column (trct/tract). Found columns: {list(rel.columns)[:20]}"
        )

    # Normalize expected columns (Census relationship files usually use trct, stplc, TRCTPOPPCT)
    col_trct = next((c for c in ["trct", "TRCT", "tract", "TRACT"] if c in rel.columns), None)
    col_place = next((c for c in ["stplc", "STPLC", "place", "PLACE"] if c in rel.columns), None)
    col_pct = next((c for c in ["TRCTPOPPCT", "trctpoppct", "pct", "PCT"] if c in rel.columns), None)
    if col_trct is None or col_place is None or col_pct is None:
        raise ValueError(
            "relationship file must include tract, place, and TRCTPOPPCT columns "
            f"(got trct={col_trct}, place={col_place}, pct={col_pct})"
        )

    rel2 = rel[[col_trct, col_place, col_pct]].copy()
    rel2 = rel2.rename(columns={col_trct: "tract_geoid_11", col_place: "place_geoid", col_pct: "TRCTPOPPCT"})

    rel2["tract_geoid_11"] = rel2["tract_geoid_11"].map(_clean_int_like_string).map(lambda s: s.zfill(11) if s else "")
    rel2["place_geoid"] = rel2["place_geoid"].map(_clean_int_like_string)
    rel2["weight"] = pd.to_numeric(rel2["TRCTPOPPCT"], errors="coerce") / 100.0
    rel2 = rel2.dropna(subset=["weight"])
    rel2 = rel2.loc[(rel2["tract_geoid_11"].ne("")) & (rel2["place_geoid"].ne(""))].copy()

    # Merge using the 11-digit tract GEOID (more stable than stripped geofips)
    tract2 = tract.copy()
    tract2["tract_geoid_11"] = tract2["geofips"].map(_clean_int_like_string).map(lambda s: s.zfill(11) if s else "")

    merged = tract2.merge(rel2[["tract_geoid_11", "place_geoid", "weight"]], on="tract_geoid_11", how="inner")

    alloc_cols = [
        "units",
        "total_income",
        "total_energy_cost",
        "total_electricity_cost",
        "total_utility_gas_cost",
        "total_other_fuel_cost",
    ]
    for c in alloc_cols:
        merged[c] = pd.to_numeric(merged[c], errors="coerce")
        merged[c] = merged[c] * merged["weight"]

    grouped = (
        merged.groupby(["place_geoid", "ami_band", "year"], as_index=False)[alloc_cols]
        .sum(min_count=1)
        .copy()
    )
    grouped["geofips"] = grouped["place_geoid"].map(_strip_leading_zeros_keep_one)
    grouped["geography_type"] = "place"
    grouped["energy_burden_pct_income"] = np.where(
        grouped["total_income"] > 0, 100.0 * grouped["total_energy_cost"] / grouped["total_income"], np.nan
    )
    cols = [
        "geofips",
        "geography_type",
        "year",
        "ami_band",
        "units",
        "total_income",
        "total_energy_cost",
        "energy_burden_pct_income",
        "total_electricity_cost",
        "total_utility_gas_cost",
        "total_other_fuel_cost",
    ]
    return grouped[cols]


def main() -> None:
    p = argparse.ArgumentParser(description="Process LEAD CA AMI tract data to tract/county/(optional)place tables.")
    p.add_argument(
        "--input",
        required=True,
        help="Path to LEAD CSV, e.g. 'CA AMI Census Tracts 2022.csv'",
    )
    p.add_argument("--year", type=int, default=2022)
    p.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "_out_lead_energy_cost_burden"),
        help="Output directory for generated CSVs",
    )
    p.add_argument(
        "--relationship-trct-place",
        default=None,
        help="Optional path to relationship_trct_place_20.csv (or similar) for tract->place rollup.",
    )
    args = p.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path, dtype=str)
    df.columns = df.columns.str.strip()

    tract = build_tract_table(df, year=args.year)
    county = rollup_county(tract)

    tract_out = out_dir / f"lead_energy_cost_burden_tract_{args.year}.csv"
    county_out = out_dir / f"lead_energy_cost_burden_county_{args.year}.csv"
    tract.to_csv(tract_out, index=False)
    county.to_csv(county_out, index=False)

    if args.relationship_trct_place:
        rel_path = Path(args.relationship_trct_place).expanduser().resolve()
        place = rollup_place(tract, rel_path)
        place_out = out_dir / f"lead_energy_cost_burden_place_{args.year}.csv"
        place.to_csv(place_out, index=False)

    print(f"Wrote:\n- {tract_out}\n- {county_out}")
    if args.relationship_trct_place:
        print(f"- {out_dir / f'lead_energy_cost_burden_place_{args.year}.csv'}")


if __name__ == "__main__":
    main()

