#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from supabase import Client, create_client


ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = ROOT / "python"
OUT_DIR = PYTHON_DIR / "_out_lead_energy_cost_burden"
TABLE = "lead_energy_cost_burden_all_frameworks"


def load_env() -> None:
    load_dotenv(PYTHON_DIR / ".env", override=False)
    load_dotenv(ROOT / "my-app" / "frontend" / ".env", override=False)


def get_client() -> Client:
    load_env()
    url = os.getenv("SUPABASE_URL") or os.getenv("REACT_APP_SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("REACT_APP_SUPABASE_ANON_KEY")
    if not url or not key:
        raise ValueError("Missing SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY/REACT_APP_SUPABASE_ANON_KEY")
    return create_client(url, key)


def normalize_geofips(v: Any) -> str | None:
    if pd.isna(v):
        return None
    s = str(v).strip()
    if not s:
        return None
    if s.endswith(".0"):
        s = s[:-2]
    if s.isdigit():
        s = s.lstrip("0") or "0"
    return s


def normalize_location_name(raw: Any, geography_type: str) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    s = re.sub(r",\s*CA$", "", s, flags=re.IGNORECASE)
    # Remove trailing place descriptors now represented by geography_type.
    s = re.sub(r"\s+(city|town|village|borough|municipality|CDP)$", "", s, flags=re.IGNORECASE)
    if geography_type.lower() == "county":
        s = re.sub(r"\s+county$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def canonical_geography_type(raw: str) -> str:
    s = str(raw).strip().lower()
    if s == "place":
        return "City"
    if s == "county":
        return "County"
    if s == "tract":
        return "Tract"
    return str(raw).strip()


def clean_float(v: Any) -> float | None:
    if pd.isna(v):
        return None
    n = float(v)
    if math.isnan(n) or math.isinf(n):
        return None
    return n


def load_place_name_map(relationship_csv: Path, cities_only: bool = True) -> dict[str, str]:
    rel = pd.read_csv(relationship_csv, dtype=str)
    rel.columns = rel.columns.str.strip()
    place_col = next((c for c in ("stplc", "STPLC") if c in rel.columns), None)
    name_col = next((c for c in ("stplcname", "STPLCNAME") if c in rel.columns), None)
    if place_col is None or name_col is None:
        raise ValueError("relationship file must include stplc and stplcname")
    out: dict[str, str] = {}
    for _, row in rel[[place_col, name_col]].dropna().iterrows():
        geofips = normalize_geofips(row[place_col])
        name = str(row[name_col] or "").strip()
        if cities_only and not re.search(r"\scity,\s*ca$", name, flags=re.IGNORECASE):
            continue
        name = normalize_location_name(name, "City") or name
        if geofips and name and geofips not in out:
            out[geofips] = name
    return out


def load_county_name_map(client: Client, year: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for geography_alias in ("County", "county"):
        offset = 0
        page = 1000
        while True:
            resp = (
                client.table("population")
                .select("geofips,location_name")
                .eq("geography_type", geography_alias)
                .eq("year", year)
                .range(offset, offset + page - 1)
                .execute()
            )
            rows = resp.data or []
            if not rows:
                break
            for row in rows:
                geofips = normalize_geofips(row.get("geofips"))
                name = str(row.get("location_name") or "").strip()
                if geofips and name and geofips not in out:
                    out[geofips] = name
            if len(rows) < page:
                break
            offset += page
    return out


def infer_csv(level: str, year: int) -> Path:
    return OUT_DIR / f"lead_energy_cost_burden_{level}_all_frameworks_{year}.csv"


def prepare_records(df: pd.DataFrame, place_name_map: dict[str, str], county_name_map: dict[str, str]) -> list[dict[str, Any]]:
    required = [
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
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        geofips = normalize_geofips(row["geofips"])
        if not geofips:
            continue
        gt_raw = str(row["geography_type"]).strip()
        gt = canonical_geography_type(gt_raw)
        location_name = None
        if gt == "City":
            location_name = place_name_map.get(geofips)
        elif gt == "County":
            location_name = county_name_map.get(geofips)
        location_name = normalize_location_name(location_name, gt)
        record = {
            "framework": str(row["framework"]).strip(),
            "geofips": geofips,
            "location_name": location_name,
            "geography_type": gt,
            "year": int(row["year"]),
            "income_band": str(row["income_band"]).strip(),
            "units": clean_float(row["units"]),
            "total_income": clean_float(row["total_income"]),
            "total_energy_cost": clean_float(row["total_energy_cost"]),
            "energy_burden_pct_income": clean_float(row["energy_burden_pct_income"]),
            "total_electricity_cost": clean_float(row["total_electricity_cost"]),
            "total_utility_gas_cost": clean_float(row["total_utility_gas_cost"]),
            "total_other_fuel_cost": clean_float(row["total_other_fuel_cost"]),
        }
        records.append(record)
    return records


def upload(client: Client, records: list[dict[str, Any]], batch_size: int, clear_existing: bool, level: str, year: int) -> None:
    if not records:
        print("No records to upload.")
        return
    if clear_existing:
        canonical_level = canonical_geography_type(level)
        aliases = {
            "City": ["City", "city", "place", "Place"],
            "County": ["County", "county"],
            "Tract": ["Tract", "tract"],
        }.get(canonical_level, [canonical_level])
        print(f"Clearing existing {level} rows for year={year}...")
        client.table(TABLE).delete().in_("geography_type", aliases).eq("year", year).execute()
    total = len(records)
    for start in range(0, total, batch_size):
        batch = records[start : start + batch_size]
        client.table(TABLE).upsert(
            batch,
            on_conflict="framework,geofips,geography_type,year,income_band",
            ignore_duplicates=False,
        ).execute()
        print(f"Uploaded {start + len(batch):,}/{total:,}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload all-framework LEAD energy cost burden outputs.")
    parser.add_argument("--level", choices=["place", "county", "tract"], default="place")
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--relationship-trct-place", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--clear-existing", action="store_true")
    parser.add_argument(
        "--cities-only",
        action="store_true",
        help="For place level, keep only rows whose place name is a California city (exclude CDP/town/etc).",
    )
    args = parser.parse_args()

    csv_path = args.csv.resolve() if args.csv else infer_csv(args.level, args.year)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    rel_path = args.relationship_trct_place.resolve()
    if not rel_path.exists():
        raise FileNotFoundError(f"relationship file not found: {rel_path}")

    client = get_client()
    df = pd.read_csv(csv_path)
    place_name_map = load_place_name_map(rel_path, cities_only=args.cities_only)
    county_name_map = load_county_name_map(client, args.year)

    records = prepare_records(df, place_name_map=place_name_map, county_name_map=county_name_map)
    if args.level == "place" and args.cities_only:
        allowed = set(place_name_map.keys())
        before = len(records)
        records = [r for r in records if r.get("geofips") in allowed]
        print(f"Filtered to California cities only: {len(records):,}/{before:,} rows kept")
    print(f"Prepared {len(records):,} records from {csv_path.name}")
    upload(client, records, batch_size=args.batch_size, clear_existing=args.clear_existing, level=args.level, year=args.year)
    print(f"Finished upload to {TABLE}.")


if __name__ == "__main__":
    main()
