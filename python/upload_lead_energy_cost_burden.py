#!/usr/bin/env python3
from __future__ import annotations

"""
Upload processed LEAD energy cost burden CSVs to Supabase.

Typical usage from the project root:
  python python/upload_lead_energy_cost_burden.py --level place --year 2022
  python python/upload_lead_energy_cost_burden.py --level county --year 2022
  python python/upload_lead_energy_cost_burden.py --level tract --year 2022
"""

import argparse
import math
import os
from pathlib import Path
import re
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from supabase import Client, create_client


ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = ROOT / "python"
OUTPUT_DIR = PYTHON_DIR / "_out_lead_energy_cost_burden"
TABLE = "lead_energy_cost_burden"


def load_env() -> None:
    # Prefer python/.env for pipeline scripts, then fall back to frontend/.env.
    python_env = PYTHON_DIR / ".env"
    frontend_env = ROOT / "my-app" / "frontend" / ".env"
    load_dotenv(python_env, override=False)
    load_dotenv(frontend_env, override=False)


def get_supabase_client() -> Client:
    load_env()
    url = os.getenv("SUPABASE_URL") or os.getenv("REACT_APP_SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("REACT_APP_SUPABASE_ANON_KEY")
    if not url or not key:
        raise ValueError(
            "Missing Supabase credentials. Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY "
            "in python/.env, or ensure frontend/.env contains usable values."
        )
    return create_client(url, key)


def normalize_geofips(value: Any) -> str | None:
    if pd.isna(value):
        return None
    s = str(value).strip()
    if not s:
        return None
    if s.endswith(".0"):
        s = s[:-2]
    if s.isdigit():
        s = s.lstrip("0") or "0"
    return s


def canonical_geography_type(raw: str) -> str:
    s = str(raw).strip().lower()
    if s == "place":
        return "City"
    if s == "county":
        return "County"
    if s == "tract":
        return "Tract"
    return str(raw).strip()


def normalize_location_name(raw: Any, geography_type: str) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    s = re.sub(r",\s*CA$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+(city|town|village|borough|municipality|CDP)$", "", s, flags=re.IGNORECASE)
    if geography_type.lower() == "county":
        s = re.sub(r"\s+county$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def clean_float(value: Any) -> float | None:
    if pd.isna(value):
        return None
    n = float(value)
    if math.isnan(n) or math.isinf(n):
        return None
    return n


def infer_csv_path(level: str, year: int) -> Path:
    return OUTPUT_DIR / f"lead_energy_cost_burden_{level}_{year}.csv"

def load_place_names_from_relationship(relationship_csv: Path, cities_only: bool = True) -> dict[str, str]:
    """
    relationship_trct_place_20.csv contains place ids and names (stplc, stplcname).
    We use it to label place-level rows in Supabase.
    """
    rel = pd.read_csv(relationship_csv, dtype=str)
    rel.columns = rel.columns.str.strip()
    place_col = next((c for c in ("stplc", "STPLC") if c in rel.columns), None)
    name_col = next((c for c in ("stplcname", "STPLCNAME") if c in rel.columns), None)
    if place_col is None or name_col is None:
        raise ValueError(
            f"relationship file must include stplc and stplcname columns. Found: {list(rel.columns)[:25]}"
        )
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


def fetch_location_names(client: Client, geography_type: str, year: int) -> dict[str, str]:
    """
    Pull location names from population so uploaded rows are easier to inspect/query.
    """
    lookup: dict[str, str] = {}
    aliases = {
        "place": ["place", "Place", "city", "City"],
        "county": ["county", "County"],
        "tract": ["tract", "Tract"],
    }.get(geography_type, [geography_type])

    for geography_alias in aliases:
        offset = 0
        page_size = 1000
        while True:
            resp = (
                client.table("population")
                .select("geofips,location_name")
                .eq("geography_type", geography_alias)
                .eq("year", year)
                .range(offset, offset + page_size - 1)
                .execute()
            )
            rows = resp.data or []
            if not rows:
                break
            for row in rows:
                geofips = normalize_geofips(row.get("geofips"))
                location_name = str(row.get("location_name") or "").strip()
                if geofips and location_name and geofips not in lookup:
                    lookup[geofips] = location_name
            if len(rows) < page_size:
                break
            offset += page_size
    return lookup


def prepare_records(
    csv_path: Path,
    geography_type_hint: str | None = None,
    relationship_trct_place: Path | None = None,
    cities_only: bool = True,
) -> list[dict[str, Any]]:
    df = pd.read_csv(csv_path)
    required = [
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
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path.name}: {missing}")

    geography_type_raw = geography_type_hint or str(df.iloc[0]["geography_type"]).strip()
    geography_type = canonical_geography_type(geography_type_raw)
    year = int(df.iloc[0]["year"])
    client = get_supabase_client()

    name_lookup: dict[str, str] = {}
    if geography_type == "City" and relationship_trct_place is not None:
        name_lookup = load_place_names_from_relationship(relationship_trct_place, cities_only=cities_only)
    else:
        name_lookup = fetch_location_names(
            client,
            "place" if geography_type == "City" else "county" if geography_type == "County" else "tract",
            year,
        )

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        geofips = normalize_geofips(row["geofips"])
        if not geofips:
            continue
        gt = canonical_geography_type(str(row["geography_type"]).strip())
        record = {
            "geofips": geofips,
            "location_name": normalize_location_name(name_lookup.get(geofips), gt),
            "geography_type": gt,
            "year": int(row["year"]),
            "ami_band": str(row["ami_band"]).strip(),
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


def upload_records(
    client: Client,
    records: list[dict[str, Any]],
    batch_size: int,
    clear_existing: bool,
) -> None:
    if not records:
        print("No records to upload.")
        return

    sample = records[0]
    if clear_existing:
        aliases = {
            "City": ["City", "city", "place", "Place"],
            "County": ["County", "county"],
            "Tract": ["Tract", "tract"],
        }.get(sample["geography_type"], [sample["geography_type"]])
        print(
            f"Clearing existing rows for geography_type={sample['geography_type']} year={sample['year']}..."
        )
        client.table(TABLE).delete().in_("geography_type", aliases).eq("year", sample["year"]).execute()

    total = len(records)
    for start in range(0, total, batch_size):
        batch = records[start : start + batch_size]
        client.table(TABLE).upsert(
            batch,
            on_conflict="geofips,geography_type,year,ami_band",
            ignore_duplicates=False,
        ).execute()
        end = start + len(batch)
        print(f"Uploaded {end:,}/{total:,}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload processed LEAD energy cost burden CSVs to Supabase.")
    parser.add_argument("--level", choices=["place", "county", "tract"], default="place")
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--csv", type=Path, default=None, help="Optional explicit CSV path.")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument(
        "--clear-existing",
        action="store_true",
        help="Delete existing rows for this geography_type/year before upload.",
    )
    parser.add_argument(
        "--relationship-trct-place",
        type=Path,
        default=None,
        help="Optional relationship_trct_place_20.csv to label place rows with location_name.",
    )
    parser.add_argument(
        "--cities-only",
        action="store_true",
        help="For place level, keep only California cities (exclude CDP/town/etc).",
    )
    args = parser.parse_args()

    csv_path = args.csv.resolve() if args.csv else infer_csv_path(args.level, args.year)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    client = get_supabase_client()
    rel_path = args.relationship_trct_place.resolve() if args.relationship_trct_place else None
    records = prepare_records(csv_path, relationship_trct_place=rel_path, cities_only=args.cities_only)
    if args.level == "place" and args.cities_only and rel_path is not None:
        allowed = set(load_place_names_from_relationship(rel_path, cities_only=True).keys())
        before = len(records)
        records = [r for r in records if r.get("geofips") in allowed]
        print(f"Filtered to California cities only: {len(records):,}/{before:,} rows kept")
    print(f"Prepared {len(records):,} records from {csv_path.name}")
    upload_records(client, records, batch_size=args.batch_size, clear_existing=args.clear_existing)
    print(f"Finished upload to {TABLE}.")


if __name__ == "__main__":
    main()
