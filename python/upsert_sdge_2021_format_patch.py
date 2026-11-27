#!/usr/bin/env python3
"""
Upsert only SDG&E place rows for year=2021 from pipeline CSVs (extrapolated synthetic).

Prerequisites:
  1. Run the pipelines so CSVs exist (same Paths as energy_elec_places / energy_ng_places):
       python energy_elec_places.py
       python energy_ng_places.py
  2. python/.env with SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY

This avoids re-uploading full state/county panels.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).parent))

from upsert_energy_tables import prepare_dataframe_for_supabase, upsert_dataframe_to_supabase


def _sdge_2021_extrapolated(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    y = pd.to_numeric(df["year"], errors="coerce") == 2021
    ds = df["data_source"].astype(str).str.upper().str.contains("SDGE", na=False)
    meas = df["measurement"].astype(str).str.lower().str.contains("extrapol", na=False)
    # Pipeline marks SDGE 2021 electricity synthetics as observed; method_note carries the synthetic tag.
    synth = df["method_note"].astype(str).str.contains("SDGE 2021 synthetic", case=False, na=False)
    geo = df["geography_type"].astype(str).str.lower().isin(("place", "city"))
    out = df.loc[y & ds & geo & (meas | synth)].copy()
    if out.empty:
        return out
    out["measurement"] = "extrapolated"
    v = pd.to_numeric(out[value_col], errors="coerce")
    return out.loc[v.notna() & (v > 0)]


def main() -> None:
    p = argparse.ArgumentParser(description="Upsert SDGE 2021 extrapolated place rows from pipeline CSVs.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory containing db.elec_* / db.ng_* CSVs (default: energy_elec_places PATHS.out_dir)",
    )
    p.add_argument("--dry-run", action="store_true", help="Print row counts only; do not upsert.")
    args = p.parse_args()

    # Default out_dir matches energy_elec_places __main__ block (Google Drive layout).
    out_dir = args.out_dir
    if out_dir is None:
        base = Path.home() / "Library/CloudStorage/GoogleDrive-cmjones@berkeley.edu/Shared drives/climateplans/raw_data"
        out_dir = base / "energy_output"

    paths = {
        "elec_res": out_dir / "db.elec_res_format.csv",
        "elec_com": out_dir / "db.elec_com_format.csv",
        "ng_res": out_dir / "db.ng_res_format.csv",
        "ng_com": out_dir / "db.ng_com_format.csv",
    }
    missing = [k for k, v in paths.items() if not v.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing CSV(s) in {out_dir}: {missing}. Run energy_elec_places.py and energy_ng_places.py first."
        )

    tables: list[tuple[str, str, str]] = [
        ("elec_res_format", str(paths["elec_res"]), "total_kwh"),
        ("elec_com_format", str(paths["elec_com"]), "total_kwh"),
        ("ng_res_format", str(paths["ng_res"]), "total_therms"),
        ("ng_com_format", str(paths["ng_com"]), "total_therms"),
    ]

    for table, csv_path, value_col in tables:
        df = pd.read_csv(csv_path)
        patch = _sdge_2021_extrapolated(df, value_col)
        print(f"{table}: {len(patch)} SDGE 2021 extrapolated place rows from {csv_path}")
        if args.dry_run or patch.empty:
            continue
        clean = prepare_dataframe_for_supabase(patch, table, verbose=True)
        upsert_dataframe_to_supabase(clean, table)


if __name__ == "__main__":
    main()
