#!/usr/bin/env python3
"""
Apply livability schema and optional populate SQL using POSTGRES_URL from python/.env.

Usage (from repo):
  cd climateplans-supabase-live-final-v18-react/python && python3 ensure_livability_schema_supabase.py
  python3 ensure_livability_schema_supabase.py --populate   # also run employment + transport burden backfill
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from urllib.parse import urlparse, urlunparse

try:
    import psycopg2
except ImportError as e:
    print("Install deps: pip install -r requirements.txt", file=sys.stderr)
    raise SystemExit(1) from e


def connect_with_fallback(url: str):
    """Return an open psycopg2 connection (autocommit) using pooler URL with optional direct-host fallback."""

    def direct_db_url(pooler_url: str) -> str | None:
        """Supabase pooler (port 5432) can fail with GSSAPI on some clients; use db.<ref>.supabase.co."""
        u = urlparse(pooler_url)
        if u.scheme not in ("postgresql", "postgres") or not u.hostname or "pooler" not in u.hostname:
            return None
        user = u.username or ""
        if not user.startswith("postgres.") or not u.password:
            return None
        ref = user[len("postgres.") :]
        host = f"db.{ref}.supabase.co"
        netloc = f"postgres:{u.password}@{host}:5432"
        return urlunparse(
            ("postgresql", netloc, u.path or "/postgres", "", "sslmode=require&gssencmode=disable", "")
        )

    if "sslmode=" not in url:
        url = url + ("&" if "?" in url else "?") + "sslmode=require"
    # macOS libpq: avoid GSSAPI negotiation failures on direct db.*.supabase.co.
    if "gssencmode=" not in url:
        url = url + ("&" if "?" in url else "?") + "gssencmode=disable"

    candidates: list[str] = [url]
    direct = direct_db_url(url)
    if direct:
        candidates.append(direct)

    last_err: Exception | None = None
    for candidate in candidates:
        try:
            conn = psycopg2.connect(candidate, connect_timeout=30)
            conn.autocommit = True
            return conn
        except Exception as e:
            last_err = e
    print(last_err, file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply livability schema / populate SQL to Supabase Postgres.")
    parser.add_argument(
        "--populate",
        action="store_true",
        help="After schema, run sql/populate_livability_employment_and_transport_burden.sql",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    load_dotenv(root / ".env")
    url = os.environ.get("POSTGRES_URL") or os.environ.get("DATABASE_URL")
    if not url:
        print("POSTGRES_URL or DATABASE_URL missing in python/.env", file=sys.stderr)
        raise SystemExit(1)

    schema_path = root.parent / "sql" / "add_livability_employment_transport_walkability_schema.sql"
    if not schema_path.is_file():
        print(f"SQL file not found: {schema_path}", file=sys.stderr)
        raise SystemExit(1)

    conn = connect_with_fallback(url)
    try:
        with conn.cursor() as cur:
            cur.execute(schema_path.read_text(encoding="utf-8"))
        print("OK: applied", schema_path.name)
        if args.populate:
            pop_path = root.parent / "sql" / "populate_livability_employment_and_transport_burden.sql"
            if not pop_path.is_file():
                print(f"SQL file not found: {pop_path}", file=sys.stderr)
                raise SystemExit(1)
            with conn.cursor() as cur:
                cur.execute(pop_path.read_text(encoding="utf-8"))
            print("OK: applied", pop_path.name)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
