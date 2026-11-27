# ClimatePlans Data Pipeline

ETL and analysis scripts I wrote as a Research Assistant with the **CoolClimate Network** (UC Berkeley, Prof. Christopher M. Jones). They feed [ClimatePlans.org](https://climateplans.org), a platform that tracks greenhouse-gas emissions, energy use and equity indicators for California cities and counties.

## What's here

| Script | What it does |
|---|---|
| `process_lead_energy_cost_burden_all_frameworks.py` | Turns DOE LEAD tract data into place and county tables for four income-eligibility frameworks (AMI, FPL, LLSI, SMI), reconciling inconsistently formatted geographic IDs |
| `process_lead_energy_cost_burden_2022.py` | The same processing for the 2022 LEAD release |
| `upload_lead_energy_cost_burden*.py` | Loads the processed energy-burden tables into Supabase/PostgreSQL |
| `housing_burden.py`, `housing_burden_by_year.py` | Housing cost burden by geography and year (Census ACS) |
| `energy_elec_places.py`, `energy_ng_places.py` | Electricity and natural-gas consumption by place |
| `sdge_2021_synthetic_energy.py`, `upsert_sdge_2021_format_patch.py` | SDG&E 2021 gap-filling and format fixes |
| `ensure_livability_schema_supabase.py` | Creates or repairs the livability schema in the database |

Energy burden is energy spending as a share of income:

$$\text{energy burden} = \frac{\text{annual energy cost}}{\text{household income}}$$

## Setup

```bash
pip install pandas numpy python-dotenv supabase psycopg2-binary requests
cp .env.example python/.env   # then fill in your own credentials
```

See `SUPABASE_QUICK_START.md` for the database setup. Credentials are read from environment variables and are **not** in this repo. Raw data (LEAD, ACS, utility files) lives in the team's shared drive and is not included.

These are the most recent versions of the scripts (April 2026); some paths still point at the original Google Drive layout.
