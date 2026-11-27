# Quick Start: Supabase from Cursor

## 🚀 5-Minute Setup

### 1. Configure Environment

Edit `python/.env`:
```env
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_ANON_KEY=your_anon_key
SUPABASE_SERVICE_ROLE_KEY=your_service_role_key
```

### 2. Set Up exec_sql Function

Run once in Supabase SQL Editor:
```bash
# Copy contents of sql/setup_exec_sql_function.sql
# Paste into Supabase Dashboard → SQL Editor → Run
```

### 3. Run SQL Files

```bash
python3 python/run_sql_in_supabase.py your_script.sql
```

## ✅ Test It Works

```bash
# Create a test table
python3 python/run_sql_in_supabase.py sql/create_ghg_inventory_table.sql

# Verify it exists
python3 python/check_table_exists.py test_cursor_integration
```

## 📖 Full Guide

See `docs/python/SUPABASE_CURSOR_INTEGRATION_GUIDE.md` for complete documentation.






