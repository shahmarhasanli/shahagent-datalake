# shahagent-datalake

The pipeline that turns the ShahAgent AI data lake into training data:

```
bronze (gzipped JSON Lines, written by ShahAgent-BE)  ->  silver (Iceberg, redacted)  ->  gold (versioned datasets)
```

The design and the record schemas are in `../ShahAgent-BE/docs/ai-data-lake.md`.

## Setup

```powershell
uv sync
uv run pytest
```

## Settings

Settings come only from environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `LAKE_MODE` | `local` | `local` reads a folder, `r2` reads the bucket |
| `LAKE_LOCAL_ROOT` | `lake-data` | Local mode: the folder that holds `bronze/…` |
| `LAKE_BRONZE_PREFIX` | `bronze` | Same as the backend's `DataLake:Prefix` |
| `LAKE_R2_ACCOUNT_ID` | | R2 mode: Cloudflare account id |
| `LAKE_R2_BUCKET` | | R2 mode: the lake bucket |
| `LAKE_R2_ACCESS_KEY_ID` / `LAKE_R2_SECRET_ACCESS_KEY` | | R2 mode: the pipeline's **read/write** token (not the backend's write-only one) |

## Commands

- `uv run lake doctor [--since 2026-12-01]`
  - Parses every bronze line and reports, per dataset:
    - objects, lines and valid records
    - invalid lines, by reason
    - unknown schema versions
    - records whose `tenant_id` doesn't match their partition
  - Prints counts only, never content.
  - Exits 1 when anything is unusable.
