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
| `LAKE_CATALOG_URI` / `LAKE_CATALOG_WAREHOUSE` / `LAKE_CATALOG_TOKEN` | | R2 mode: the Iceberg REST catalog (R2 Data Catalog) for silver |
| `LAKE_CURRENT_TERMS_VERSION` | | Only for consent snapshots older than the backend's `current_terms_version` field |
| `LAKE_REDACTION_KEY` | dev key in local mode | Secret key for placeholder hashes. Required in R2 mode. Never change it: a new key means rebuilding silver |

In local mode, silver lives next to bronze: `<LAKE_LOCAL_ROOT>/catalog.db` and
`<LAKE_LOCAL_ROOT>/warehouse/`. On Windows keep `LAKE_LOCAL_ROOT` short (for example `C:/lake`),
because Iceberg's partition folders make paths long.

## Commands

- `uv run lake doctor [--since 2026-12-01]`
  - Parses every bronze line and reports, per dataset:
    - objects, lines and valid records
    - invalid lines, by reason
    - unknown schema versions
    - records whose `tenant_id` doesn't match their partition
  - Prints counts only, never content.
  - Exits 1 when anything is unusable.
- `uv run lake ingest`
  - Writes every bronze object not ingested yet into the silver Iceberg tables, removing personal
    details on the way. It's safe to re-run.
  - An object with a line it can't use is ingested for its good lines and tried again next run.
- `uv run lake rebuild-silver --table messages` (or `--all`)
  - Drops the named silver tables and ingests their bronze again.
  - Run it after `REDACTION_VERSION` changes; `lake ingest` tells you when.

- `uv run lake governance status`
  - Lists every workspace by hashed id: whether it is eligible for gold, and the reason if not.
  - Reasons: `sharing_off`, `outdated_terms`, `unknown_current_terms`, `deleted`.
  - Also shows whether its 30-day purge is due.
- `uv run lake apply-deletions [--purge-bronze --confirm]`
  - Removes the conversations of deleted contacts from every silver table.
  - Purges workspaces that have stayed deleted for 30 days from silver.
  - `lake ingest` and `lake rebuild-silver` run this step themselves afterwards, so data re-read
    from bronze never comes back.
  - With `--purge-bronze --confirm` it also deletes those workspaces' bronze objects. This can't be
    undone. Without `--confirm` it only counts them.

## Consent and deletion rules

`lake/governance.py` applies backend doc §7 for every gold builder:

- **Consent state:** a workspace's consent is its latest snapshot, overridden by any consent change
  written after that snapshot.
- **Eligible for gold:** sharing is on, the workspace's terms version equals `current_terms_version`
  from the newest snapshot, and the workspace isn't deleted.
- **Deleted workspaces:** a deleted workspace is excluded at once. Its silver rows are purged after
  30 days. Its consent and deletion records stay, because they hold only ids and flags.
- **Contact deletions:** a contact deletion removes the contact's conversations from `ai_traces`,
  `feedback`, `message_links`, `conversations`, `messages` and `ai_activities`.

## Silver tables

All are in namespace `silver` and partitioned by `tenant_id`. Event tables are also partitioned by
the day of `created_at`.

| Table | From | Rows |
|---|---|---|
| `ai_traces` | `ai_traces` | one per trace; `messages_json`, `tools_json`, `settings_json` hold JSON |
| `feedback` | `feedback` | one per label |
| `message_links` | `ai_message_links` | one per AI message |
| `consent_snapshots` / `consent_changes` | `governance/…` | as received |
| `deletions` | `governance/deletions` | one per deletion; `conversation_ids` is a JSON array |
| `conversations` / `messages` / `ai_activities` | `entities/…` | latest version per `(tenant_id, row_id)` |
| `ingested_objects` | | the bronze objects already in silver |

Every row carries `redaction_version`, `bronze_key` and `ingested_at`.

## Personal details

`lake/silver/redact.py` replaces personal details in all free text with placeholders such as
`<PHONE_3f9a01c2>`:

- **Patterns** catch:
  - phones (international, plus AZ/TR/RU local formats)
  - emails
  - IBANs (checksum checked) and card numbers (Luhn checked)
  - AZ FIN codes and ID/passport numbers
  - URLs with a query string
  - IP addresses
- **Names:**
  - The multilingual spaCy model `xx_ent_wiki_sm` finds person names.
  - A surname-ending pattern (-ova, -yev, -zadə, -oğlu…) adds Azerbaijani names the model misses.
  - The names of chat authors are replaced wherever they appear in the trace.
- **Placeholders:** the suffix is a keyed hash. One value keeps one placeholder within a
  conversation, and gets a different one in another conversation.

Known limit: the small multilingual model sometimes tags organisation names and capitalised words as
people. That over-redacts, so nothing leaks, but some text is lost. A stronger AZ name model can
replace it later. Bump `REDACTION_VERSION` and rebuild silver when you do.
