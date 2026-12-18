# shahagent-datalake

Offline pipeline for the ShahAgent AI data lake. It reads the bronze files `ShahAgent-BE` writes to
the R2 lake bucket and builds clean silver tables and versioned gold training datasets. The design is
in `../ShahAgent-BE/docs/ai-data-lake.md`, which is authoritative: §4 holds the bronze record schemas,
§6 the pipeline, and §7 the consent and deletion rules.

## Commands (uv)

```powershell
uv sync
uv run pytest
uv run ruff check .
uv run ruff format .
uv run lake --help
uv run lake doctor            # parse all bronze, report counts per dataset
```

Before finishing: `uv run ruff check .` and `uv run pytest` both pass.

## Layout

- `lake/config.py`: settings, from `LAKE_*` environment variables only.
  - `LAKE_MODE=local` (the default) reads `LAKE_LOCAL_ROOT`.
  - `LAKE_MODE=r2` reads the bucket.
- `lake/storage.py`: lists and reads bronze objects. Its key layout must match the backend's `DataLakeUploader`.
- `lake/schemas.py`: one Pydantic model per bronze schema, named like `ai_trace.v1` → `AiTraceV1`.
- `lake/doctor.py`, `lake/cli.py`: the `lake` command.
- `tests/bronze_factory.py`: writes bronze exactly as the backend does. Tests build their lake with it.

## Rules

- **The backend is the source of truth for the schemas.** When a backend record changes, change
  `schemas.py` and `tests/bronze_factory.py` in the same task. A breaking change gets a new schema
  version, never an edit to an existing one.
- **Never print, log or put record content in an error.** That covers message text, prompts,
  completions and names. Report counts, ids and reason codes only.
- **Only consented workspaces reach gold** (backend doc §7). Cross-workspace reads happen only here,
  and nothing from the lake is served back to the API.
- **Tests run in local mode on `tmp_path`** and never touch the network or a real bucket.
- **Credentials come only from the environment.** Never read or commit `.env`.
- The R2 token used here is read/write and separate from the backend's write-only token.
