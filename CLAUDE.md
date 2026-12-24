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
uv run lake ingest            # bronze -> silver (Iceberg), redacted, incremental
uv run lake rebuild-silver --table messages
uv run lake governance status # eligible workspaces, by hashed id
uv run lake apply-deletions   # contact deletions + 30-day workspace purge (silver)
uv run lake build-gold sft_chat --dry-run
uv run lake readiness         # enough consented data for a smoke run? (thresholds: config/readiness.yaml)
```

Before finishing: `uv run ruff check .` and `uv run pytest` both pass.

## Layout

- `lake/config.py`: settings, from `LAKE_*` environment variables only.
  - `LAKE_MODE=local` (the default) reads `LAKE_LOCAL_ROOT`.
  - `LAKE_MODE=r2` reads the bucket.
- `lake/storage.py`: lists and reads bronze objects. Its key layout must match the backend's `DataLakeUploader`.
- `lake/schemas.py`: one Pydantic model per bronze schema, named like `ai_trace.v1` → `AiTraceV1`.
- `lake/catalog.py`: the Iceberg catalog. Local mode uses SQLite plus a folder; R2 mode uses the REST catalog.
- `lake/silver/tables.py`: silver table definitions. One column list gives both the Iceberg and the Arrow schema.
- `lake/silver/redact.py`: removes personal details. It holds `REDACTION_VERSION`.
- `lake/silver/names.py`: rules and first-name lists that find names the model misses. `tests/test_names.py` measures it on
  `tests/name_samples.py`; never add a CHECK name to the lists.
- `lake/silver/rows.py`: turns a bronze record into a silver row and redacts its free text.
- `lake/silver/ingest.py`: incremental ingest and `rebuild`.
- `lake/governance.py`: consent resolution (`resolve` → `eligible_tenants`), contact deletions and workspace purges.
- `lake/gold/runs.py`: one sent AI reply per run, with its labels joined (votes, drafts, hand-offs, rejections).
- `lake/gold/select.py`: OpenAI format, placeholder renumbering, holdout, language, dedupe and the per-workspace cap.
- `lake/gold/builders.py`: the selection rules of each dataset.
- `lake/gold/build.py`: versioned output and `manifest.json`. Settings are in `config/gold.yaml`.
- `lake/analysis.py`: aggregate DataFrames for `notebooks/lake_analysis.ipynb`. The notebook stays thin; logic
  goes here with a test.
- `train/`: the `lake-train` command (QLoRA), installed with `uv sync --group train`.
  - `config.py` + `configs/*.yaml`: run settings.
  - `gold.py`: loads a gold version and checks its checksums.
  - `formatting.py`: chat template, answer-only loss.
  - `lineage.py`: `run.json`.
  - `metrics.py`, `evaluate.py`: base vs adapter on held-out gold (`lake-train eval`). Metrics are pure functions
    with tests; reports hold aggregates only.
  - `sft.py`: the trainer and the CLI. Torch, transformers, peft and trl are imported inside functions only, so tests
    run without them. GPU tests are marked `gpu` and skipped by default.
- `lake/readiness.py`: dry gold builds checked against `config/readiness.yaml`.
- `lake/doctor.py`, `lake/cli.py`: the `lake` command.
- `train/Dockerfile`: the GPU training image for RunPod (`LAKE_MODE=r2`, `LAKE_GOLD_ONLY=true`, volume at
  `/workspace`). The "On RunPod" section of `docs/training.md` is the runbook.
- `Dockerfile`: the CLI image (entrypoint `lake`, spaCy model baked in). `GIT_COMMIT` build arg → `LAKE_GIT_COMMIT`.
- `docs/`: the details behind the README (reference, operations, training). This repo is public: never name our servers,
  buckets or customers. The production checklist is in `../ShahAgent-BE/docs/ai-data-lake-rollout.md`.
- `examples/make_sample_lake.py`: made-up bronze for the README's "Try it". It uses the two test helpers below.
- `tests/bronze_factory.py`: writes bronze exactly as the backend does. Tests build their lake with it.
- `tests/lake_builder.py`: the `lake` fixture (in `conftest.py`). It adds workspaces, AI replies and labels,
  then ingests. Use it for tests above silver.

## Rules

- **The backend is the source of truth for the schemas.** When a backend record changes, change
  `schemas.py` and `tests/bronze_factory.py` in the same task. A breaking change gets a new schema
  version, never an edit to an existing one.
- **Never print, log or put record content in an error.** That covers message text, prompts,
  completions and names. Report counts, ids and reason codes only.
- **Bronze holds content only from workspaces that opted in** (the backend's consent gate, backend doc §5).
  The pipeline still applies consent itself, because a workspace can opt out later.
- **Only consented workspaces reach gold** (backend doc §7). Gold builders take the workspace list only from
  `governance.resolve(...).eligible_tenants`; never re-implement the rule. Cross-workspace reads happen only
  here, and nothing from the lake is served back to the API.
- **Deletions are re-applied after every ingest or rebuild.** A new silver table with conversation data must be
  added to `governance.CONVERSATION_TABLES`.
- **Free text is redacted before it is written to silver.** Raw text exists only in bronze. A new free-text
  field goes through `Redactor` in `rows.py`, with a test in `tests/test_silver.py` that plants personal
  details and checks none survive.
- **Change redaction behaviour → bump `REDACTION_VERSION`.**
- **Analysis returns aggregates only**, with hashed workspace ids. Content-derived figures use eligible
  workspaces only. Commit notebooks with no outputs (`tests/test_analysis.py` checks).
- **Adapters and run folders are derived from customer data.** Keep them in `runs/` (gitignored) or a private
  bucket; never push them to the Hugging Face Hub or another public registry. `run.json` holds numbers and names
  only, never examples.
- **Gold versions are immutable.** Never write into an existing `v<N>`. Never change `holdout_percent`
  casually: it decides which conversations are held out.
- **Tests run in local mode on a short temp folder** (the `settings` fixture) and never touch the network
  or a real bucket.
- **Credentials come only from the environment.** Never read or commit `.env`.
- The R2 token used here is read/write and separate from the backend's write-only token.
