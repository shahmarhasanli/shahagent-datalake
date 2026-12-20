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

## A full run

In order, after the backend has written bronze:

```powershell
uv run lake doctor                # 1. is every bronze line usable?
uv run lake ingest                # 2. bronze -> silver, redacted; re-applies deletions
uv run lake governance status     # 3. which workspaces may reach gold
uv run lake build-gold sft_chat --dry-run
uv run lake build-gold sft_chat   # 4. writes gold/sft_chat/v<N>/
uv run lake build-gold dpo_pairs
uv run lake build-gold tool_calls
uv run lake build-gold eval_holdout
```

`ingest` is incremental, so step 2 can run as often as you like. Gold builds are for when you need a
new dataset version, not every day.

## Docker

The image holds the CLI, its dependencies and the spaCy name model, so nothing is downloaded at run
time. Settings come from `LAKE_*` variables when the container runs, never from the image.

```powershell
docker build --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t shahagent-datalake .
docker run --rm -v C:/lake:/data shahagent-datalake doctor          # local mode, bronze in C:/lake/bronze
docker run --rm --env-file lake.env shahagent-datalake ingest       # R2 mode; lake.env stays out of git
```

`GIT_COMMIT` is recorded in each gold manifest. Scheduling the image (for example as an Azure
Container Apps job running `ingest` nightly) is a later step.

## R2 tokens and keys

- **Backend:** its own **write-only** token for the lake bucket. It can't read or delete.
- **Pipeline:** a separate **read/write** token for the same bucket.
  - **Read:** it reads bronze.
  - **Write:** it writes gold, and deletes bronze only on a confirmed purge.
  - **Catalog:** a catalog token for the R2 Data Catalog (silver).
  - **Gold bucket:** with `LAKE_GOLD_BUCKET` set, the token also needs write access to that bucket.
  - **Who may hold it:** only the job and the people who run the pipeline. Never put it in the
    backend's settings.
- **`LAKE_REDACTION_KEY`:** a long random secret, kept with the pipeline's other secrets.
  - Losing it doesn't expose anything.
  - Changing it changes every placeholder, so rebuild silver (`lake rebuild-silver --all`) if you
    ever have to.

## Production rollout (pilot)

This turns the lake on in production, so the pipeline gets real data. There is no separate dev
environment: App Service `dev-sh-backend` **is production**, despite its name. The steps involve
accounts and secrets, so a person does them; none of them is in code.

The backend uploads conversation data **only for workspaces that opted in**, from the moment they did.
Consent changes and contact deletions, which hold ids and flags only, are uploaded for every workspace.
For a pilot, opt in your own workspace first.

1. **Buckets:**
   - Create `shahagent-lake-prd`, never the attachments bucket, and enable R2 Data Catalog on it.
   - Optionally create `shahagent-lake-prd-gold` for gold.
   - Add an 18-month lifecycle rule on `bronze/` once retention is confirmed.
2. **Tokens** (R2 → Manage API tokens):

   | For | Access | Buckets |
   |---|---|---|
   | Backend | Object write only | `shahagent-lake-prd` |
   | Pipeline | Object read & write, plus a catalog token | `shahagent-lake-prd` (+ the gold bucket) |
   | Training machines | Object read only | the gold bucket only |
3. **Backend settings** on App Service `dev-sh-backend` (Configuration → Application settings, never
   `appsettings.*.json`). This changes production:
   - `DataLake__Enabled=true`
   - `DataLake__AccountId`
   - `DataLake__BucketName=shahagent-lake-prd`
   - `DataLake__AccessKeyId` and `DataLake__SecretAccessKey` (the backend token)

   Then restart the app. Startup fails if a value is missing.
4. **Consent:** in your own workspace, an admin turns on **Behavior → General → Help improve the AI
   model**. Customer workspaces stay out until they opt in themselves.
5. **Use the AI for real work** in that workspace:
   - AI replies
   - drafts sent with and without edits
   - thumbs up and down
   - tool approvals and rejections
6. **Check the data** from your machine, with the pipeline token in your environment (`LAKE_MODE=r2`
   and the `LAKE_R2_*`, `LAKE_CATALOG_*` and `LAKE_REDACTION_KEY` variables):

   ```powershell
   uv run lake doctor
   uv run lake ingest
   uv run lake governance status
   ```

   - Every `ai_traces` and `feedback` object must be under an opted-in workspace's `tenant_id=`.
   - **The Jobs worker isn't deployed:** there are no consent snapshots or entity exports, so also set
     `LAKE_CURRENT_TERMS_VERSION=2026-12`. Consent then comes from the consent-change lines the API
     writes when an admin switches the setting.
   - **Deploying the Jobs worker** adds the snapshots and the nightly entity exports, and makes the
     fallback unnecessary.

## Deletion runbook

- **A contact is deleted in the app:** the backend writes `deletion.v1`. The next `lake ingest`
  removes that contact's conversations from silver. Gold versions built afterwards don't contain
  them.
  - Gold versions built before the deletion still do. If a training set must be withdrawn, build a
    new version and delete the old `gold/<dataset>/v<N>/` folder.
- **A workspace is deleted:** it is out of gold at once. After 30 days, `lake ingest` (or
  `lake apply-deletions`) purges its silver rows.
- **Purging its bronze for good** (after the 30 days):
  1. `uv run lake apply-deletions --purge-bronze` reports how many bronze objects it would delete,
     and deletes nothing.
  2. `uv run lake apply-deletions --purge-bronze --confirm` deletes them. This can't be undone.
- **A workspace turns sharing off, or hasn't agreed to new terms:** `lake governance status` shows
  why. It is left out of the next gold version, and earlier versions are not rewritten.
- **A redaction miss is found:**
  1. Fix `lake/silver/redact.py` and add a test case with the missed pattern.
  2. Bump `REDACTION_VERSION`.
  3. Run `uv run lake rebuild-silver --all`.
  4. Build new gold versions, and delete any old version that held the leak.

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
| `LAKE_GOLD_BUCKET` | | R2 mode: a separate bucket for gold, so training machines get a gold-only read token. Empty: the lake bucket |
| `LAKE_GOLD_ONLY` | `false` | A training machine: R2 mode needs only the account, a read-only gold token and `LAKE_GOLD_BUCKET`, and the lake bucket can't be opened |
| `LAKE_GOLD_PREFIX` | `gold` | Where gold datasets are written (same bucket, or under the local root) |
| `LAKE_GIT_COMMIT` | | Set in the container image; recorded in each gold manifest |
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

- `uv run lake build-gold <dataset> [--dry-run]`
  - Builds a new version of `sft_chat`, `tool_calls`, `dpo_pairs` or `eval_holdout` from the
    eligible workspaces.
  - `--dry-run` prints only the counts.

- `uv run lake readiness`
  - Says whether there is enough consented data for a fine-tuning smoke run.
  - It makes dry gold builds (nothing is written) and checks them against `config/readiness.yaml`:
    - eligible workspaces
    - `sft_chat` train and eval counts
    - label sources
  - It also reports the language mix, the p95 example length, and the `dpo_pairs` and `tool_calls`
    counts.
  - Exits 1 when not ready, with the reason for each failed check.

## Analysis

`notebooks/lake_analysis.ipynb` charts the aggregates from `lake/analysis.py`:
- the consent funnel
- volume, failures and latency per day
- tokens and estimated cost (you fill in the prices)
- tool use and failure rates
- quality-label coverage
- languages and lengths
- the gold versions built so far

```powershell
uv sync --group analysis
uv run --group analysis jupyter lab notebooks/lake_analysis.ipynb
```

- **Aggregates only:** workspaces appear as hashed ids.
- **Who is included:** bronze holds content from opted-in workspaces only, so `ELIGIBLE_ONLY = False`
  adds only workspaces that opted in on older terms. Figures derived from content (labels, languages,
  lengths) always use eligible workspaces only.
- **Clear all outputs before committing.** A test fails on a notebook with saved outputs.

## Fine-tuning (QLoRA)

`lake-train` fine-tunes an open-weight model on a gold version with QLoRA:
- a 4-bit NF4 base model
- a LoRA adapter on all linear layers
- Hugging Face TRL's `SFTTrainer`

It needs a CUDA GPU and the `train` dependency group (CUDA PyTorch, a download of a few GB). The
pipeline image and the normal test run don't install it.

```powershell
uv sync --group train
uv run lake-train check-gpu --config local-3060.yaml
uv run lake-train sft --config local-3060.yaml --gold gold/sft_chat/v1
```

- **Configs** (`train/configs/`):
  - `local-3060.yaml`: Qwen3-4B for a 6 GB laptop GPU, retrying with Qwen3-1.7B if it runs out of
    memory
  - `runpod-24gb.yaml`: Qwen3-8B with longer context
  - A misspelt key is an error.
- **Gold source:** `--gold` is a prefix in the gold store (`LAKE_GOLD_BUCKET` in R2 mode, else the
  lake) or a local folder. Every file is checked against the manifest's sha256 before training.
- **What it trains on:** the final assistant answer only, the part gold labels as good. The prompt
  (system, history, tools) is context. Each example is rendered with the base model's own chat
  template.
  - Examples longer than `max_seq_length` are dropped, never cut.
  - The `lake readiness` p95 length helps set it.
- **Output:** `runs/<run id>/`, which is gitignored.
  - `adapter/`: the LoRA weights and the tokenizer.
  - `run.json`: the lineage:
    - the gold dataset, version, manifest sha256 and pipeline commit
    - the base model and the commit it resolved to
    - the full config and the example counts (kept and dropped)
    - library versions, the GPU and the loss curve
  - `run.json` is written for failed runs too, with an error code.
- **Adapters are derived from customer data.** Keep them in `runs/` or a private bucket. Never push
  them to the Hugging Face Hub or any public registry.
- **GPU tests:** `uv run --group train pytest -m gpu` runs two training steps and an evaluation on
  fixture data, and downloads the base model.

### Evaluation: base model vs adapter

```powershell
uv run lake-train eval --run runs/<run id> --gold gold/eval_holdout/v1
```

- **What it compares:** the base model and base + adapter answer every held-out conversation with
  greedy decoding. It uses one 4-bit load; the base answers with the adapter switched off.
- **Gold:** it refuses the gold the adapter was trained on. Use `eval_holdout`, which holds only
  conversations no training set contains.
- **Output:** `eval.json` and `eval.md` in the run folder, with aggregates and the change from base to
  adapter:

  | Metric | What it tells you |
  |---|---|
  | chrF (0-100) | How close the answer is to the reply staff actually sent |
  | Language match | The answer is in the language of the user's last message |
  | Valid tool calls | Of the `<tool_call>` blocks written, how many name a known tool with object arguments |
  | No invented personal details | No phone, email, card or IBAN the prompt didn't contain. Gold has placeholders, so a real-looking one is made up or memorised. **Must be 100%.** |
  | Median answer length | Whether the adapter made answers shorter or longer |
- **Answers:** `--samples` also writes every answer to `samples.jsonl` in the run folder, to read
  locally. They are customer-derived text, so never share or commit them.
- **Smaller runs:** `--limit N` evaluates the first N examples only.

### On RunPod

When the data outgrows 6 GB, the same commands run on a RunPod GPU with `runpod-24gb.yaml`
(Qwen3-8B, 4096-token context). The pod gets the image and a read-only token for the gold bucket only.
It never sees bronze or silver, and gold carries placeholders, not personal details.

Nothing on RunPod is created without a price. Before anything is created, Claude quotes the GPU type,
the hourly price and the volume's storage cost, and creates it only after you say go.

1. **Build and push the image** to a private registry, such as GitHub Container Registry. The
   adapter-free image holds no data, but keep it private anyway.

   ```powershell
   docker build -f train/Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t ghcr.io/<owner>/shahagent-train:<commit> .
   docker push ghcr.io/<owner>/shahagent-train:<commit>
   ```

   - In RunPod, add the registry credentials (Settings → Container Registry Auth).
2. **Network volume** (about 50 GB) in the data center where the GPU is. It is mounted at `/workspace`
   and keeps the model cache (`/workspace/hf`) and `runs/` when the pod stops.
3. **Secrets** (RunPod → Secrets), referenced from the pod's environment and never typed into the
   image or a command:
   - `LAKE_R2_ACCOUNT_ID`
   - `LAKE_R2_ACCESS_KEY_ID` and `LAKE_R2_SECRET_ACCESS_KEY` (the read-only gold token)
   - `LAKE_GOLD_BUCKET`
   - optionally `HF_TOKEN`, for faster model downloads
4. **Pod:** the image, a 24 GB GPU (RTX 4090, L4 or A5000 class), the volume on `/workspace`, the
   secrets as environment variables, and no public ports. The image sets `LAKE_MODE=r2` and
   `LAKE_GOLD_ONLY=true`.
5. **Train and evaluate** in the pod's web terminal, in the background so a dropped connection
   doesn't stop it:

   ```bash
   nohup sh -c 'lake-train sft --config runpod-24gb.yaml --gold gold/sft_chat/v<N> --runs /workspace/runs \
     && lake-train eval --run /workspace/runs/$(ls -t /workspace/runs | head -1) --gold gold/eval_holdout/v<N>' \
     > /workspace/train.log 2>&1 &
   tail -f /workspace/train.log
   ```

   - Run `lake-train check-gpu --config runpod-24gb.yaml` first to confirm the 4-bit load.
6. **Copy the run back:** `runpodctl send /workspace/runs/<run id>` in the pod, then
   `runpodctl receive <code>` on your machine, into `runs/`.
7. **Stop the pod** as soon as the run is copied.
   - A stopped pod still bills its disk; the network volume bills storage until you delete it.
   - Delete the volume once runs are copied and the model cache isn't needed.
   - List what's left in RunPod → Pods and Storage.

## Gold datasets

Each build writes `<LAKE_GOLD_PREFIX>/<dataset>/v<N>/` with `train.jsonl`, `eval.jsonl` and
`manifest.json`. The next free `N` is used, and an existing version is never written to.
`manifest.json` is written last, so a folder without one is incomplete.

| Dataset | Rows | Format |
|---|---|---|
| `sft_chat` | Replies with a thumbs up, drafts sent unedited, and (with `include_unlabelled`) replies the AI sent that nobody marked. Never kept: a net thumbs down, a hand-off right after the reply, a rejected tool call, or an edited draft. | `{"messages": [...], "tools"?: [...], "meta": {...}}`, OpenAI chat format |
| `tool_calls` | The `sft_chat` replies that called tools, where every AI activity of the run succeeded | Same as `sft_chat` |
| `dpo_pairs` | Two kinds of pair: an edited draft (chosen = what staff sent, rejected = the AI draft), and thumbs up vs thumbs down on replies to the same prompt | `{"prompt": [...], "chosen": [...], "rejected": [...], "meta": {...}}` (TRL) |
| `eval_holdout` | The `sft_chat` examples from holdout conversations | `eval.jsonl` only |

How the rows are chosen:

- **Only sent replies:** a run counts only when the AI posted it, or staff sent it as a draft.
  Drafts nobody used never become examples.
- **Holdout:** a conversation is held out when `sha256(conversation_id) mod 100 < holdout_percent`.
  The split is the same in every version, and held-out conversations are never in `train.jsonl`.
- **Near-duplicates:** examples whose last user turn plus answer are near-duplicates are dropped.
  This uses MinHash, at Jaccard ≥ `near_duplicate_jaccard`, and the earliest example is kept.
- **Per-workspace cap:** no workspace keeps more than `max_share_per_tenant` of a dataset. The cap
  applies only once there are at least `1 / share` eligible workspaces; until then it is skipped,
  and the manifest says so.
- **Placeholders:** they are renumbered per example (`<PHONE_1>`, `<PERSON_2>`), so no hash reaches
  training data.
- **Language:** each example's language is detected (`az`, `en`, `tr`, `ru`) and counted in the
  manifest.

`manifest.json` holds:
- the silver snapshot ids that were read
- the pipeline commit
- the config from `config/gold.yaml`
- `REDACTION_VERSION` and the current terms version
- the selection counts
- per split, counts by hashed workspace, language, use case and label source
- each file's row count and sha256

Load a version with Hugging Face `datasets`:

```python
from datasets import load_dataset

sft = load_dataset("json", data_files="lake-data/gold/sft_chat/v1/train.jsonl", split="train")
```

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
