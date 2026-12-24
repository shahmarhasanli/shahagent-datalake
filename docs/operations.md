# Running the pipeline

Docker, access tokens, and what to do when data must be deleted.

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
  1. Fix `lake/silver/redact.py`, or `lake/silver/names.py` for a name, and add a made-up test case like the missed one.
  2. Bump `REDACTION_VERSION`.
  3. Run `uv run lake rebuild-silver --all`.
  4. Build new gold versions, and delete any old version that held the leak.
