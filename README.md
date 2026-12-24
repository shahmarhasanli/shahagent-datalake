# shahagent-datalake

Turns the conversations of an AI assistant into clean training data, and fine-tunes an open model on it.

It takes only the conversations of companies that agreed, replaces personal details with placeholders, keeps the answers people
liked, and writes versioned datasets. You can then train a model on them and measure whether it got better.

```mermaid
flowchart LR
    A["<b>Bronze</b><br/>raw conversations<br/>and ratings"] -->|"lake ingest<br/>removes personal details"| B["<b>Silver</b><br/>clean tables"]
    B -->|"lake build-gold<br/>checks consent, picks good answers"| C["<b>Gold</b><br/>training datasets"]
    C -->|lake-train sft| D["Fine-tuned<br/>model"]
    D -->|lake-train eval| E["Report:<br/>before and after"]
```

> [!WARNING]
> **A few names can slip through.** In our test with made-up sentences in English, Azerbaijani, Turkish and Russian, common names
> were always removed, but about 1 in 20 rare names was not. Check a dataset yourself before you share it or train on it.
> See [Personal details](docs/reference.md#personal-details).

## Try it

You don't need an account, a GPU or your own data. You need Windows or Linux (x86-64) and
[uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs the right Python version.

**1. Install**

```powershell
git clone https://github.com/shahmarhasanli/shahagent-datalake.git
cd shahagent-datalake
uv sync
```

**2. Make sample data:** 35 made-up conversations from two companies. One of them doesn't share its data.

```powershell
uv run python examples/make_sample_lake.py
```

**3. Run the pipeline**

```powershell
uv run lake doctor               # is every line of the raw data usable?
uv run lake ingest               # clean it and remove personal details
uv run lake governance status    # who agreed to training?
uv run lake build-gold sft_chat  # write the dataset
```

The third command shows that only one company is used:

```
workspace      eligible  reason                 terms      deleted      purge_due
---------------------------------------------------------------------------------
7564b42404ad   yes       eligible               2026-12    -            no
4430534d68c8   no        sharing_off            2026-12    -            no
```

**4. Look at the result** in `lake-data/gold/sft_chat/v1/train.jsonl`. The email address is gone:

```json
{"role": "user", "content": "Salam, 10 nömrəli sifarişim haradadır? E-poçtum: <EMAIL_1>"}
```

To start again, delete the `lake-data` folder. If Windows complains about a long path, use a short folder:
`$env:LAKE_LOCAL_ROOT = "C:/lake"`.

## What you get

| Dataset | What is in it | Used for |
|---|---|---|
| `sft_chat` | Good answers: rated thumbs up, sent by staff without changes, or sent by the AI with no complaint | Teaching a model to answer |
| `tool_calls` | The answers where the AI also used tools, and all of them worked | Teaching it to use tools |
| `dpo_pairs` | A better and a worse answer to the same question | Teaching it what people prefer |
| `eval_holdout` | Conversations that are never used for training | Measuring the result |

Each build writes a new version and never changes an old one. A `manifest.json` next to it records where the data came from.

## Fine-tune a model

This needs an NVIDIA GPU with 6 GB or more, and a download of several GB.

```powershell
uv sync --group train
uv run lake-train check-gpu --config local-3060.yaml
uv run lake-train sft --config local-3060.yaml --gold gold/sft_chat/v1
```

The sample data only shows that it runs. For a first useful comparison, `uv run lake readiness` asks for at least 300 training
examples. [Fine-tuning](docs/training.md) covers the settings, the evaluation and renting a GPU.

## Use your own data

The pipeline reads gzipped JSON Lines from a folder or from a Cloudflare R2 bucket.

- **Records:** [`lake/schemas.py`](lake/schemas.py) describes every field.
- **Folders and file names:** see the top of [`lake/storage.py`](lake/storage.py).
- **A working example:** [`tests/bronze_factory.py`](tests/bronze_factory.py) writes each kind of record.

It was built for ShahAgent, a customer service platform whose backend is private. Any app that writes this format can use it.

## How it treats people's data

- **Consent first.** Only companies that agreed to the current terms reach a dataset. If one opts out, the next version leaves it out.
- **Deleting works.** When a contact is deleted, their conversations leave the clean tables, and new datasets don't contain them.
- **Placeholders instead of details.** Phones, emails, cards, IBANs, ID numbers and names are replaced. Names are the weak spot,
  see the warning above.
- **Logs and reports show only counts**, never what somebody wrote.
- **A trained model can remember its data.** Keep adapters and run folders private.

## More

| Document | What it covers |
|---|---|
| [Reference](docs/reference.md) | Every command, setting, table and rule, and the analysis notebook |
| [Running the pipeline](docs/operations.md) | Docker, access tokens, deleting data |
| [Fine-tuning](docs/training.md) | Training, evaluation, RunPod |

## Work on the code

```powershell
uv run pytest          # needs no network or bucket
uv run ruff check .
```

Built with PyArrow, Apache Iceberg, DuckDB, Presidio, spaCy and Hugging Face TRL.

## Licence

[MIT](LICENSE)
