# Fine-tuning

Training a model on a gold dataset, comparing it with the base model, and doing both on a rented GPU.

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

## Evaluation: base model vs adapter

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

## On RunPod

When the data outgrows 6 GB, the same commands run on a RunPod GPU with `runpod-24gb.yaml`
(Qwen3-8B, 4096-token context). The pod gets the image and a read-only token for the gold bucket only.
It never sees bronze or silver, and gold carries placeholders, not personal details.

A pod and a volume cost money from the moment they exist. Check the hourly GPU price and the volume's
storage price before you create them.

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
