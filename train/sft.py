"""``lake-train``: QLoRA fine-tuning of an open-weight model on a gold version.

    uv sync --group train
    uv run lake-train sft --config local-3060.yaml --gold gold/sft_chat/v3

Needs a CUDA GPU. Heavy libraries are imported inside the commands, so ``--help`` and the tests run
without the ``train`` group. Nothing here prints record content: counts, names and losses only.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any

import typer

from train.config import TrainConfig, load_train_config
from train.formatting import prepare
from train.gold import GoldError, GoldVersion, load_gold
from train.lineage import new_run_id, run_record, write_run_record

app = typer.Typer(help="Fine-tune open-weight models on gold datasets (QLoRA).", no_args_is_help=True)

DEFAULT_RUNS = Path("runs")


def _gpu() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA GPU: install the train group on a GPU machine (uv sync --group train)")
    properties = torch.cuda.get_device_properties(0)
    return {
        "name": properties.name,
        "memory_gb": round(properties.total_memory / 1024**3, 1),
        "cuda": torch.version.cuda,
        "bf16": torch.cuda.is_bf16_supported(),
    }


def _hub_kernels() -> bool:
    """Transformers 5 swaps in Hub kernels (e.g. Liger) when the `kernels` package is installed. They need
    Triton, which has no official Windows build: use them only where Triton is installed (Linux, RunPod)."""
    return importlib.util.find_spec("triton") is not None


def _resolve_revision(model: str, revision: str) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model, revision=revision).sha
    except Exception:  # offline or a local path: the run still records the requested revision
        return None


def _train_once(
    gold: GoldVersion, config: TrainConfig, base_model: str, run_dir: Path, gpu: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]], float]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=config.revision)
    examples: dict[str, dict[str, int]] = {}
    datasets: dict[str, Any] = {}
    for split in ("train", "eval"):
        records = gold.splits.get(split) or []
        prepared = prepare(records, tokenizer, config.max_seq_length, config.chat_template_kwargs)
        examples[split] = prepared.summary()
        if prepared.rows:
            datasets[split] = Dataset.from_list(prepared.rows)
    if "train" not in datasets:
        raise GoldError("no training examples left after formatting")

    dtype = torch.bfloat16 if gpu["bf16"] else torch.float16
    quantization = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        if config.load_in_4bit
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        revision=config.revision,
        quantization_config=quantization,
        dtype=dtype,
        device_map={"": 0},
        use_kernels=_hub_kernels(),
    )

    args = SFTConfig(
        output_dir=str(run_dir / "checkpoints"),
        max_length=config.max_seq_length,
        completion_only_loss=True,
        per_device_train_batch_size=config.per_device_batch_size,
        per_device_eval_batch_size=config.per_device_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        activation_checkpointing=config.gradient_checkpointing,
        learning_rate=config.learning_rate,
        num_train_epochs=config.epochs,
        max_steps=config.max_steps,
        warmup_steps=config.warmup_ratio,  # below 1: a fraction of the training steps
        lr_scheduler_type=config.lr_scheduler,
        logging_steps=config.logging_steps,
        eval_strategy="epoch" if "eval" in datasets else "no",
        save_strategy="no",
        bf16=gpu["bf16"],
        fp16=not gpu["bf16"],
        optim="paged_adamw_8bit",
        seed=config.seed,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=datasets["train"],
        eval_dataset=datasets.get("eval"),
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=config.lora.r,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            target_modules=config.lora.target_modules,
            task_type="CAUSAL_LM",
        ),
    )
    started = time.monotonic()
    trainer.train()
    runtime = time.monotonic() - started
    trainer.model.save_pretrained(run_dir / "adapter")
    tokenizer.save_pretrained(run_dir / "adapter")
    return trainer.state.log_history, examples, runtime


def train_sft(gold: GoldVersion, config: TrainConfig, runs_root: Path = DEFAULT_RUNS) -> Path:
    """Trains an adapter into ``runs_root/<run id>/`` and writes ``run.json`` whether it succeeds or not."""
    import torch

    gpu = _gpu()
    run_id = new_run_id(gold)
    run_dir = runs_root / run_id
    candidates = [config.base_model] + ([config.fallback_model] if config.fallback_model else [])

    def record(base_model: str, fallback_used: bool, **kwargs: Any) -> None:
        write_run_record(
            run_dir,
            run_record(
                run_id=run_id,
                gold=gold,
                config=config,
                base_model=base_model,
                revision_resolved=_resolve_revision(base_model, config.revision),
                fallback_used=fallback_used,
                gpu=gpu,
                **kwargs,
            ),
        )

    for attempt, base_model in enumerate(candidates):
        fallback_used = attempt > 0
        try:
            history, examples, runtime = _train_once(gold, config, base_model, run_dir, gpu)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if attempt + 1 < len(candidates):
                typer.echo(f"{base_model} ran out of GPU memory; retrying with {candidates[attempt + 1]}")
                continue
            record(base_model, fallback_used, examples={}, log_history=[], status="failed", error="out_of_memory")
            raise
        except Exception as error:
            record(base_model, fallback_used, examples={}, log_history=[], status="failed", error=type(error).__name__)
            raise
        record(
            base_model, fallback_used, examples=examples, log_history=history, status="succeeded",
            runtime_seconds=round(runtime, 1),
        )  # fmt: skip
        return run_dir
    raise AssertionError("unreachable")


@app.command("sft")
def sft_command(
    config: str = typer.Option(..., help="A file in train/configs/ (e.g. local-3060.yaml) or a path."),
    gold: str = typer.Option(..., help="A gold version: a store prefix (gold/sft_chat/v3) or a local folder."),
    runs: Path = typer.Option(DEFAULT_RUNS, help="Where run folders go."),
) -> None:
    """Train a LoRA adapter on a gold version. Writes runs/<run id>/adapter and run.json."""
    settings = load_train_config(config)
    try:
        version = load_gold(gold)
    except GoldError as error:
        typer.echo(f"gold: {error}", err=True)
        raise typer.Exit(code=2) from error
    typer.echo(
        f"gold {version.dataset} v{version.version}: "
        + ", ".join(f"{split} {len(rows)}" for split, rows in version.splits.items())
    )
    run_dir = train_sft(version, settings, runs)
    typer.echo(f"adapter and run.json in {run_dir}")


@app.command("check-gpu")
def check_gpu_command(
    config: str = typer.Option("local-3060.yaml", help="Which config's base model to load."),
) -> None:
    """Loads the config's base model in 4-bit and reports GPU memory. Downloads the model on first use."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    settings = load_train_config(config)
    gpu = _gpu()
    typer.echo(f"gpu {gpu['name']}, {gpu['memory_gb']} GB, CUDA {gpu['cuda']}, bf16 {gpu['bf16']}")
    dtype = torch.bfloat16 if gpu["bf16"] else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        settings.base_model,
        revision=settings.revision,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype
        ),
        dtype=dtype,
        device_map={"": 0},
        use_kernels=_hub_kernels(),
    )
    used = torch.cuda.max_memory_allocated(0) / 1024**3
    typer.echo(f"{settings.base_model} loaded in 4-bit: {used:.2f} GB of {gpu['memory_gb']} GB used")
    del model


@app.command("eval")
def eval_command(
    run: Path = typer.Option(..., help="A run folder from `lake-train sft` (runs/<run id>)."),
    gold: str = typer.Option(..., help="The held-out gold version, e.g. gold/eval_holdout/v1, or a local folder."),
    limit: int = typer.Option(0, help="Evaluate only the first N examples (0: all)."),
    max_new_tokens: int = typer.Option(512, help="Longest answer to generate."),
    samples: bool = typer.Option(False, help="Also write every answer to samples.jsonl in the run folder."),
) -> None:
    """Compare the base model with base + adapter on held-out conversations. Writes eval.json and eval.md."""
    import json

    from train.evaluate import evaluate, load_generators, report, write_outputs

    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if record.get("status") != "succeeded":
        typer.echo(f"run {run.name} did not succeed; nothing to evaluate", err=True)
        raise typer.Exit(code=2)
    try:
        version = load_gold(gold)
    except GoldError as error:
        typer.echo(f"gold: {error}", err=True)
        raise typer.Exit(code=2) from error
    if record["gold"]["manifest_sha256"] == version.manifest_sha256:
        typer.echo("the evaluation gold is the training gold; use eval_holdout", err=True)
        raise typer.Exit(code=2)

    records = [row for split in ("eval", "train") for row in version.splits.get(split) or []]
    records = records[:limit] if limit else records
    _gpu()
    generators = load_generators(run, record, max_new_tokens, _hub_kernels())
    typer.echo(f"evaluating {len(records)} examples with base and adapter")
    scores = evaluate(records, generators, run / "samples.jsonl" if samples else None)
    evaluation = report(
        record, version, scores, {"max_new_tokens": max_new_tokens, "limit": limit, "decoding": "greedy"}
    )
    _, md_path = write_outputs(run, evaluation)
    typer.echo(md_path.read_text(encoding="utf-8"))
