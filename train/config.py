"""Training run settings, from a YAML file in ``train/configs/``. Unknown keys are an error, so a typo
never silently falls back to a default."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

CONFIGS = Path(__file__).resolve().parent / "configs"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoraSettings(_Strict):
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: str | list[str] = "all-linear"


class TrainConfig(_Strict):
    base_model: str
    # A branch, tag or commit of the base model on the Hugging Face Hub. run.json records the commit it
    # resolved to; pin a commit here to make a run exactly repeatable.
    revision: str = "main"
    # Tried when the base model runs out of GPU memory (a smaller model of the same family).
    fallback_model: str | None = None
    load_in_4bit: bool = True
    # Passed to the tokenizer's chat template, e.g. {"enable_thinking": false} for Qwen3.
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    # Examples longer than this (prompt + answer, in tokens) are dropped, never cut: a cut example would
    # train on an answer without its question.
    max_seq_length: int = 1024
    lora: LoraSettings = Field(default_factory=LoraSettings)
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    gradient_checkpointing: bool = True
    learning_rate: float = 2e-4
    epochs: float = 2
    # -1: train for `epochs`. A positive number stops early (smoke tests).
    max_steps: int = -1
    warmup_ratio: float = 0.03
    lr_scheduler: Literal["cosine", "linear", "constant"] = "cosine"
    logging_steps: int = 5
    seed: int = 42


def load_train_config(path: Path | str) -> TrainConfig:
    path = Path(path)
    if not path.exists() and (CONFIGS / path).exists():
        path = CONFIGS / path
    with open(path, encoding="utf-8") as handle:
        return TrainConfig.model_validate(yaml.safe_load(handle))
