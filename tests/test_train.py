"""Training helpers on CPU with no downloads: configs, gold loading and checksums, formatting, lineage.

The end-to-end GPU test is marked `gpu` and skipped by default (run it with `uv run --group train pytest -m gpu`).
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from train.config import CONFIGS, TrainConfig, load_train_config
from train.formatting import hf_messages, prepare
from train.gold import GoldError, load_gold
from train.lineage import new_run_id, run_record, write_run_record


class FakeTokenizer:
    """A chat template like ChatML: one token per whitespace-separated word."""

    def __init__(self, history_differs: bool = False):
        self.history_differs = history_differs
        self.calls = []

    def apply_chat_template(self, conversation, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
        self.calls.append({"tools": tools, **kwargs})
        text = "".join(f"<{m['role']}> {m['content']} </{m['role']}> " for m in conversation[:-1])
        last = conversation[-1]
        if add_generation_prompt:
            return text + f"<{last['role']}> {last['content']} </{last['role']}> <assistant> "
        prefix = "<history> " if self.history_differs else ""
        return prefix + text + f"<assistant> {last['content']} </assistant> "

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def chat(answer="Sabah saat 10 uyğundur.", user="Sabah gələ bilərəm?", tools=None):
    record = {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]}
    if tools:
        record["tools"] = tools
    return record


@pytest.fixture
def gold_version(lake, config):
    tenant = lake.workspace()
    for _ in range(4):
        lake.vote(lake.reply(tenant), "up")
    lake.ingest()
    result = lake.build("sft_chat", config | {"holdout_percent": 0}, dry_run=False)
    return result.prefix


def test_shipped_configs_load():
    names = sorted(path.name for path in CONFIGS.glob("*.yaml"))

    assert names == ["local-3060.yaml", "runpod-24gb.yaml"]
    local = load_train_config("local-3060.yaml")
    assert (local.base_model, local.load_in_4bit, local.max_seq_length) == ("Qwen/Qwen3-4B", True, 1024)
    assert local.fallback_model == "Qwen/Qwen3-1.7B"
    assert load_train_config("runpod-24gb.yaml").base_model == "Qwen/Qwen3-8B"


def test_a_misspelt_config_key_is_an_error():
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({"base_model": "x", "learning_rat": 1e-4})


def test_gold_loads_from_the_store_and_its_folder(gold_version, store, settings):
    from_store = load_gold(gold_version, read=lambda name: store.read(f"{gold_version}/{name}"))
    from_folder = load_gold(str(Path(settings.local_root) / gold_version))

    assert (from_store.dataset, from_store.version) == ("sft_chat", 1)
    assert len(from_store.splits["train"]) == 4
    assert from_folder.manifest_sha256 == from_store.manifest_sha256


def test_a_changed_gold_file_fails_the_checksum(gold_version, settings):
    folder = Path(settings.local_root) / gold_version
    train = folder / "train.jsonl"
    train.write_bytes(train.read_bytes().replace(b'"assistant"', b'"assistant" ', 1))

    with pytest.raises(GoldError, match="checksum"):
        load_gold(str(folder))


def test_a_dry_run_manifest_is_not_a_gold_version(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"dataset": "sft_chat", "splits": {}}))

    with pytest.raises(GoldError, match="dry-run"):
        load_gold(str(tmp_path))


def test_prepare_trains_on_the_answer_only_and_passes_tools_and_template_options():
    tools = [{"type": "function", "function": {"name": "find_slots", "parameters": {}}}]
    tokenizer = FakeTokenizer()

    prepared = prepare(
        [chat(tools=tools)], tokenizer, max_seq_length=100, chat_template_kwargs={"enable_thinking": False}
    )

    row = prepared.rows[0]
    assert row["prompt"].endswith("<assistant> ")
    assert row["completion"] == "Sabah saat 10 uyğundur. </assistant>"
    assert "Sabah gələ bilərəm?" in row["prompt"] and "Sabah gələ bilərəm?" not in row["completion"]
    assert all(call == {"tools": tools, "enable_thinking": False} for call in tokenizer.calls)


def test_prepare_drops_long_examples_instead_of_cutting_them():
    prepared = prepare([chat(), chat(answer=" ".join(["söz"] * 200))], FakeTokenizer(), max_seq_length=50)

    assert prepared.summary() | {"max_tokens": 0} == {
        "kept": 1, "dropped_too_long": 1, "dropped_template_mismatch": 0, "max_tokens": 0,
    }  # fmt: skip


def test_prepare_drops_examples_whose_template_renders_history_differently():
    prepared = prepare([chat()], FakeTokenizer(history_differs=True), max_seq_length=100)

    assert prepared.summary()["dropped_template_mismatch"] == 1
    assert prepared.rows == []


def test_tool_call_arguments_become_objects():
    messages = hf_messages(
        [{"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "find_slots", "arguments": '{"day": "2026-12-19"}'}},
        ]}]
    )  # fmt: skip

    assert messages[0]["content"] == ""
    assert messages[0]["tool_calls"][0]["function"]["arguments"] == {"day": "2026-12-19"}


def test_run_json_names_the_exact_gold_version_and_base_model(gold_version, store, tmp_path):
    gold = load_gold(gold_version, read=lambda name: store.read(f"{gold_version}/{name}"))
    config = load_train_config("local-3060.yaml")
    run_id = new_run_id(gold)

    path = write_run_record(
        tmp_path / run_id,
        run_record(
            run_id=run_id, gold=gold, config=config, base_model=config.base_model, revision_resolved="abc123",
            fallback_used=False, examples={"train": {"kept": 4}}, gpu={"name": "test"}, status="succeeded",
            log_history=[{"step": 5, "loss": 1.5, "grad_norm": 0.3}, {"step": 10, "eval_loss": 1.2}, {"step": 10}],
        ),
    )  # fmt: skip
    record = json.loads(path.read_text(encoding="utf-8"))

    assert run_id.endswith("-sft_chat-v1")
    assert record["gold"]["version"] == 1
    assert record["gold"]["manifest_sha256"] == gold.manifest_sha256
    assert record["gold"]["files"]["train.jsonl"]["rows"] == 4
    assert record["base_model"] == {
        "name": "Qwen/Qwen3-4B", "revision_requested": "main", "revision_resolved": "abc123", "fallback_used": False,
    }  # fmt: skip
    assert record["config"]["lora"]["r"] == 16
    assert record["trainer_commit"]
    assert record["loss_curve"] == [{"step": 5, "loss": 1.5}, {"step": 10, "eval_loss": 1.2}]
    assert "shahagent-datalake" in record["libraries"]


@pytest.mark.gpu
def test_a_short_qlora_run_on_the_gpu_writes_an_adapter_and_lineage(gold_version, store, tmp_path):
    """Two optimizer steps of the local config on fixture gold. Downloads the base model (several GB)."""
    import torch

    from train.sft import train_sft

    assert torch.cuda.is_available()
    gold = load_gold(gold_version, read=lambda name: store.read(f"{gold_version}/{name}"))
    config = load_train_config("local-3060.yaml").model_copy(
        update={"max_steps": 2, "gradient_accumulation_steps": 1, "logging_steps": 1}
    )

    run_dir = train_sft(gold, config, tmp_path)

    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "succeeded"
    assert record["gpu"]["name"]
    assert (run_dir / "adapter" / "adapter_config.json").exists()
