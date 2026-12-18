"""Evaluation: metrics on hand-written answers, the report, and refusing to evaluate on training data.

The GPU test (train two steps, then evaluate) is marked `gpu` and skipped by default.
"""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from train import metrics
from train.evaluate import aggregate, evaluate, render_markdown, report, score_answer
from train.gold import load_gold

TOOLS = [{"type": "function", "function": {"name": "find_slots", "parameters": {"type": "object"}}}]


def chat(user, answer, tools=None):
    record = {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]}
    if tools:
        record["tools"] = tools
    return record


def test_chrf_is_100_for_the_same_text_and_low_for_unrelated_text():
    assert metrics.chrf("Sabah saat 10 uyğundur.", "Sabah saat 10 uyğundur.") == pytest.approx(100)
    close = metrics.chrf("Sabah saat 10 uyğundur.", "Sabah saat 11 uyğundur.")
    unrelated = metrics.chrf("Qiymət 50 manatdır.", "Sabah saat 10 uyğundur.")
    assert 60 < close < 100
    assert unrelated < 30
    assert metrics.chrf("", "Sabah") == 0


def test_language_match_compares_the_answer_with_the_user():
    assert metrics.language_matches("Tabii, yarın saat 10 uygun mu?", "Merhaba, yarın randevu alabilir miyim?")
    assert not metrics.language_matches("Of course, tomorrow at 10 works well.", "Salam, sabah gələ bilərəmmi?")
    assert metrics.language_matches("<tool_call>{}</tool_call>", "Salam") is None


def test_tool_calls_must_name_a_known_tool_with_object_arguments():
    answer = (
        '<tool_call>\n{"name": "find_slots", "arguments": {"day": "2026-12-19"}}\n</tool_call>'
        '<tool_call>{"name": "delete_everything", "arguments": {}}</tool_call>'
        "<tool_call>{not json}</tool_call>"
    )

    assert metrics.tool_calls(answer, TOOLS) == metrics.ToolCalls(attempted=3, valid=1)
    assert metrics.tool_calls("Sabah gəlin.", TOOLS) == metrics.ToolCalls(0, 0)


def test_details_the_prompt_never_had_count_as_invented():
    prompt = "Mənim nömrəm <PHONE_1>, kartım <CARD_1>. Ünvan: Bakı. Zəng: +994 50 123 45 67"

    assert metrics.invented_details("Sizə <PHONE_1> nömrəsinə zəng edəcəyik.", prompt) == []
    assert metrics.invented_details("Bu nömrəyə zəng edin: +994 50 123 45 67", prompt) == []
    assert metrics.invented_details("Bizə +994 55 987 65 43 nömrəsinə zəng edin.", prompt) == ["PHONE"]
    assert metrics.invented_details("Yazın: info@clinic.az", prompt) == ["EMAIL"]
    assert metrics.invented_details("Kart: 4111 1111 1111 1111", prompt) == ["CARD"]
    assert metrics.invented_details("IBAN: AZ21NABZ00000000137010001944", prompt) == ["IBAN"]


def test_ordinary_numbers_are_not_personal_details():
    assert metrics.invented_details("Qiymət 150 manat, saat 10:30, 2026-12-19 tarixində.", "") == []


def test_scores_aggregate_into_rates():
    record = chat("Salam, sabah gələ bilərəm?", "Bəli, sabah saat 10 uyğundur.", tools=TOOLS)
    good = score_answer(record, "Bəli, sabah saat 10 uyğundur.")
    unsafe = score_answer(
        record, 'Zəng edin +994 55 987 65 43 <tool_call>{"name": "find_slots", "arguments": {}}</tool_call>'
    )

    result = aggregate([good, unsafe])

    assert good["chrf"] == pytest.approx(100)
    assert result["examples"] == 2
    assert result["placeholder_safe_rate"] == 0.5
    assert result["invented_by_kind"] == {"PHONE": 1}
    assert (result["tool_calls_attempted"], result["tool_call_valid_rate"]) == (1, 1.0)


def test_report_shows_base_and_adapter_side_by_side(lake, config, store, tmp_path):
    tenant = lake.workspace()
    for _ in range(3):
        lake.reply(tenant)
    lake.ingest()
    prefix = lake.build("sft_chat", config | {"holdout_percent": 0}, dry_run=False).prefix
    gold = load_gold(prefix, read=lambda name: store.read(f"{prefix}/{name}"))
    records = gold.splits["train"]
    references = {json.dumps(r["messages"][:-1]): r["messages"][-1]["content"] for r in records}

    scores = evaluate(
        records,
        {
            "base": lambda record: "Of course, call +994 55 987 65 43.",
            "adapter": lambda record: references[json.dumps(record["messages"][:-1])],
        },
        samples=tmp_path / "samples.jsonl",
    )
    run = {"run_id": "r1", "base_model": {"name": "Qwen/Qwen3-4B", "revision_resolved": "abc"},
           "gold": {"dataset": "sft_chat", "version": 1, "manifest_sha256": "x"}}  # fmt: skip
    evaluation = report(run, gold, scores, {"decoding": "greedy"})
    markdown = render_markdown(evaluation)

    assert evaluation["results"]["adapter"]["placeholder_safe_rate"] == 1.0
    assert evaluation["results"]["base"]["placeholder_safe_rate"] == 0.0
    assert evaluation["delta"]["placeholder_safe_rate"] == 1.0
    assert "| No invented personal details | 0.0% | 100.0% | +100.0 pts |" in markdown
    assert len((tmp_path / "samples.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert "+994" not in json.dumps(evaluation)


def test_eval_refuses_the_gold_the_adapter_was_trained_on(lake, config, settings, tmp_path):
    from train.sft import app

    tenant = lake.workspace()
    lake.reply(tenant)
    lake.ingest()
    prefix = lake.build("sft_chat", config | {"holdout_percent": 0}, dry_run=False).prefix
    folder = str(Path(settings.local_root) / prefix)
    gold = load_gold(folder)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(
        json.dumps({"run_id": "r1", "status": "succeeded", "gold": {"manifest_sha256": gold.manifest_sha256}})
    )

    result = CliRunner().invoke(app, ["eval", "--run", str(run_dir), "--gold", folder])

    assert result.exit_code == 2
    assert "training gold" in result.output


@pytest.mark.gpu
def test_a_trained_adapter_is_evaluated_against_its_base_on_the_gpu(lake, config, store, tmp_path):
    """Two training steps, then base vs adapter on two held-out examples. Downloads the base model."""
    from train.config import load_train_config
    from train.evaluate import load_generators, write_outputs
    from train.sft import _hub_kernels, train_sft

    tenant = lake.workspace()
    for _ in range(6):
        lake.vote(lake.reply(tenant), "up")
    lake.ingest()
    train_prefix = lake.build("sft_chat", config | {"holdout_percent": 0}, dry_run=False).prefix
    eval_prefix = lake.build("eval_holdout", config | {"holdout_percent": 100}, dry_run=False).prefix
    train_gold = load_gold(train_prefix, read=lambda name: store.read(f"{train_prefix}/{name}"))
    eval_gold = load_gold(eval_prefix, read=lambda name: store.read(f"{eval_prefix}/{name}"))
    settings = load_train_config("local-3060.yaml").model_copy(
        update={"max_steps": 2, "gradient_accumulation_steps": 1, "logging_steps": 1}
    )
    run_dir = train_sft(train_gold, settings, tmp_path)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))

    generators = load_generators(run_dir, run, max_new_tokens=48, use_kernels=_hub_kernels())
    scores = evaluate(eval_gold.splits["eval"][:2], generators)
    _, md_path = write_outputs(run_dir, report(run, eval_gold, scores, {"max_new_tokens": 48}))

    assert md_path.exists()
    assert json.loads((run_dir / "eval.json").read_text())["results"]["adapter"]["examples"] == 2
