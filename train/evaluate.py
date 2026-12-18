"""``lake-train eval``: base model vs base + adapter on held-out conversations.

Both models answer every prompt of an ``eval_holdout`` (or any chat) gold version with greedy decoding,
using one 4-bit load: the base answers with the adapter switched off. Reports aggregates only
(``eval.json`` and ``eval.md`` in the run folder). Answers themselves go to ``samples.jsonl`` only when
asked for, in the gitignored run folder.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lake.gold.select import last_user_text
from train import metrics
from train.formatting import split_prompt
from train.gold import GoldVersion

MODELS = ("base", "adapter")


def score_answer(record: dict[str, Any], answer: str) -> dict[str, Any]:
    prompt_messages, reference = split_prompt(record)
    tools = record.get("tools")
    prompt_text = json.dumps(prompt_messages, ensure_ascii=False)
    calls = metrics.tool_calls(answer, tools)
    return {
        "chrf": metrics.chrf(answer, reference["content"]),
        "language_match": metrics.language_matches(answer, last_user_text(prompt_messages)),
        "has_tools": bool(tools),
        "tool_calls_attempted": calls.attempted,
        "tool_calls_valid": calls.valid,
        "invented": metrics.invented_details(answer, prompt_text),
        "answer_chars": len(answer),
        "reference_chars": len(reference["content"]),
    }


def aggregate(scores: list[dict[str, Any]]) -> dict[str, Any]:
    if not scores:
        return {"examples": 0}
    judged = [s["language_match"] for s in scores if s["language_match"] is not None]
    with_tools = [s for s in scores if s["has_tools"]]
    attempted = sum(s["tool_calls_attempted"] for s in with_tools)
    invented = Counter(kind for s in scores for kind in s["invented"])
    unsafe = sum(1 for s in scores if s["invented"])
    return {
        "examples": len(scores),
        "chrf_mean": round(statistics.fmean(s["chrf"] for s in scores), 2),
        "language_match_rate": round(sum(judged) / len(judged), 4) if judged else None,
        "tool_examples": len(with_tools),
        "tool_calls_attempted": attempted,
        "tool_call_valid_rate": round(sum(s["tool_calls_valid"] for s in with_tools) / attempted, 4)
        if attempted
        else None,
        "placeholder_safe_rate": round(1 - unsafe / len(scores), 4),
        "invented_by_kind": dict(sorted(invented.items())),
        "answer_chars_median": statistics.median(s["answer_chars"] for s in scores),
        "reference_chars_median": statistics.median(s["reference_chars"] for s in scores),
    }


def _delta(base: dict[str, Any], adapter: dict[str, Any]) -> dict[str, float | None]:
    keys = ("chrf_mean", "language_match_rate", "tool_call_valid_rate", "placeholder_safe_rate", "answer_chars_median")
    return {
        key: None if base.get(key) is None or adapter.get(key) is None else round(adapter[key] - base[key], 4)
        for key in keys
    }


def report(
    run: dict[str, Any], gold: GoldVersion, scores: dict[str, list[dict[str, Any]]], settings: dict[str, Any]
) -> dict[str, Any]:
    results = {model: aggregate(scores[model]) for model in MODELS}
    return {
        "run_id": run["run_id"],
        "created_at": datetime.now(UTC).isoformat(),
        "base_model": run["base_model"],
        "trained_on": {key: run["gold"][key] for key in ("dataset", "version", "manifest_sha256")},
        "evaluated_on": {
            "dataset": gold.dataset,
            "version": gold.version,
            "manifest_sha256": gold.manifest_sha256,
        },
        "settings": settings,
        "results": results,
        "delta": _delta(results["base"], results["adapter"]),
    }


def _fmt(value: Any, percent: bool = False) -> str:
    if value is None:
        return "–"
    if percent:
        return f"{value * 100:.1f}%"
    return f"{value:g}" if isinstance(value, float) else str(value)


def render_markdown(evaluation: dict[str, Any]) -> str:
    base, adapter, delta = evaluation["results"]["base"], evaluation["results"]["adapter"], evaluation["delta"]
    rows = [
        ("Similarity to the sent reply (chrF, 0-100)", "chrf_mean", False),
        ("Answer in the user's language", "language_match_rate", True),
        ("Valid tool calls (of those attempted)", "tool_call_valid_rate", True),
        ("No invented personal details", "placeholder_safe_rate", True),
        ("Median answer length (characters)", "answer_chars_median", False),
    ]
    trained, evaluated = evaluation["trained_on"], evaluation["evaluated_on"]
    lines = [
        f"# Evaluation: {evaluation['run_id']}",
        "",
        f"- Base model: `{evaluation['base_model']['name']}` "
        f"({(evaluation['base_model'].get('revision_resolved') or 'unresolved')[:12]})",
        f"- Trained on: {trained['dataset']} v{trained['version']}",
        f"- Evaluated on: {evaluated['dataset']} v{evaluated['version']}, {base['examples']} examples "
        f"({base.get('tool_examples', 0)} with tools)",
        f"- Median sent reply: {_fmt(base.get('reference_chars_median'))} characters",
        "",
        "| Metric | Base | Adapter | Change |",
        "|---|---|---|---|",
    ]
    for label, key, percent in rows:
        change = delta.get(key)
        sign = "" if change is None or change < 0 else "+"
        shown = "–" if change is None else (f"{sign}{change * 100:.1f} pts" if percent else f"{sign}{change:g}")
        lines.append(f"| {label} | {_fmt(base.get(key), percent)} | {_fmt(adapter.get(key), percent)} | {shown} |")
    invented = {model: evaluation["results"][model].get("invented_by_kind") or {} for model in MODELS}
    if any(invented.values()):
        lines += ["", "Invented details by kind: " + "; ".join(f"{m} {invented[m] or 'none'}" for m in MODELS)]
    lines += [
        "",
        "chrF compares characters with the reply staff actually sent: higher is closer, not necessarily better.",
        "Read it together with the safety and language rows.",
        "",
    ]
    return "\n".join(lines)


Generate = Callable[[dict[str, Any]], str]


def evaluate(
    records: list[dict[str, Any]], generate: dict[str, Generate], samples: Path | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Scores each model's answer to every record. ``generate`` maps a model name to a function that
    answers one record. With ``samples``, writes the answers to that file (local, gitignored)."""
    scores: dict[str, list[dict[str, Any]]] = {model: [] for model in MODELS}
    handle = open(samples, "w", encoding="utf-8") if samples else None
    try:
        for index, record in enumerate(records):
            answers = {model: generate[model](record) for model in MODELS}
            for model in MODELS:
                scores[model].append(score_answer(record, answers[model]))
            if handle:
                handle.write(json.dumps({"index": index, **answers}, ensure_ascii=False) + "\n")
    finally:
        if handle:
            handle.close()
    return scores


def load_generators(run_dir: Path, run: dict[str, Any], max_new_tokens: int, use_kernels: bool) -> dict[str, Generate]:
    """One 4-bit load of the base model with the run's adapter on top. The base answers with the adapter
    switched off."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    config = run["config"]
    base_name = run["base_model"]["name"]
    revision = run["base_model"].get("revision_resolved") or config["revision"]
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(run_dir / "adapter")
    model = AutoModelForCausalLM.from_pretrained(
        base_name,
        revision=revision,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype
        )
        if config["load_in_4bit"]
        else None,
        dtype=dtype,
        device_map={"": 0},
        use_kernels=use_kernels,
    )
    model = PeftModel.from_pretrained(model, run_dir / "adapter")
    model.eval()
    template_kwargs = config.get("chat_template_kwargs") or {}

    def answer(record: dict[str, Any]) -> str:
        prompt_messages, _ = split_prompt(record)
        inputs = tokenizer.apply_chat_template(
            prompt_messages,
            tools=record.get("tools") or None,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **template_kwargs,
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    def base(record: dict[str, Any]) -> str:
        with model.disable_adapter():
            return answer(record)

    return {"base": base, "adapter": answer}


def write_outputs(run_dir: Path, evaluation: dict[str, Any]) -> tuple[Path, Path]:
    json_path, md_path = run_dir / "eval.json", run_dir / "eval.md"
    json_path.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(evaluation), encoding="utf-8")
    return json_path, md_path
