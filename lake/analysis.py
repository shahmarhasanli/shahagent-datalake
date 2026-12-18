"""Aggregates for understanding the lake before training. Used by ``notebooks/lake_analysis.ipynb``.

Every function returns a pandas DataFrame of counts, rates and lengths, never text. Workspaces appear
only as hashed ids.

Scope:
- **Operational** figures (volume, failures, latency, tokens, cost, tool use) describe how the service
  runs. Pass ``eligible_only=False`` to see every workspace.
- **Content-derived** figures (labels, languages, lengths) always use eligible workspaces only, the
  same set that may reach gold.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime

import pandas as pd
from pyiceberg.catalog import Catalog
from pyiceberg.expressions import AlwaysTrue, In

from lake.gold.builders import is_real_edit, sft_label
from lake.gold.runs import load_runs
from lake.gold.select import detect_language, last_user_text
from lake.governance import resolve, tenant_hash
from lake.silver import tables
from lake.storage import BronzeStore


def _rows(catalog: Catalog, name: str, tenants: frozenset[str] | None, columns: tuple[str, ...]) -> pd.DataFrame:
    if tenants is not None and not tenants:
        return pd.DataFrame(columns=list(columns))
    row_filter = In("tenant_id", sorted(tenants)) if tenants is not None else AlwaysTrue()
    table = tables.load(catalog, name)
    frame = table.scan(row_filter=row_filter, selected_fields=columns).to_arrow().to_pandas()
    if "tenant_id" in frame:
        frame["workspace"] = frame.pop("tenant_id").map(tenant_hash)
    return frame


def _scope(catalog: Catalog, eligible_only: bool, now: datetime | None, fallback: str | None) -> frozenset[str] | None:
    return resolve(catalog, now, fallback).eligible_tenants if eligible_only else None


def consent_funnel(
    catalog: Catalog, now: datetime | None = None, fallback_terms_version: str | None = None
) -> pd.DataFrame:
    """Known workspaces -> sharing on -> on the current terms -> not deleted (eligible)."""
    governance = resolve(catalog, now, fallback_terms_version)
    statuses = list(governance.workspaces.values())
    sharing = [s for s in statuses if s.sharing]
    current = [s for s in sharing if s.reason not in ("outdated_terms", "unknown_current_terms")]
    eligible = [s for s in statuses if s.eligible]
    return pd.DataFrame(
        {
            "stage": ["known", "sharing on", "on current terms", "eligible"],
            "workspaces": [len(statuses), len(sharing), len(current), len(eligible)],
        }
    )


def traces_by_day(
    catalog: Catalog,
    *,
    eligible_only: bool = True,
    now: datetime | None = None,
    fallback_terms_version: str | None = None,
) -> pd.DataFrame:
    """Per day, workspace, source, use case and model: traces, failures, latency and tokens."""
    frame = _rows(
        catalog,
        "ai_traces",
        _scope(catalog, eligible_only, now, fallback_terms_version),
        ("tenant_id", "created_at", "source", "use_case_id", "model", "status", "latency_ms",
         "input_tokens", "output_tokens"),
    )  # fmt: skip
    columns = ["day", "workspace", "source", "use_case_id", "model", "traces", "failed", "failure_rate",
               "latency_p50_ms", "latency_p95_ms", "input_tokens", "output_tokens"]  # fmt: skip
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame["day"] = frame["created_at"].dt.date
    frame["failed"] = frame["status"] != "Succeeded"
    keys = ["day", "workspace", "source", "use_case_id", "model"]
    grouped = frame.fillna({"source": "-", "use_case_id": "-", "model": "-"}).groupby(keys, dropna=False)
    result = grouped.agg(
        traces=("status", "size"),
        failed=("failed", "sum"),
        latency_p50_ms=("latency_ms", lambda values: values.quantile(0.5)),
        latency_p95_ms=("latency_ms", lambda values: values.quantile(0.95)),
        input_tokens=("input_tokens", "sum"),
        output_tokens=("output_tokens", "sum"),
    ).reset_index()
    result["failure_rate"] = result["failed"] / result["traces"]
    return result[columns]


def token_cost(traces: pd.DataFrame, prices_per_million: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Estimated cost per day and model from ``traces_by_day``. Prices are (input, output) per 1M
    tokens, passed in because they change; models without a price get no cost."""
    columns = ["day", "model", "input_tokens", "output_tokens", "cost"]
    if traces.empty:
        return pd.DataFrame(columns=columns)
    result = traces.groupby(["day", "model"], as_index=False)[["input_tokens", "output_tokens"]].sum()

    def cost(row) -> float | None:
        price = prices_per_million.get(row["model"])
        if price is None:
            return None
        return (row["input_tokens"] * price[0] + row["output_tokens"] * price[1]) / 1_000_000

    result["cost"] = result.apply(cost, axis=1)
    return result[columns]


def tool_usage(
    catalog: Catalog,
    *,
    eligible_only: bool = True,
    now: datetime | None = None,
    fallback_terms_version: str | None = None,
) -> pd.DataFrame:
    """Per plugin and function, from AI activities: calls, failures and failure rate."""
    frame = _rows(
        catalog, "ai_activities", _scope(catalog, eligible_only, now, fallback_terms_version),
        ("tenant_id", "plugin", "function", "status"),
    )  # fmt: skip
    columns = ["tool", "calls", "failed", "failure_rate"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame["tool"] = frame["plugin"].fillna("-") + "." + frame["function"].fillna("-")
    frame["failed"] = frame["status"] != "Succeeded"
    result = frame.groupby("tool").agg(calls=("status", "size"), failed=("failed", "sum")).reset_index()
    result["failure_rate"] = result["failed"] / result["calls"]
    return result.sort_values("calls", ascending=False, ignore_index=True)[columns]


def label_coverage(
    catalog: Catalog, now: datetime | None = None, fallback_terms_version: str | None = None
) -> pd.DataFrame:
    """For the eligible workspaces' sent replies: how many carry each quality signal."""
    runs = load_runs(catalog, resolve(catalog, now, fallback_terms_version).eligible_tenants).runs
    drafts = [run for run in runs if run.draft_sent_text is not None]
    counts = {
        "sent replies": len(runs),
        "posted by the AI": sum(run.sent_by_ai for run in runs),
        "drafts sent": len(drafts),
        "drafts edited before sending": sum(is_real_edit(run.draft_sent_text or "", run.completion) for run in drafts),
        "thumbs up (net)": sum(run.votes_up > run.votes_down for run in runs),
        "thumbs down (net)": sum(run.votes_down > run.votes_up for run in runs),
        "hand-off right after": sum(run.handoff_after for run in runs),
        "tool call rejected": sum(run.tool_rejected for run in runs),
        "a tool step failed": sum(run.activity_failed for run in runs),
        "used tools": sum(run.used_tools for run in runs),
        "usable for sft_chat": sum(sft_label(run, include_unlabelled=True) is not None for run in runs),
    }
    total = max(len(runs), 1)
    return pd.DataFrame(
        {
            "signal": list(counts),
            "replies": list(counts.values()),
            "share": [value / total for value in counts.values()],
        }
    )


def languages_and_lengths(
    catalog: Catalog,
    *,
    count_tokens: Callable[[str], int] | None = None,
    now: datetime | None = None,
    fallback_terms_version: str | None = None,
) -> pd.DataFrame:
    """One row per eligible sent reply: hashed workspace, language of the last user turn, and prompt
    and answer length in characters (and in tokens when ``count_tokens`` is given, e.g. a tokenizer)."""
    runs = load_runs(catalog, resolve(catalog, now, fallback_terms_version).eligible_tenants).runs
    rows = []
    for run in runs:
        prompt = json.dumps(run.messages, ensure_ascii=False)
        row = {
            "workspace": tenant_hash(run.tenant_id),
            "language": detect_language(last_user_text(run.messages)),
            "prompt_chars": len(prompt),
            "answer_chars": len(run.completion),
        }
        if count_tokens:
            row["prompt_tokens"] = count_tokens(prompt)
            row["answer_tokens"] = count_tokens(run.completion)
        rows.append(row)
    columns = ["workspace", "language", "prompt_chars", "answer_chars"]
    if count_tokens:
        columns += ["prompt_tokens", "answer_tokens"]
    return pd.DataFrame(rows, columns=columns)


def gold_versions(store: BronzeStore, gold_prefix: str = "gold") -> pd.DataFrame:
    """Every built gold version, from its manifest."""
    rows = []
    for key in store.list_keys(f"{gold_prefix}/"):
        if not key.endswith("/manifest.json"):
            continue
        manifest = json.loads(store.read(key))
        splits = manifest.get("splits", {})
        rows.append(
            {
                "dataset": manifest["dataset"],
                "version": manifest.get("version"),
                "created_at": manifest["created_at"],
                "train_rows": splits.get("train", {}).get("rows", 0),
                "eval_rows": splits.get("eval", {}).get("rows", 0),
                "eligible_workspaces": manifest["eligible_workspaces"],
                "redaction_version": manifest["redaction_version"],
                "pipeline_commit": manifest["pipeline_commit"],
            }
        )
    columns = ["dataset", "version", "created_at", "train_rows", "eval_rows", "eligible_workspaces",
               "redaction_version", "pipeline_commit"]  # fmt: skip
    return pd.DataFrame(rows, columns=columns).sort_values(["dataset", "version"], ignore_index=True)
