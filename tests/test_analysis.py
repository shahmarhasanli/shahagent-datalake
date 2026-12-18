"""Analysis aggregates, and committed notebooks carrying no outputs."""

import json
from pathlib import Path

from lake import analysis
from lake.governance import tenant_hash
from tests import bronze_factory as bf
from tests.lake_builder import DAY


def test_consent_funnel_counts_each_stage(lake):
    lake.workspace()
    lake.workspace(terms="2026-06")
    lake.workspace(sharing=False, terms=None)
    lake.ingest()

    funnel = analysis.consent_funnel(lake.catalog)

    assert funnel["workspaces"].tolist() == [3, 2, 1, 1]


def test_traces_by_day_counts_failures_and_tokens_for_eligible_workspaces_only(lake):
    eligible, silent = lake.workspace(), lake.workspace(sharing=False, terms=None)
    lake.reply(eligible)
    lake.reply(eligible)
    lake.bronze.write("ai_traces", [bf.trace(eligible, at=lake.reply(eligible)["at"], status="Failed")], DAY, eligible)
    lake.reply(silent)
    lake.ingest()

    traces = analysis.traces_by_day(lake.catalog)
    everyone = analysis.traces_by_day(lake.catalog, eligible_only=False)

    assert set(traces["workspace"]) == {tenant_hash(eligible)}
    assert traces["traces"].sum() == 4
    assert traces["failed"].sum() == 1
    assert traces["input_tokens"].sum() == 4 * 120
    assert set(everyone["workspace"]) == {tenant_hash(eligible), tenant_hash(silent)}


def test_token_cost_prices_only_known_models(lake):
    tenant = lake.workspace()
    lake.reply(tenant)
    lake.ingest()

    cost = analysis.token_cost(analysis.traces_by_day(lake.catalog), {"gpt-4.1": (2.0, 8.0)})

    assert cost["cost"].iloc[0] == (120 * 2.0 + 30 * 8.0) / 1_000_000
    assert analysis.token_cost(analysis.traces_by_day(lake.catalog), {})["cost"].isna().all()


def test_tool_usage_reports_failure_rate(lake):
    tenant = lake.workspace()
    run = lake.reply(tenant, tools=True)
    lake.bronze.write("entities/ai_activities", [
        bf.ai_activity(tenant, created_at=run["at"], run_id=run["run"], function="find_slots"),
        bf.ai_activity(tenant, created_at=run["at"], run_id=run["run"], function="find_slots", status="Failed"),
    ], DAY, tenant)  # fmt: skip
    lake.ingest()

    usage = analysis.tool_usage(lake.catalog)

    row = usage[usage["tool"] == "chat.find_slots"].iloc[0]
    assert (row["calls"], row["failed"], row["failure_rate"]) == (2, 1, 0.5)


def test_label_coverage_counts_each_signal(lake):
    tenant = lake.workspace()
    lake.vote(lake.reply(tenant), "up")
    lake.vote(lake.reply(tenant), "down")
    edited = lake.reply(tenant, sent_by_ai=False)
    lake.label(edited, "draft_sent", "Tamamilə başqa cavab, sabah gəlin.", run_id=edited["run"])
    lake.reply(tenant, sent_by_ai=False)  # a draft nobody sent: not a sent reply
    lake.ingest()

    coverage = dict(zip(*analysis.label_coverage(lake.catalog)[["signal", "replies"]].T.values, strict=True))

    assert coverage["sent replies"] == 3
    assert coverage["drafts sent"] == 1
    assert coverage["drafts edited before sending"] == 1
    assert coverage["thumbs up (net)"] == 1
    assert coverage["thumbs down (net)"] == 1
    assert coverage["usable for sft_chat"] == 1


def test_languages_and_lengths_hold_no_text(lake):
    tenant = lake.workspace()
    lake.reply(tenant, user="Merhaba, randevu almak istiyorum.", answer="Tabii, yarın saat 10 uygun.")
    lake.ingest()

    frame = analysis.languages_and_lengths(lake.catalog, count_tokens=lambda text: len(text.split()))

    assert frame.columns.tolist() == [
        "workspace",
        "language",
        "prompt_chars",
        "answer_chars",
        "prompt_tokens",
        "answer_tokens",
    ]
    assert frame.iloc[0]["language"] == "tr"
    assert frame.iloc[0]["answer_chars"] == len("Tabii, yarın saat 10 uygun.")


def test_gold_versions_lists_each_manifest(lake, config):
    tenant = lake.workspace()
    for _ in range(3):
        lake.reply(tenant)
    lake.ingest()
    lake.build("sft_chat", config | {"holdout_percent": 0}, dry_run=False)
    lake.build("sft_chat", config | {"holdout_percent": 0}, dry_run=False)

    versions = analysis.gold_versions(lake.store)

    assert versions[["dataset", "version", "train_rows"]].values.tolist() == [["sft_chat", 1, 3], ["sft_chat", 2, 3]]


def test_committed_notebooks_have_no_outputs():
    notebooks = sorted(Path(__file__).resolve().parents[1].joinpath("notebooks").glob("*.ipynb"))

    assert notebooks, "expected notebooks/lake_analysis.ipynb"
    for path in notebooks:
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] == "code":
                assert cell.get("outputs") == [] and cell.get("execution_count") is None, (
                    f"{path.name} has saved outputs: clear them before committing (they can hold data)"
                )
