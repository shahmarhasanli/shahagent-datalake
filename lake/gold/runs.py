"""Loads one AI reply per run from silver, for eligible workspaces only, with every label joined to it.

A run is one AI turn: it can hold several completions (tool calls, then the answer), each its own
trace with the same ``run_id``. The run's last trace holds the whole exchange, so it is the example.

Labels (backend doc §4.2), joined by ``run_id``:
- ``thumbs``: on a message; reaches its run through ``message_links``. Each person's latest vote
  counts; ``cleared`` takes theirs back.
- ``draft_sent``: staff sent the run's draft, edited or not; the value is the text sent.
- ``handoff``: the conversation went to people; it marks the AI's last sent reply before it.
- ``tool_action_rejected``: staff rejected a tool call the run asked for.
- failed AI activities in the run (from ``ai_activities``).

A reply is *sent* when the AI posted it (a message link) or staff sent it as a draft. Unsent replies
(drafts nobody used, internal completions) never become examples.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pyiceberg.catalog import Catalog
from pyiceberg.expressions import AlwaysTrue, BooleanExpression, In

from lake.silver import tables

GOOD_ACTIVITY_STATUSES = frozenset({"Succeeded"})


@dataclass
class Run:
    key: str
    tenant_id: str
    conversation_id: str | None
    created_at: datetime
    use_case_id: str | None
    model: str | None
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    completion: str
    sent_by_ai: bool = False
    votes_up: int = 0
    votes_down: int = 0
    draft_sent_text: str | None = None
    handoff_after: bool = False
    tool_rejected: bool = False
    activity_failed: bool = False
    labels: set[str] = field(default_factory=set)

    @property
    def sent(self) -> bool:
        return self.sent_by_ai or self.draft_sent_text is not None

    @property
    def used_tools(self) -> bool:
        return any(message.get("tool_calls") for message in self.messages if message.get("role") == "assistant")


@dataclass
class SilverView:
    runs: list[Run]
    snapshot_ids: dict[str, int | None]


def _scan(catalog: Catalog, name: str, snapshot_ids: dict[str, int | None], row_filter: BooleanExpression):
    table = tables.load(catalog, name)
    snapshot_id = table.current_snapshot().snapshot_id if table.current_snapshot() else None
    snapshot_ids[name] = snapshot_id
    if snapshot_id is None:
        return []
    return table.scan(row_filter=row_filter, snapshot_id=snapshot_id).to_arrow().to_pylist()


def load_runs(catalog: Catalog, eligible_tenants: frozenset[str]) -> SilverView:
    """Every sent AI reply of the eligible workspaces, with its labels. Reads each table at its
    current snapshot and returns the snapshot ids, so a manifest can name exactly what was read."""
    snapshot_ids: dict[str, int | None] = {}
    if not eligible_tenants:
        for name in ("ai_traces", "feedback", "message_links", "ai_activities", "deletions"):
            _scan(catalog, name, snapshot_ids, AlwaysTrue())
        return SilverView([], snapshot_ids)

    tenant_filter = In("tenant_id", sorted(eligible_tenants))
    traces = _scan(catalog, "ai_traces", snapshot_ids, tenant_filter)
    feedback = _scan(catalog, "feedback", snapshot_ids, tenant_filter)
    links = _scan(catalog, "message_links", snapshot_ids, tenant_filter)
    activities = _scan(catalog, "ai_activities", snapshot_ids, tenant_filter)
    deletions = _scan(catalog, "deletions", snapshot_ids, tenant_filter)

    # Deletions are applied to silver already; skipping them here too means a gold build can never
    # pick up a deleted contact's conversation, even between an ingest and its deletion step.
    deleted = {
        (row["tenant_id"], conversation.lower())
        for row in deletions
        for conversation in json.loads(row["conversation_ids"] or "[]")
    }

    runs = _final_traces(traces, deleted)
    by_key = {(run.tenant_id, run.key): run for run in runs}

    for link in links:
        run = by_key.get((link["tenant_id"], link["run_id"]))
        if run:
            run.sent_by_ai = True

    _apply_votes(feedback, links, by_key)
    _apply_drafts_and_rejections(feedback, by_key)
    _apply_handoffs(feedback, runs)

    for activity in activities:
        run = by_key.get((activity["tenant_id"], activity["run_id"])) if activity["run_id"] else None
        if run and activity["status"] not in GOOD_ACTIVITY_STATUSES:
            run.activity_failed = True

    return SilverView([run for run in runs if run.sent], snapshot_ids)


def _final_traces(traces: list[dict[str, Any]], deleted: set[tuple[str, str]]) -> list[Run]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in traces:
        if row["status"] != "Succeeded":
            continue
        if row["conversation_id"] and (row["tenant_id"], row["conversation_id"]) in deleted:
            continue
        key = (row["tenant_id"], row["run_id"] or row["id"])
        if key not in latest or (row["created_at"], row["id"]) > (latest[key]["created_at"], latest[key]["id"]):
            latest[key] = row

    runs = []
    for (tenant_id, key), row in latest.items():
        if not (row["completion"] or "").strip():
            continue  # the run ended on a tool call or produced nothing to learn from
        runs.append(
            Run(
                key=key,
                tenant_id=tenant_id,
                conversation_id=row["conversation_id"],
                created_at=row["created_at"],
                use_case_id=row["use_case_id"],
                model=row["model"],
                messages=json.loads(row["messages_json"] or "[]"),
                tools=json.loads(row["tools_json"]) if row["tools_json"] else None,
                completion=row["completion"],
            )
        )
    return sorted(runs, key=lambda run: (run.created_at, run.key))


def _apply_votes(feedback: list[dict], links: list[dict], by_key: dict[tuple[str, str], Run]) -> None:
    message_run = {(link["tenant_id"], link["message_id"].lower()): link["run_id"] for link in links}
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in feedback:
        if row["kind"] != "thumbs" or not row["message_id"]:
            continue
        key = (row["tenant_id"], row["message_id"].lower(), row["actor_id"] or "")
        if key not in latest or (row["created_at"], row["id"]) > (latest[key]["created_at"], latest[key]["id"]):
            latest[key] = row
    for (tenant_id, message_id, _), row in latest.items():
        run_id = row["run_id"] or message_run.get((tenant_id, message_id))
        run = by_key.get((tenant_id, run_id)) if run_id else None
        if run is None:
            continue
        if row["value"] == "up":
            run.votes_up += 1
        elif row["value"] == "down":
            run.votes_down += 1


def _apply_drafts_and_rejections(feedback: list[dict], by_key: dict[tuple[str, str], Run]) -> None:
    latest_draft: dict[tuple[str, str], dict[str, Any]] = {}
    for row in feedback:
        if not row["run_id"]:
            continue
        key = (row["tenant_id"], row["run_id"])
        if row["kind"] == "draft_sent":
            if key not in latest_draft or row["created_at"] > latest_draft[key]["created_at"]:
                latest_draft[key] = row
        elif row["kind"] == "tool_action_rejected" and key in by_key:
            by_key[key].tool_rejected = True
    for key, row in latest_draft.items():
        if key in by_key:
            by_key[key].draft_sent_text = row["value"] or ""


def _apply_handoffs(feedback: list[dict], runs: list[Run]) -> None:
    sent_by_conversation: dict[tuple[str, str], list[Run]] = defaultdict(list)
    for run in runs:  # already in time order
        if run.conversation_id and run.sent:
            sent_by_conversation[(run.tenant_id, run.conversation_id)].append(run)
    for row in feedback:
        if row["kind"] != "handoff" or not row["conversation_id"]:
            continue
        before = [run for run in sent_by_conversation.get((row["tenant_id"], row["conversation_id"]), [])
                  if run.created_at <= row["created_at"]]  # fmt: skip
        if before:
            before[-1].handoff_after = True
