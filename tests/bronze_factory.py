"""Writes bronze objects the way ShahAgent-BE does (key layout, gzip, field names), for tests.

The record shapes follow ShahAgent-BE/docs/ai-data-lake.md §4 and the C# builders:
AiTraceRecordBuilder, AiFeedbackEvents, AiTrainingConsentService, AiTrainingConsentSnapshotExporter,
DeleteContactCommandHandler and DataLakeEntityExporter.
"""

from __future__ import annotations

import gzip
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class BronzeWriter:
    def __init__(self, root: Path, prefix: str = "bronze") -> None:
        self.root = root
        self.prefix = prefix
        self._part = 0

    def write(
        self,
        dataset: str,
        records: list[dict[str, Any]],
        day: str,
        tenant_id: str | None = None,
        raw: list[bytes] | None = None,
    ) -> str:
        self._part += 1
        tenant = f"tenant_id={tenant_id}/" if tenant_id else ""
        name = "consent-" if dataset == "governance/consent_snapshots" else "part-"
        key = f"{self.prefix}/{dataset}/{tenant}dt={day}/{name}20261218T020000000Z-{self._part:04d}.jsonl.gz"
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(record, ensure_ascii=False).encode() for record in records] + (raw or [])
        path.write_bytes(gzip.compress(b"".join(line + b"\n" for line in lines)))
        return key


def new_id() -> str:
    return str(uuid.uuid4())


def trace(
    tenant_id: str,
    *,
    conversation_id: str | None = None,
    run_id: str | None = None,
    at: datetime,
    messages: list[dict[str, Any]] | None = None,
    completion: str | None = "Salam! Necə kömək edə bilərəm?",
    status: str = "Succeeded",
    use_case_id: str = "conversation.reply",
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema": "ai_trace.v1",
        "id": new_id(),
        "tenant_id": tenant_id,
        "created_at": iso(at),
        "activity_id": new_id(),
        "conversation_id": conversation_id,
        "run_id": run_id or new_id(),
        "use_case_id": use_case_id,
        "source": "chat",
        "model": "gpt-4.1",
        "response_model": "gpt-4.1-2025-04-14",
        "prompt_message_count": len(messages or []) or 2,
        "messages": messages
        or [
            {"role": "system", "content": "You are the clinic's assistant."},
            {"role": "user", "content": "Salam, qəbula yazılmaq istəyirəm."},
        ],
        "settings": {"temperature": 0.3, "max_tokens": 800, "tool_choice": "auto" if tools else "none"},
        "usage": {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
        "latency_ms": 900,
        "status": status,
    }
    if tools:
        record["tools"] = tools
    if completion is not None and status == "Succeeded":
        record["completion"] = {"content": completion}
    if status == "Failed":
        record["error_type"] = "HttpOperationException"
        record["error"] = "Service unavailable"
    return {key: value for key, value in record.items() if value is not None}


def feedback(
    tenant_id: str,
    kind: str,
    value: str | None,
    *,
    at: datetime,
    conversation_id: str | None = None,
    message_id: str | None = None,
    run_id: str | None = None,
    reason: str | None = None,
    actor_type: str = "employee",
    actor_id: str | None = None,
) -> dict[str, Any]:
    record = {
        "schema": "feedback.v1",
        "id": new_id(),
        "tenant_id": tenant_id,
        "created_at": iso(at),
        "kind": kind,
        "value": value,
        "reason": reason,
        "conversation_id": conversation_id,
        "message_id": message_id,
        "run_id": run_id,
        "actor_type": actor_type,
        "actor_id": (actor_id or new_id()) if actor_type == "employee" else None,
    }
    return record  # the backend writes nulls here (Dictionary<string, object?>)


def message_link(tenant_id: str, conversation_id: str, message_id: str, run_id: str, *, at: datetime) -> dict[str, Any]:
    return {
        "schema": "ai_message_link.v1",
        "id": new_id(),
        "tenant_id": tenant_id,
        "created_at": iso(at),
        "conversation_id": conversation_id,
        "message_id": message_id,
        "run_id": run_id,
    }


def consent(
    tenant_id: str,
    *,
    sharing: bool,
    terms_version: str | None,
    at: datetime,
    snapshot: bool = False,
    deleted_at: datetime | None = None,
    current_terms_version: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema": "consent.v1",
        "id": new_id(),
        "tenant_id": tenant_id,
        "created_at": iso(at),
        "ai_training_data_sharing": sharing,
        "terms_version": terms_version,
        "changed_at": iso(at) if terms_version or sharing else None,
    }
    if snapshot:
        record["workspace_deleted_at"] = iso(deleted_at) if deleted_at else None
        if current_terms_version is not None:
            record["current_terms_version"] = current_terms_version
    return record


def contact_deletion(tenant_id: str, contact_id: str, conversation_ids: list[str], *, at: datetime) -> dict[str, Any]:
    return {
        "schema": "deletion.v1",
        "id": new_id(),
        "tenant_id": tenant_id,
        "created_at": iso(at),
        "scope": "contact",
        "contact_id": contact_id,
        "conversation_ids": conversation_ids,
    }


def _entity(schema: str, tenant_id: str, row_id: str, updated_at: datetime, fields: dict[str, Any]) -> dict[str, Any]:
    # Entity times come from SQL Server without an offset, as the exporter writes them.
    naive = updated_at.astimezone(UTC).replace(tzinfo=None).isoformat(timespec="milliseconds")
    record = {
        "schema": schema,
        "id": new_id(),
        "tenant_id": tenant_id,
        "created_at": naive,
        "row_id": row_id,
        "updated_at": naive,
    }
    record.update({key: value for key, value in fields.items() if value is not None})
    return record


def conversation(
    tenant_id: str,
    conversation_id: str,
    *,
    updated_at: datetime,
    contact_ids: list[str] | None = None,
    needs_human_since: datetime | None = None,
    is_deleted: bool = False,
) -> dict[str, Any]:
    return _entity(
        "conversation.v1",
        tenant_id,
        conversation_id,
        updated_at,
        {
            "conversation_id": conversation_id,
            "created": updated_at.replace(tzinfo=None).isoformat(),
            "is_group": False,
            "ai_muted": False,
            "needs_human_since": needs_human_since.replace(tzinfo=None).isoformat() if needs_human_since else None,
            "is_spam": False,
            "is_deleted": is_deleted,
            "participants": [
                {"type": "Customer", "id": contact, "contact_id": contact} for contact in (contact_ids or [])
            ]
            + [{"type": "AiAssistant", "id": "00000000-0000-0000-0000-00000000a1a1"}],
        },
    )


def message(
    tenant_id: str,
    conversation_id: str,
    *,
    updated_at: datetime,
    text: str,
    sender_type: str = "Customer",
    message_id: str | None = None,
    is_deleted: bool = False,
    direction: str = "Inbound",
) -> dict[str, Any]:
    message_id = message_id or new_id()
    return _entity(
        "message.v1",
        tenant_id,
        message_id,
        updated_at,
        {
            "message_id": message_id,
            "conversation_id": conversation_id,
            "channel": "WhatsApp",
            "provider": "whatsapp",
            "direction": direction,
            "message_type": "Text",
            "status": "Received",
            "sender_type": sender_type,
            "sender_id": new_id(),
            "text": text,
            "is_deleted": is_deleted,
            "created": updated_at.replace(tzinfo=None).isoformat(),
        },
    )


def ai_activity(
    tenant_id: str,
    *,
    created_at: datetime,
    conversation_id: str | None = None,
    run_id: str | None = None,
    status: str = "Succeeded",
    function: str = "complete",
) -> dict[str, Any]:
    activity_id = new_id()
    return _entity(
        "ai_activity.v1",
        tenant_id,
        activity_id,
        created_at,
        {
            "activity_id": activity_id,
            "conversation_id": conversation_id,
            "run_id": run_id,
            "model": "gpt-4.1",
            "plugin": "chat",
            "function": function,
            "access_mode": "Read",
            "status": status,
            "triggered_by": "ai-assistant",
            "input_tokens": 120,
            "output_tokens": 30,
            "total_tokens": 150,
        },
    )


def json_line(record: dict[str, Any]) -> bytes:
    return json.dumps(record, ensure_ascii=False).encode()
