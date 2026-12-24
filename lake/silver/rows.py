"""Turns one parsed bronze record into one silver row, removing personal details on the way.

Free text that is redacted: trace messages (content, tool-call arguments, author names), completions,
errors, staff-sent draft text and hand-off reasons, vote and rejection notes, chat message text and
subjects. Ids, codes, counts and times are kept as they are.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from typing import Any

from lake.schemas import (
    AiActivityV1,
    AiMessageLinkV1,
    AiTraceV1,
    BronzeRecord,
    ConsentV1,
    ConversationV1,
    DeletionV1,
    FeedbackV1,
    MessageV1,
)
from lake.silver.redact import REDACTION_VERSION, Redactor

# Feedback kinds whose value is free text, and those whose reason is.
_FREE_TEXT_VALUE = frozenset({"draft_sent", "handoff"})
_FREE_TEXT_REASON = frozenset({"thumbs", "tool_action_approved", "tool_action_rejected"})


def _str(value: Any) -> str | None:
    return None if value is None else str(value)


def _json(value: Any) -> str | None:
    return None if value is None else json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _scope(record: BronzeRecord, *candidates: Any) -> str:
    """The redaction scope: the conversation when known, else the closest stable id."""
    for candidate in candidates:
        if candidate:
            return str(candidate)
    return str(record.id)


class RowBuilder:
    def __init__(self, redactor: Redactor, bronze_key: str, ingested_at: datetime) -> None:
        self._redactor = redactor
        self._meta = {"redaction_version": REDACTION_VERSION, "bronze_key": bronze_key, "ingested_at": ingested_at}
        self._builders: dict[type, Callable[[Any], dict[str, Any]]] = {
            AiTraceV1: self._trace,
            FeedbackV1: self._feedback,
            AiMessageLinkV1: self._link,
            ConsentV1: self._consent,
            DeletionV1: self._deletion,
            ConversationV1: self._conversation,
            MessageV1: self._message,
            AiActivityV1: self._activity,
        }

    def build(self, record: BronzeRecord) -> dict[str, Any]:
        row = self._builders[type(record)](record)
        return (
            {"id": str(record.id), "tenant_id": str(record.tenant_id), "created_at": record.created_at}
            | row
            | self._meta
        )

    def _redact(self, text: str | None, scope: str, names: tuple[str, ...] = ()) -> str | None:
        return self._redactor.redact(text, scope, names)

    def _trace(self, record: AiTraceV1) -> dict[str, Any]:
        scope = _scope(record, record.conversation_id, record.task_id, record.run_id)
        # Chat authors are people; their names are replaced wherever they appear in this trace.
        # So are names found in one message: "I'm Laura Bennett" also hides "Laura" in the reply.
        names = {m.name for m in record.messages if m.name and m.role in ("user", "assistant")}
        completion = record.completion.content if record.completion else None
        for text in (*(m.content for m in record.messages), completion):
            names |= self._redactor.names_in(text)
        names = tuple(sorted(names))

        messages = []
        for message in record.messages:
            item = message.model_dump(exclude_none=True)
            item["content"] = self._redact(message.content, scope, names)
            if message.name and message.role in ("user", "assistant"):
                item["name"] = self._redactor.placeholder("PERSON", message.name, scope)
            if message.tool_calls:
                item["tool_calls"] = [
                    call.model_dump(exclude_none=True) | {"arguments": self._redact(call.arguments, scope, names)}
                    for call in message.tool_calls
                ]
            messages.append({key: value for key, value in item.items() if value is not None})

        usage = record.usage
        return {
            "activity_id": _str(record.activity_id),
            "conversation_id": _str(record.conversation_id),
            "run_id": _str(record.run_id),
            "task_id": _str(record.task_id),
            "use_case_id": record.use_case_id,
            "source": record.source,
            "model": record.model,
            "response_model": record.response_model,
            "prompt_message_count": record.prompt_message_count,
            "messages_json": _json(messages),
            "tools_json": _json([tool.model_dump(exclude_none=True) for tool in record.tools])
            if record.tools
            else None,
            "settings_json": _json(record.settings.model_dump(exclude_none=True)) if record.settings else None,
            "completion": self._redact(completion, scope, names),
            "input_tokens": usage.input_tokens if usage else None,
            "output_tokens": usage.output_tokens if usage else None,
            "total_tokens": usage.total_tokens if usage else None,
            "latency_ms": record.latency_ms,
            "status": record.status,
            "error_type": record.error_type,
            "error": self._redact(record.error, scope),
        }

    def _feedback(self, record: FeedbackV1) -> dict[str, Any]:
        scope = _scope(record, record.conversation_id, record.run_id)
        return {
            "kind": record.kind,
            "value": self._redact(record.value, scope) if record.kind in _FREE_TEXT_VALUE else record.value,
            "reason": self._redact(record.reason, scope) if record.kind in _FREE_TEXT_REASON else record.reason,
            "conversation_id": _str(record.conversation_id),
            "message_id": record.message_id,
            "run_id": _str(record.run_id),
            "actor_type": record.actor_type,
            "actor_id": _str(record.actor_id),
        }

    def _link(self, record: AiMessageLinkV1) -> dict[str, Any]:
        return {
            "conversation_id": str(record.conversation_id),
            "message_id": record.message_id,
            "run_id": str(record.run_id),
        }

    def _consent(self, record: ConsentV1) -> dict[str, Any]:
        return {
            "ai_training_data_sharing": record.ai_training_data_sharing,
            "terms_version": record.terms_version,
            "changed_at": record.changed_at,
            "workspace_deleted_at": record.workspace_deleted_at,
            "current_terms_version": record.current_terms_version,
        }

    def _deletion(self, record: DeletionV1) -> dict[str, Any]:
        return {
            "scope": record.scope,
            "contact_id": _str(record.contact_id),
            "conversation_ids": _json([str(item) for item in record.conversation_ids]),
        }

    def _conversation(self, record: ConversationV1) -> dict[str, Any]:
        contacts = sorted({str(p.contact_id) for p in record.participants if p.contact_id})
        return {
            "row_id": record.row_id,
            "updated_at": record.updated_at,
            "conversation_id": str(record.conversation_id),
            "channel_account_id": _str(record.channel_account_id),
            "assigned_to_employee_id": _str(record.assigned_to_employee_id),
            "created": record.created,
            "last_activity_at": record.last_activity_at,
            "is_group": record.is_group,
            "ai_muted": record.ai_muted,
            "needs_human_since": record.needs_human_since,
            "handoff_reason": self._redact(record.handoff_reason, str(record.conversation_id)),
            "is_spam": record.is_spam,
            "is_deleted": record.is_deleted,
            "ai_history_start_at": record.ai_history_start_at,
            "contact_ids": _json(contacts),
        }

    def _message(self, record: MessageV1) -> dict[str, Any]:
        scope = _scope(record, record.conversation_id.lower() if record.conversation_id else None)
        return {
            "row_id": record.row_id,
            "updated_at": record.updated_at,
            "message_id": record.message_id,
            # Lower case like every other id, so deletions match it.
            "conversation_id": record.conversation_id.lower() if record.conversation_id else None,
            "parent_message_id": record.parent_message_id,
            "channel": record.channel,
            "provider": record.provider,
            "direction": record.direction,
            "message_type": record.message_type,
            "status": record.status,
            "sender_type": record.sender_type,
            "sender_id": record.sender_id,
            "subject": self._redact(record.subject, scope),
            "text": self._redact(record.text, scope),
            "is_deleted": record.is_deleted,
            "error_code": record.error_code,
            "created": record.created,
            "sent_at": record.sent_at,
            "received_at": record.received_at,
            "delivered_at": record.delivered_at,
        }

    def _activity(self, record: AiActivityV1) -> dict[str, Any]:
        scope = _scope(record, record.conversation_id, record.task_id, record.run_id)
        return {
            "row_id": record.row_id,
            "updated_at": record.updated_at,
            "activity_id": str(record.activity_id),
            "conversation_id": _str(record.conversation_id),
            "task_id": _str(record.task_id),
            "employee_id": _str(record.employee_id),
            "run_id": _str(record.run_id),
            "model": record.model,
            "plugin": record.plugin,
            "function": record.function,
            "access_mode": record.access_mode,
            "status": record.status,
            "triggered_by": record.triggered_by,
            "input_tokens": record.input_tokens,
            "output_tokens": record.output_tokens,
            "total_tokens": record.total_tokens,
            "error": self._redact(record.error, scope),
        }
