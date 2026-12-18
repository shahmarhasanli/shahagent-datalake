"""Pydantic models for every bronze record schema (ShahAgent-BE docs/ai-data-lake.md §4).

Field names match the backend's JSON exactly. Extra fields are kept, so a field the backend adds
later doesn't break parsing; a breaking change gets a new schema version and a new model here.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError


def _as_utc(value: datetime) -> datetime:
    # The backend writes UTC; times read back from SQL Server come without an offset.
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


UtcDatetime = Annotated[datetime, AfterValidator(_as_utc)]


class BronzeRecord(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, populate_by_name=True)

    # "schema" would shadow a BaseModel attribute, hence the alias.
    schema_: str = Field(alias="schema")
    id: UUID
    tenant_id: UUID
    created_at: UtcDatetime


# --- ai_trace.v1 (§4.1) ---------------------------------------------------------------------------


class TraceToolCall(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    id: str | None = None
    name: str
    arguments: str | None = None


class TraceMessage(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    role: str
    content: str | None = None
    name: str | None = None
    tool_calls: list[TraceToolCall] | None = None
    tool_call_id: str | None = None
    attachments: list[str] | None = None


class TraceTool(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None


class TraceSettings(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    tool_choice: str | None = None
    response_format: str | None = None


class TraceCompletion(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    content: str | None = None


class TraceUsage(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class AiTraceV1(BronzeRecord):
    activity_id: UUID | None = None
    conversation_id: UUID | None = None
    run_id: UUID | None = None
    task_id: UUID | None = None
    use_case_id: str | None = None
    source: str | None = None
    model: str | None = None
    response_model: str | None = None
    prompt_message_count: int = 0
    messages: list[TraceMessage] = []
    tools: list[TraceTool] | None = None
    settings: TraceSettings | None = None
    completion: TraceCompletion | None = None
    usage: TraceUsage | None = None
    latency_ms: int | None = None
    status: Literal["Succeeded", "Failed"]
    error_type: str | None = None
    error: str | None = None


# --- feedback.v1 and ai_message_link.v1 (§4.2) ------------------------------------------------------

FeedbackKind = Literal["thumbs", "draft_sent", "handoff", "tool_action_approved", "tool_action_rejected"]


class FeedbackV1(BronzeRecord):
    kind: str  # FeedbackKind; unknown kinds are kept and ignored downstream
    value: str | None = None
    reason: str | None = None
    conversation_id: UUID | None = None
    message_id: str | None = None
    run_id: UUID | None = None
    actor_type: str = "system"
    actor_id: UUID | None = None


class AiMessageLinkV1(BronzeRecord):
    conversation_id: UUID
    message_id: str
    run_id: UUID


# --- consent.v1 and deletion.v1 (§4.3) --------------------------------------------------------------


class ConsentV1(BronzeRecord):
    ai_training_data_sharing: bool
    terms_version: str | None = None
    changed_at: UtcDatetime | None = None
    # Only in snapshot lines.
    workspace_deleted_at: UtcDatetime | None = None
    current_terms_version: str | None = None


class DeletionV1(BronzeRecord):
    scope: str
    contact_id: UUID | None = None
    conversation_ids: list[UUID] = []


# --- entity exports (§4.4) ----------------------------------------------------------------------------


class EntityRecord(BronzeRecord):
    row_id: str
    updated_at: UtcDatetime


class ConversationParticipant(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    type: str
    id: UUID
    contact_id: UUID | None = None
    employee_id: UUID | None = None


class ConversationV1(EntityRecord):
    conversation_id: UUID
    channel_account_id: UUID | None = None
    assigned_to_employee_id: UUID | None = None
    created: UtcDatetime | None = None
    last_activity_at: UtcDatetime | None = None
    is_group: bool = False
    ai_muted: bool = False
    needs_human_since: UtcDatetime | None = None
    handoff_reason: str | None = None
    is_spam: bool = False
    is_deleted: bool = False
    ai_history_start_at: UtcDatetime | None = None
    participants: list[ConversationParticipant] = []


class MessageV1(EntityRecord):
    message_id: str
    conversation_id: str | None = None
    parent_message_id: str | None = None
    channel: str | None = None
    provider: str | None = None
    direction: str | None = None
    message_type: str | None = None
    status: str | None = None
    sender_type: str | None = None
    sender_id: str | None = None
    subject: str | None = None
    text: str | None = None
    is_deleted: bool = False
    error_code: str | None = None
    created: UtcDatetime | None = None
    sent_at: UtcDatetime | None = None
    received_at: UtcDatetime | None = None
    delivered_at: UtcDatetime | None = None


class AiActivityV1(EntityRecord):
    activity_id: UUID
    conversation_id: UUID | None = None
    task_id: UUID | None = None
    employee_id: UUID | None = None
    run_id: UUID | None = None
    model: str | None = None
    plugin: str | None = None
    function: str | None = None
    access_mode: str | None = None
    status: str | None = None
    triggered_by: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    error: str | None = None


SCHEMAS: dict[str, type[BronzeRecord]] = {
    "ai_trace.v1": AiTraceV1,
    "feedback.v1": FeedbackV1,
    "ai_message_link.v1": AiMessageLinkV1,
    "consent.v1": ConsentV1,
    "deletion.v1": DeletionV1,
    "conversation.v1": ConversationV1,
    "message.v1": MessageV1,
    "ai_activity.v1": AiActivityV1,
}

# Which schemas each bronze dataset may hold.
DATASET_SCHEMAS: dict[str, frozenset[str]] = {
    "ai_traces": frozenset({"ai_trace.v1"}),
    "feedback": frozenset({"feedback.v1"}),
    "ai_message_links": frozenset({"ai_message_link.v1"}),
    "governance/consent_snapshots": frozenset({"consent.v1"}),
    "governance/consent_changes": frozenset({"consent.v1"}),
    "governance/deletions": frozenset({"deletion.v1"}),
    "entities/conversations": frozenset({"conversation.v1"}),
    "entities/messages": frozenset({"message.v1"}),
    "entities/ai_activities": frozenset({"ai_activity.v1"}),
}


class ParseFailure(Exception):
    """A line that can't be used. ``reason`` is a short code, never the line's content."""

    def __init__(self, reason: str, schema: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.schema = schema


def parse_line(line: bytes | str, dataset: str | None = None) -> BronzeRecord:
    """Parses one bronze JSON line into its schema's model, or raises ParseFailure."""
    try:
        data = json.loads(line)
    except json.JSONDecodeError as error:
        raise ParseFailure("invalid_json") from error
    if not isinstance(data, dict):
        raise ParseFailure("not_an_object")

    schema = data.get("schema")
    model = SCHEMAS.get(schema) if isinstance(schema, str) else None
    if model is None:
        raise ParseFailure("unknown_schema", schema if isinstance(schema, str) else None)
    if dataset is not None and schema not in DATASET_SCHEMAS.get(dataset, frozenset()):
        raise ParseFailure("wrong_dataset", schema)
    try:
        return model.model_validate(data)
    except ValidationError as error:
        raise ParseFailure("invalid_fields", schema) from error
