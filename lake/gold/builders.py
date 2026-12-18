"""The gold datasets, built from labelled runs (``runs.py``).

- ``sft_chat``: good replies. Kept when the reply got thumbs up, staff sent its draft unedited, or (with
  ``include_unlabelled``) the AI sent it and nobody marked it. Never kept with a negative label: a net
  thumbs down, a hand-off right after it, or a rejected tool call. An edited draft goes to ``dpo_pairs``.
- ``tool_calls``: the ``sft_chat`` replies that called tools, where no AI activity of the run failed.
- ``dpo_pairs``: chosen vs rejected answers to one prompt. (1) Staff edited the AI's draft before sending:
  chosen = what staff sent, rejected = the draft. (2) Thumbs up and thumbs down on replies to the same
  prompt in one workspace.
- ``eval_holdout``: the ``sft_chat`` and ``tool_calls`` examples from holdout conversations.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Any

from lake.gold.runs import Run
from lake.gold.select import Example, last_user_text, openai_messages, openai_tools, renumber_placeholders
from lake.governance import tenant_hash

DATASETS = ("sft_chat", "tool_calls", "dpo_pairs", "eval_holdout")


def _loose(text: str) -> str:
    """Text without case, spacing or punctuation: edits that change only these don't count."""
    return " ".join(re.sub(r"[^\w<>]+", " ", text.casefold()).split())


def is_real_edit(sent: str, draft: str) -> bool:
    return _loose(sent) != _loose(draft)


def _meta(run: Run, label_source: str) -> dict[str, Any]:
    return {
        "tenant": tenant_hash(run.tenant_id),
        "use_case_id": run.use_case_id,
        "model": run.model,
        "label_source": label_source,
        "day": run.created_at.date().isoformat(),
    }


def _group(run: Run) -> str:
    return run.conversation_id or run.key


def sft_label(run: Run, include_unlabelled: bool) -> str | None:
    """Why the run is a good example, or None when it must stay out of SFT."""
    if run.votes_down and run.votes_down >= run.votes_up:
        return None
    if run.handoff_after or run.tool_rejected:
        return None
    if run.draft_sent_text is not None:
        return None if is_real_edit(run.draft_sent_text, run.completion) else "draft_unedited"
    if run.votes_up > run.votes_down:
        return "thumbs_up"
    return "sent" if include_unlabelled and run.sent_by_ai else None


def _chat_example(run: Run, label_source: str) -> Example:
    record: dict[str, Any] = {
        "messages": openai_messages(run.messages) + [{"role": "assistant", "content": run.completion}],
    }
    tools = openai_tools(run.tools)
    if tools:
        record["tools"] = tools
    record = renumber_placeholders(record)
    record["meta"] = _meta(run, label_source)
    answer = record["messages"][-1]["content"]
    return Example(
        tenant_id=run.tenant_id,
        group=_group(run),
        created_at=run.created_at,
        record=record,
        dedupe_text=f"{last_user_text(record['messages'])}\n{answer}",
        label_source=label_source,
        use_case_id=run.use_case_id,
    )


def sft_chat(runs: list[Run], include_unlabelled: bool = True) -> list[Example]:
    examples = []
    for run in runs:
        label = sft_label(run, include_unlabelled)
        if label:
            examples.append(_chat_example(run, label))
    return examples


def tool_calls(runs: list[Run], include_unlabelled: bool = True) -> list[Example]:
    examples = []
    for run in runs:
        label = sft_label(run, include_unlabelled)
        if label and run.used_tools and not run.activity_failed:
            examples.append(_chat_example(run, label))
    return examples


def _pair(run: Run, prompt_run: Run, chosen: str, rejected: str, label_source: str) -> Example:
    record = renumber_placeholders(
        {
            "prompt": openai_messages(prompt_run.messages),
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        }
    )
    record["meta"] = _meta(run, label_source)
    return Example(
        tenant_id=run.tenant_id,
        group=_group(prompt_run),
        created_at=run.created_at,
        record=record,
        dedupe_text=f"{last_user_text(record['prompt'])}\n{record['chosen'][0]['content']}",
        label_source=label_source,
        use_case_id=run.use_case_id,
    )


def dpo_pairs(runs: list[Run]) -> list[Example]:
    examples = []
    for run in runs:
        sent = run.draft_sent_text
        if sent and sent.strip() and is_real_edit(sent, run.completion):
            examples.append(_pair(run, run, chosen=sent, rejected=run.completion, label_source="draft_edit"))

    # Thumbs up and down on replies to the same prompt, within one workspace.
    by_prompt: dict[tuple[str, str], dict[str, list[Run]]] = defaultdict(lambda: {"up": [], "down": []})
    for run in runs:
        if run.votes_up == run.votes_down:
            continue
        prompt = json.dumps(renumber_placeholders({"p": openai_messages(run.messages)}), ensure_ascii=False)
        side = "up" if run.votes_up > run.votes_down else "down"
        by_prompt[(run.tenant_id, hashlib.sha256(prompt.encode()).hexdigest())][side].append(run)
    for sides in by_prompt.values():
        for good, bad in zip(sides["up"], sides["down"], strict=False):
            examples.append(
                _pair(good, good, chosen=good.completion, rejected=bad.completion, label_source="thumbs_pair")
            )
    return examples
