"""Builds a realistic lake for tests: workspaces, AI replies, labels, then ingest and gold builds."""

from datetime import timedelta

from lake.gold.build import build
from lake.silver.ingest import ingest
from tests import bronze_factory as bf
from tests.conftest import NOW

DAY = "2026-12-17"
AT = NOW - timedelta(days=1)
TERMS = "2026-12"


class Lake:
    """Writes realistic bronze for one or more workspaces, then ingests it."""

    def __init__(self, bronze, store, catalog, redactor):
        self.bronze, self.store, self.catalog, self.redactor = bronze, store, catalog, redactor
        self.snapshot_lines: list[dict] = []
        self.employee = bf.new_id()
        self._n = 0

    def workspace(self, *, sharing=True, terms=TERMS) -> str:
        tenant = bf.new_id()
        self.snapshot_lines.append(
            bf.consent(tenant, sharing=sharing, terms_version=terms, at=AT, snapshot=True, current_terms_version=TERMS)
        )
        return tenant

    def reply(self, tenant, *, conversation=None, user=None, answer=None, sent_by_ai=True, tools=False,
              at=None) -> dict:  # fmt: skip
        self._n += 1
        conversation = conversation or bf.new_id()
        run, message = bf.new_id(), bf.new_id()
        at = at or AT + timedelta(minutes=self._n)
        user = user or f"Sual nömrə {self._n}: sabah saat {self._n % 12 + 1}-də qəbul var? Kod {self._n * 7919}."
        answer = answer or f"Bəli, sabah saat {self._n % 12 + 1}-də yer var. Sifariş {self._n * 104729}."
        messages = [{"role": "system", "content": "You are the clinic assistant."}, {"role": "user", "content": user}]
        tool_defs = None
        if tools:
            messages += [
                {"role": "assistant", "tool_calls": [{"id": f"c{self._n}", "name": "booking-find_slots", "arguments": '{"day":"tomorrow"}'}]},
                {"role": "tool", "name": "booking-find_slots", "tool_call_id": f"c{self._n}", "content": '["10:00","11:00"]'},
            ]  # fmt: skip
            tool_defs = [{"name": "booking-find_slots", "description": "Free slots", "parameters": {"type": "object"}}]
        self.bronze.write("ai_traces", [bf.trace(tenant, conversation_id=conversation, run_id=run, at=at, messages=messages,
                                                 completion=answer, tools=tool_defs)], DAY, tenant)  # fmt: skip
        if sent_by_ai:
            self.bronze.write(
                "ai_message_links", [bf.message_link(tenant, conversation, message, run, at=at)], DAY, tenant
            )
        return {"tenant": tenant, "conversation": conversation, "run": run, "message": message, "at": at,
                "answer": answer, "user": user}  # fmt: skip

    def label(self, reply, kind, value, **kwargs):
        self._n += 1  # each label later than the one before
        record = bf.feedback(reply["tenant"], kind, value, at=reply["at"] + timedelta(seconds=self._n),
                             conversation_id=reply["conversation"], **kwargs)  # fmt: skip
        self.bronze.write("feedback", [record], DAY, reply["tenant"])

    def vote(self, reply, value, employee=None):
        # One employee per test unless named: a vote is replaced or cleared only by the same person.
        self.label(reply, "thumbs", value, message_id=reply["message"], actor_id=employee or self.employee)

    def ingest(self):
        if self.snapshot_lines:
            self.bronze.write("governance/consent_snapshots", self.snapshot_lines, DAY)
            self.snapshot_lines = []
        ingest(self.store, self.catalog, self.redactor)

    def build(self, dataset, config, dry_run=True, **kwargs):
        return build(dataset, self.catalog, self.store, "gold", config=config, dry_run=dry_run, now=NOW, **kwargs)
