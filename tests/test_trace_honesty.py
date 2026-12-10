"""The per-agent trace must not say "ok" when an agent got a parsed reply but fell back to its rules.

A scripted LLM (no network) stands in for the model: it records an "llm"/"ok" row like a real successful
call and returns a fixed payload, so the real `LLM.note_fallback` decides what the row finally says.
"""

from typing import Any

from argos import ask as A
from argos import reader as R
from argos.agents import debate as D
from argos.evidence import EvidenceStore
from argos.llm import LLM
from argos.models import Document, GateVerdict

FOCUS = "HDFCBANK.NS"
VALID_POINTS = {"points": [{"text": "Momentum is positive.", "cites": ["M:rel_60d"]}]}
WRONG_SHAPE = {"points": "not a list"}
KEPT_TEXT = "HDFC Bank net profit rose 18% in the quarter."
SKIPPED_TEXT = "HDFC Bank shares fell after a brokerage downgrade."


class ScriptedLLM(LLM):
    """An online LLM whose every JSON call succeeds (traced "ok") and returns `payload`."""

    def __init__(self, payload: Any) -> None:
        self._live = False  # offline while the base class sets itself up
        super().__init__("offline")
        self.payload, self._live = payload, True

    @property
    def online(self) -> bool:
        """Online once built, so agents take their model path."""
        return self._live

    def complete_json(
        self, system: str, user: str, role: str = "reader", max_tokens: int = 1200, agent: str = ""
    ) -> Any:
        """Trace a successful call and hand back the scripted payload."""
        self.usage.trace.append({"agent": agent or role, "engine": "llm", "model": "fake", "reason": "ok"})
        return self.payload


def rows_for(llm: LLM, agent: str) -> list[dict[str, Any]]:
    """Trace rows of one agent."""
    return [r for r in llm.usage.trace if r["agent"] == agent]


def test_debate_unusable_reply_is_traced_as_rules(metrics):
    llm = ScriptedLLM(WRONG_SHAPE)
    args = D.debate(FOCUS, [], [], metrics[FOCUS], llm)
    assert all(a.points for a in args)  # the rules still argued
    for role, _ in D.STANCES:
        (row,) = rows_for(llm, role)
        assert row["engine"] == "rules" and D.NO_VALID_POINTS in row["reason"]


def test_rebuttal_unusable_reply_is_traced_as_rules(metrics):
    args = D.debate(FOCUS, [], [], metrics[FOCUS], ScriptedLLM(VALID_POINTS))
    llm = ScriptedLLM({"points": []})
    D.rebuttals(args, [], metrics[FOCUS], llm)
    for me in ("Bull", "Bear"):
        (row,) = rows_for(llm, f"{me} rebuttal")
        assert row["engine"] == "rules" and D.NO_VALID_POINTS in row["reason"]


def test_fully_valid_debate_reply_still_traces_ok(metrics):
    llm = ScriptedLLM(VALID_POINTS)
    args = D.debate(FOCUS, [], [], metrics[FOCUS], llm)
    assert all(a.points == VALID_POINTS["points"] for a in args)
    assert all(r["engine"] == "llm" and r["reason"] == "ok" for r in llm.usage.trace)


def _store() -> tuple[EvidenceStore, dict[str, GateVerdict]]:
    """Two single-sentence documents about the focused stock, both accepted by the gate."""
    docs = [
        Document(id=f"d{i}", title=f"t{i}", text=text, source="Test", source_type="major_media", ticker=FOCUS)
        for i, text in enumerate((KEPT_TEXT, SKIPPED_TEXT))
    ]
    store = EvidenceStore(docs)
    return store, {d.id: GateVerdict(d.id, "accepted", 0.9) for d in docs}


def _passage_of(store: EvidenceStore, doc_id: str) -> str:
    """The id of the (only) passage of a document."""
    return next(p.id for p in store.passages.values() if p.doc_id == doc_id)


def test_reader_passage_the_model_skipped_gets_rule_facts():
    store, verdicts = _store()
    kept = _passage_of(store, "d0")
    reply = [{"passage_id": kept, "quote": KEPT_TEXT, "topic": "earnings", "polarity": 1, "strength": 0.8}]
    llm = ScriptedLLM(reply)
    facts = R.read(store, verdicts, llm, FOCUS)
    by_passage = {f.passage_id: f for f in facts}
    assert by_passage[kept].strength == 0.8  # the model's fact was used
    assert _passage_of(store, "d1") in by_passage  # the skipped passage fell through to the rules
    (row,) = rows_for(llm, R.READER_AGENT)
    assert row["engine"] == "llm" and row["reason"] == "ok"  # a partial reply is still the model's work


def test_reader_reply_with_no_valid_fact_is_traced_as_rules():
    store, verdicts = _store()
    llm = ScriptedLLM([{"passage_id": _passage_of(store, "d0"), "quote": "not in the passage"}])
    facts = R.read(store, verdicts, llm, FOCUS)
    assert {f.passage_id for f in facts} == set(store.passages)  # rules read every passage
    (row,) = rows_for(llm, R.READER_AGENT)
    assert row["engine"] == "rules" and R.NO_VALID_FACTS in row["reason"]


def test_ask_unusable_reply_is_traced_as_rules(desk_run):
    llm = ScriptedLLM({"sentences": []})
    ans = A.answer("What is the biggest risk?", desk_run.reports[FOCUS], desk_run, llm)
    assert ans.source == A.SOURCE_RULES and ans.sentences
    (row,) = rows_for(llm, A.ASK_AGENT)
    assert row["engine"] == "rules" and A.NO_VALID_SENTENCES in row["reason"]
