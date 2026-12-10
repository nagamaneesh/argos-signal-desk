"""Judge checks: guardrail, odds scrub and citation filter on all its text; blinded, shuffled prompt."""

from __future__ import annotations

import json
from typing import Any

import pytest

from argos.agents import judge as J
from argos.guardrails import REMOVED
from argos.models import Argument, Contribution, Fact

P = 0.53


class FakeLLM:
    """Online stand-in for LLM: returns a fixed reply, records prompts and fallback notes."""

    online = True

    def __init__(self, reply: Any) -> None:
        self.reply = reply
        self.prompts: list[str] = []
        self.fallbacks: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str, **_: Any) -> Any:
        self.prompts.append(user)
        return self.reply

    def note_fallback(self, agent: str, reason: str) -> None:
        self.fallbacks.append((agent, reason))


def _fact(i: str = "F1") -> Fact:
    return Fact(i, "d#p0", "d", "Net profit rose.", "earnings", 1, 0.8, 0.9)


def _args() -> list[Argument]:
    return [
        Argument("Bull", "outperform", [{"text": "Profit rose sharply.", "cites": ["F1"]}]),
        Argument("Bear", "underperform", [{"text": "Valuation is stretched.", "cites": ["M:vol_ann"]}]),
        Argument("Sceptic", "neutral", [{"text": "Signals conflict.", "cites": ["M:rel_60d"]}]),
        Argument("Bull (rebuttal)", "rebuttal", [{"text": "The worry is priced in.", "cites": ["F1"]}]),
    ]


def _run(reply: Any, metrics: dict[str, Any], args: list[Argument] | None = None) -> tuple[Any, FakeLLM]:
    llm = FakeLLM(reply)
    contribs = [Contribution("3-month momentum vs Nifty", 2.0, ["M:rel_60d"])]
    m = metrics["HDFCBANK.NS"]
    out = J.judge("HDFCBANK.NS", P, "outperform", "low", contribs, args or _args(), m, 0, llm, [_fact()])  # type: ignore[arg-type]
    return out, llm


def test_premortem_goes_through_guardrail_and_scrub(metrics):
    reply = {"thesis": "Fine [F1].", "premortem": ["This is guaranteed to fail, 60% odds.", "Rates rise."]}
    (_, pre, author), _ = _run(reply, metrics)
    assert author == "llm" and REMOVED in pre[0] and "60%" not in pre[0] and pre[1] == "Rates rise."


def test_fake_citations_removed_valid_kept(metrics):
    reply = {
        "thesis": "Profit rose [F1] and [F99]; momentum [M:rel_60d, M:foo] [M:foo].",
        "premortem": ["x [F99]"],
    }
    (thesis, pre, _), _ = _run(reply, metrics)
    assert "[F1]" in thesis and "[M:rel_60d]" in thesis
    assert "F99" not in thesis and "M:foo" not in thesis and "F99" not in pre[0]


@pytest.mark.parametrize(
    ("text", "gone"),
    [
        ("A 60 per cent chance.", "60"),
        ("A 60 percent chance.", "60"),
        ("A 60% chance.", "60"),
        ("A 0.60 probability.", "0.60"),
        ("The chance of 0.6 is high.", "0.6"),
    ],
)
def test_other_probabilities_removed(text, gone):
    assert gone not in J._scrub_percentages(text, P)


@pytest.mark.parametrize(
    "text",
    [
        "A 53 per cent chance.",
        "53%",
        "a 47 percent chance of lagging",
        "0.53 probability",
        "Price is 1,640.5 over 4 weeks.",
    ],
)
def test_engine_probability_and_plain_numbers_kept(text):
    assert J._scrub_percentages(text, P) == text


def test_prompt_is_blinded_shuffled_and_deterministic(metrics):
    (_, _, _), a = _run({"thesis": ""}, metrics)
    (_, _, _), b = _run({"thesis": ""}, metrics)
    prompt = a.prompts[0]
    assert prompt == b.prompts[0]
    assert "Bull" not in prompt and "Bear" not in prompt and "Sceptic" not in prompt
    labels = [line.split(":")[0] for line in prompt.splitlines() if line.startswith("Argument ")]
    assert labels == ["Argument A", "Argument B", "Argument C", "Argument D"]
    texts = [a.points[0]["text"] for a in _args()]
    order = [
        next(i for i, t in enumerate(texts) if t in line)
        for line in prompt.splitlines()
        if line.startswith("Argument ")
    ]
    assert sorted(order) == [0, 1, 2, 3]
    orders = {
        tuple(x.agent for _, x in J._blind(t, P, _args())) for t in ["A.NS", "B.NS", "C.NS", "D.NS", "E.NS"]
    }
    assert len(orders) > 1  # the order depends on the inputs, not on the debaters' fixed sequence


def test_probability_comes_after_the_arguments(metrics):
    (_, _, _), llm = _run({"thesis": ""}, metrics)
    prompt = llm.prompts[0]
    assert "53%" not in prompt.splitlines()[0]
    assert prompt.index("53%") > max(prompt.index(t["text"]) for a in _args() for t in a.points)


def test_labels_map_back_to_debaters(metrics):
    labels = {label: a.agent for label, a in J._blind("HDFCBANK.NS", P, _args())}
    (thesis, _, _), _ = _run({"thesis": "Argument A is stronger [F1]."}, metrics)
    assert thesis.startswith(labels["Argument A"])


@pytest.mark.parametrize("reply", [{"thesis": ""}, {"premortem": ["x"]}, ["not", "a", "dict"]])
def test_unusable_reply_traced_as_rules(reply, metrics):
    (thesis, pre, author), llm = _run(reply, metrics)
    assert author == "rules" and llm.fallbacks and llm.fallbacks[0][0] == "Judge"
    contribs = [Contribution("3-month momentum vs Nifty", 2.0, ["M:rel_60d"])]
    assert (thesis, pre) == J._rules(
        "HDFCBANK.NS", P, "outperform", "low", contribs, metrics["HDFCBANK.NS"], 0
    )


def test_failed_call_not_double_traced(metrics):
    (_, _, author), llm = _run(None, metrics)
    assert author == "rules" and not llm.fallbacks


def test_judge_reply_round_trips_through_json(metrics):
    reply = json.loads(
        json.dumps({"thesis": "Odds are 53% [F1].", "premortem": ["A 0.9 chance of a crash."]})
    )
    (thesis, pre, _), _ = _run(reply, metrics)
    assert "53%" in thesis and "0.9" not in pre[0]
