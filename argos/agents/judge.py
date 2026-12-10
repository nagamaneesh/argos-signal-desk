"""The Judge: writes the thesis, the pre-mortem and invalidation triggers.

The Judge explains the probability; it does not choose it (see scoring.py).

Every line it writes is checked the same way (thesis and pre-mortem alike):
- the output guardrail (`guardrails.enforce`) neutralises advice and certainty language;
- any stated probability other than the engine's p (or 1 - p) is removed, whether written as "60%",
  "60 per cent", "60 percent" or "0.60 chance"; ordinary numbers (prices, "4 weeks") are left alone;
- citation tags such as [F99] or [M:foo] that point at no fact or metric of this run are removed.

Bias controls. LLM judges favour whichever answer they see first and anchor on numbers given up front
(MT-Bench position-bias finding: Zheng et al. 2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot
Arena", arXiv 2306.05685). So the Judge's prompt:
- shows the debate arguments under neutral labels ("Argument A", "B", ...), not "Bull"/"Bear";
- shuffles their order with an RNG seeded from the ticker and the run's inputs, so the order carries no
  stance signal yet the same inputs always give the same prompt (runs stay reproducible);
- states the engine's probability and direction only AFTER the arguments, not on the first line.
If the reply mentions a label, it is mapped back to the debater's name. The rules fallback is unchanged.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import string
from typing import Any

from ..data.market import Metrics, fmt_metric
from ..data.universe import name_of
from ..guardrails import enforce
from ..llm import LLM
from ..models import Argument, Contribution, Fact

NUMBER_REMOVED = "[number removed]"
# A percentage in any spelling: "53%", "53 %", "53 per cent", "53percent", "53 pct".
PCT = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*(?:%|per\s?cent\b|percent\b|pct\b)", re.IGNORECASE)
PROB_WORDS = r"(?:probability|chance|likelihood|odds)"
# A probability written as a fraction: "0.53 probability", ".6 chance", "probability of 0.53".
DEC_PROB = re.compile(
    rf"(?<![\d.])(0?\.\d+)\s+{PROB_WORDS}\b|\b{PROB_WORDS}\s+(?:of\s+|is\s+|at\s+|=\s*)?(0?\.\d+)(?![\d.])",
    re.IGNORECASE,
)
PCT_TOLERANCE = 0.5  # percentage points: "53%" and "0.534 chance" both match p = 0.534
CITE_TAG = re.compile(r"\s?\[([^\[\]]+)\]")
CITE_ID = re.compile(r"^(?:[A-Z]{1,2}\d+|M:[\w.]+)$")  # fact ids like F3, metric ids like M:rel_60d
ARG_LABEL = re.compile(r"\bArgument ([A-Z])\b")
SEED_HASH_CHARS = 16

TRADING_DAYS_PER_YEAR = 252
HORIZON_DAYS = 20  # 4 trading weeks
INVALIDATION_SIGMAS = 1.5  # price move that would contradict the call
MAX_CITES_SHOWN = 3
MAX_PREMORTEM = 3
MAX_RISK_DRIVERS = 2  # opposing contributions turned into pre-mortem items
JUDGE_MAX_TOKENS = 700
THESIS_MAX_CHARS = 900
PREMORTEM_MAX_CHARS = 200

GENERIC_PREMORTEM = (
    "A market-wide sell-off or rally swamps company-specific news (4 weeks is short).",
    "A material event happens that is not yet in our feed (results, a filing, a regulatory order).",
)
JUDGE_SYSTEM = (
    "You are the Judge of an equity research desk. You receive a probability computed by a "
    "transparent scoring engine, its contributions, and debate arguments under neutral labels in "
    "random order; weigh each on its evidence, not its position. Write a "
    "thesis of at most 90 words explaining the call, citing ids in square brackets like [F2] or "
    "[M:rel_60d]. Use the given probability exactly; never state any other probability. Then a "
    "pre-mortem: 3 short ways this call could be wrong. No advice, no promises, no buy/sell orders. "
    'Return {"thesis": "...", "premortem": ["...", "...", "..."]}.'
)


def _headline(name: str, p: float, direction: str, conf: str) -> str:
    """One-sentence statement of the call, always quoting the engine's probability."""
    if direction == "no edge":
        return f"Argos sees no meaningful edge on {name}: a {p:.0%} chance of beating the Nifty 50 over the next 4 weeks."
    verb = "beat" if direction == "outperform" else "lag"
    chance = p if direction == "outperform" else 1 - p
    return (
        f"Argos has a {conf} that {name} will {verb} the Nifty 50 over the next 4 weeks "
        f"({chance:.0%} chance; {p:.0%} chance of beating it)."
    )


def _cited(c: Contribution) -> str:
    """Contribution label with its first few citations, e.g. 'momentum [M:rel_60d]'."""
    return f"{c.label.lower()} [{', '.join(c.cites[:MAX_CITES_SHOWN])}]"


def _rules(
    ticker: str,
    p: float,
    direction: str,
    conf: str,
    contribs: list[Contribution],
    m: Metrics,
    n_kept_out: int,
) -> tuple[str, list[str]]:
    """Deterministic thesis and pre-mortem built from the scoring waterfall."""
    ups = sorted([c for c in contribs if c.delta > 0], key=lambda c: -c.delta)
    downs = sorted([c for c in contribs if c.delta < 0], key=lambda c: c.delta)
    body = [_headline(name_of(ticker), p, direction, conf)]
    if ups:
        body.append(f"Main support: {_cited(ups[0])}.")
    if downs:
        body.append(f"Main counterweight: {_cited(downs[0])}.")
    body.append(
        f"It started from a historical base rate of {fmt_metric('base_rate', m.values['base_rate'])} [M:base_rate]."
    )
    if n_kept_out:
        body.append(
            f"{n_kept_out} feed item(s) were kept out by the security gate and had no effect on this number."
        )
    risks = downs if direction == "outperform" else ups
    premortem = [
        f"The {c.label.lower()} turns out to matter more than we weighted it."
        for c in risks[:MAX_RISK_DRIVERS]
    ]
    premortem += GENERIC_PREMORTEM
    return " ".join(body), premortem[:MAX_PREMORTEM]


def invalidation(direction: str, m: Metrics, horizon: int = HORIZON_DAYS) -> list[str]:
    """Price levels that would prove the call wrong: a 1.5-sigma move over the horizon."""
    sigma = m.values["vol_ann"] * math.sqrt(horizon / TRADING_DAYS_PER_YEAR)
    px = m.last_price
    down, up = px * (1 - INVALIDATION_SIGMAS * sigma), px * (1 + INVALIDATION_SIGMAS * sigma)
    if direction == "outperform":
        lvl = f"Thesis is wrong if the price closes below ₹{down:,.0f} (a 1.5-sigma 4-week fall from ₹{px:,.0f})."
    elif direction == "underperform":
        lvl = (
            f"Thesis is wrong if the price closes above ₹{up:,.0f} (a 1.5-sigma 4-week rise from ₹{px:,.0f})."
        )
    else:
        lvl = f"A move outside ₹{down:,.0f}-₹{up:,.0f} would show the market found an edge we missed."
    return [lvl, "Re-run immediately if an exchange filing, RBI decision or results announcement arrives."]


def _seed(ticker: str, p: float, args: list[Argument]) -> int:
    """Deterministic RNG seed from the ticker and the run's inputs (never Python's salted hash())."""
    parts = [ticker, f"{p:.6f}"] + [f"{a.agent}|{pt.get('text')}" for a in args for pt in a.points]
    return int(hashlib.sha256("\n".join(parts).encode()).hexdigest()[:SEED_HASH_CHARS], 16)


def _blind(ticker: str, p: float, args: list[Argument]) -> list[tuple[str, Argument]]:
    """Arguments in a seeded shuffled order under neutral labels ("Argument A", ...)."""
    order = list(args)
    random.Random(_seed(ticker, p, args)).shuffle(order)  # noqa: S311 - reproducible order, not security
    return [
        (f"Argument {string.ascii_uppercase[i % len(string.ascii_uppercase)]}", a)
        for i, a in enumerate(order)
    ]


def _arg_line(label: str, a: Argument) -> str:
    """One argument's cited points under its neutral label; the debater's name and stance are left out."""
    return f"{label}: " + " | ".join(f"{pt['text']} {pt.get('cites')}" for pt in a.points)


def _judge_prompt(
    ticker: str, p: float, direction: str, conf: str, contribs: list[Contribution], args: list[Argument]
) -> str:
    """User message for the LLM Judge: blinded, shuffled arguments first; the engine's number after them."""
    blinded = _blind(ticker, p, args)
    return (
        f"Stock {name_of(ticker)}.\nArguments (neutral labels, random order):\n"
        + "\n".join(_arg_line(label, a) for label, a in blinded)
        + "\nScoring engine contributions (pp): "
        + "; ".join(f"{c.label}: {c.delta:+.1f} {c.cites}" for c in contribs)
        + f"\nEngine result: P(beat Nifty 50 in 4 weeks) = {p:.0%} ({direction}, {conf})."
    )


def _unlabel(text: str, labels: dict[str, str]) -> str:
    """Map any "Argument X" the Judge wrote back to the debater it stands for."""
    return ARG_LABEL.sub(lambda mm: labels.get(mm.group(0), mm.group(0)), text)


def _is_p(value_pct: float, p: float) -> bool:
    """Whether a stated percentage is the engine's p or 1 - p (to the nearest whole point)."""
    return any(abs(value_pct - 100 * q) <= PCT_TOLERANCE + 1e-9 for q in (p, 1 - p))


def _keep_or_remove(mm: re.Match[str], p: float) -> str:
    """The match unchanged if its number is p or 1 - p; else the match with the number removed."""
    num = next(g for g in mm.groups() if g is not None)
    value = float(num) * (1 if mm.re is PCT else 100)
    if _is_p(value, p):
        return mm.group(0)
    return NUMBER_REMOVED if mm.re is PCT else mm.group(0).replace(num, NUMBER_REMOVED, 1)


def _scrub_percentages(text: str, p: float) -> str:
    """Remove any probability other than the engine's p or 1-p, in any spelling: the Judge may not invent odds."""
    text = PCT.sub(lambda mm: _keep_or_remove(mm, p), text)
    return DEC_PROB.sub(lambda mm: _keep_or_remove(mm, p), text)


def _filter_tag(mm: re.Match[str], valid: set[str]) -> str:
    """A [..] citation tag with unknown ids dropped; tags that are not citations are left alone."""
    ids = [t.strip() for t in mm.group(1).split(",")]
    if not all(CITE_ID.match(t) for t in ids):
        return mm.group(0)
    kept = [t for t in ids if t in valid]
    return mm.group(0).replace(mm.group(1), ", ".join(kept)) if kept else ""


def _strip_bad_cites(text: str, valid: set[str]) -> str:
    """Remove citation ids that point at no fact or metric of this run; keep the valid ones."""
    return CITE_TAG.sub(lambda mm: _filter_tag(mm, valid), text)


def _valid_ids(m: Metrics, contribs: list[Contribution], facts: list[Fact] | None) -> set[str]:
    """Every id the Judge may cite: the run's facts, its metrics and the engine's own citations."""
    ids = {m.cite(k) for k in m.values} | {c for k in contribs for c in k.cites}
    return ids | {f.id for f in facts or []}


def _check(text: str, p: float, valid: set[str], labels: dict[str, str]) -> str:
    """The same checks on every line the Judge writes: labels, odds, citations, then the guardrail."""
    text = _strip_bad_cites(_scrub_percentages(_unlabel(text, labels), p), valid)
    return enforce(text, disclaimer=False)[0]


def _llm_premortem(data: dict[str, Any]) -> list[str] | None:
    """The LLM's pre-mortem items, trimmed; None if it gave none."""
    items = data.get("premortem")
    if isinstance(items, list) and items:
        return [str(x)[:PREMORTEM_MAX_CHARS] for x in items[:MAX_PREMORTEM]]
    return None


def judge(
    ticker: str,
    p: float,
    direction: str,
    conf: str,
    contribs: list[Contribution],
    args: list[Argument],
    m: Metrics,
    n_kept_out: int,
    llm: LLM,
    facts: list[Fact] | None = None,
) -> tuple[str, list[str], str]:
    """Return (thesis, pre-mortem, author); the LLM writes prose when online, rules otherwise.

    `facts` are the run's facts the Judge may cite; any other [F..] tag in its text is removed.
    """
    thesis, pre = _rules(ticker, p, direction, conf, contribs, m, n_kept_out)
    if not llm.online:
        return thesis, pre, "rules"
    user = _judge_prompt(ticker, p, direction, conf, contribs, args)
    data = llm.complete_json(JUDGE_SYSTEM, user, role="judge", max_tokens=JUDGE_MAX_TOKENS, agent="Judge")
    if not (isinstance(data, dict) and data.get("thesis")):
        if data is not None:  # a reply arrived but is unusable; None was already traced by the LLM client
            llm.note_fallback("Judge", "no thesis in the reply")
        return thesis, pre, "rules"
    labels = {label: a.agent for label, a in _blind(ticker, p, args)}
    valid = _valid_ids(m, contribs, facts)
    thesis = _check(str(data["thesis"])[:THESIS_MAX_CHARS], p, valid, labels)
    llm_pre = _llm_premortem(data)
    return thesis, [_check(x, p, valid, labels) for x in llm_pre] if llm_pre else pre, "llm"
