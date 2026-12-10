"""Decides when to run the desk: on first load, on a stock change, or on a rate-limited manual re-run."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from functools import partial

import streamlit as st

from argos.llm import OFFLINE
from argos.models import Document
from argos.pipeline import DeskRun, run_desk
from argos.ui import state
from argos.ui.data import CACHE_TTL_SECONDS, DeskData, data_mode, shared_runs, to_document
from argos.ui.run_cache import Lookup, RunKey
from argos.ui.sidebar import SidebarChoice

RUN_HELP = "Runs the full desk again with the current feed. Limited to once every few seconds."
RUN_STATUS = "Running the desk…"
STEPS = ("Reading sources", "Security gate", "Debate", "Fact-check", "Judge", "Portfolio")
KEPT_OUT = {"blocked", "unverified", "contradicted"}  # gate statuses that keep a document out of the analysis
LIVE_MARKER = "live"  # appears in the news source line only when live feeds were reached
IST = timezone(timedelta(hours=5, minutes=30), "IST")  # NSE's time zone; Cloud Run's clock is UTC
SECONDS_PER_MINUTE = 60
RULES_ENGINE = "rules"  # trace engine recorded when an agent fell back from the LLM to rules
STALE_LABEL = "The live AI is busy, so this is the last full AI analysis, from {time} IST"
SHARED_LABEL = "Loaded the shared analysis from {time} IST (refreshes every {minutes} min)"


def _step_details(run: DeskRun) -> list[str]:
    """One short, factual line per pipeline step, read from the finished run."""
    kept_out = sum(v.status in KEPT_OUT for v in run.verdicts.values())
    reports = run.reports.values()
    checked = sum(r.citations.checked for r in reports)
    dropped = sum(len(r.citations.dropped) for r in reports)
    holdings = sum(w > 0 for w in run.portfolio.weights.values())
    return [
        f"{len(run.verdicts)} documents read",
        f"{kept_out} kept out",
        f"{sum(len(r.arguments) for r in reports)} arguments across {len(run.reports)} stocks",
        f"{checked} citations checked, {dropped} dropped",
        f"{len(run.reports)} forecasts written",
        f"{holdings} paper holdings proposed",
    ]


def _show_steps(run: DeskRun) -> None:
    """Tick off every step once the run has finished (the pipeline reports no per-stage progress)."""
    for step, detail in zip(STEPS, _step_details(run), strict=True):
        st.write(f"✅ {step}: {detail}")


def _done_label(run: DeskRun) -> str:
    """Final status line: wall time and how many model calls the run spent."""
    return f"Done in {run.seconds:.1f} s · {run.usage.get('llm_calls', 0)} AI calls"


def _shared_label(made_at: datetime) -> str:
    """Status line for a run served from the shared cache, with the time it was made in IST."""
    minutes = CACHE_TTL_SECONDS // SECONDS_PER_MINUTE
    return SHARED_LABEL.format(time=made_at.astimezone(IST).strftime("%H:%M"), minutes=minutes)


def _stale_label(made_at: datetime) -> str:
    """Status line when the live run degraded and the last good AI analysis is shown instead."""
    return STALE_LABEL.format(time=made_at.astimezone(IST).strftime("%H:%M"))


def run_key(choice: SidebarChoice, data: DeskData) -> RunKey:
    """Everything that decides a default run's result: stock, data snapshot and reasoning engine."""
    index = data.close.index
    return RunKey(
        focus=choice.focus,
        data_mode=data_mode(),
        last_price_date=str(index[-1].date()) if len(index) else "",
        n_documents=len(data.news_docs),
        news_source=data.news_src,
        provider=choice.llm.provider,
        models=tuple(sorted(choice.llm.models.items())),
    )


def _run_desk(choice: SidebarChoice, data: DeskData, extra: list[Document]) -> DeskRun:
    """One real desk run (the slow part: up to 7 LLM calls online)."""
    return run_desk(
        data.close,
        data.volume,
        data.news_docs,
        choice.focus,
        extra=extra,
        llm=choice.llm,
        sources=[data.price_src, data.news_src],
        live_checks=LIVE_MARKER in data.news_src,
    )


def is_shareable(run: DeskRun) -> bool:
    """False for a degraded online run: some agent ended up on rules (call failed, refused, or reply unusable).

    Only each agent's final trace row counts: a call that failed on one model and then succeeded on the
    other (failover) is a full AI run. Offline runs are rules by design and are always shareable.
    """
    if run.provider == OFFLINE:
        return True
    final: dict[str, str] = {}
    for row in run.usage.get("trace", []):
        final[str(row.get("agent"))] = str(row.get("engine"))
    return RULES_ENGINE not in final.values()


def desk_run(choice: SidebarChoice, data: DeskData, extra: list[Document]) -> Lookup[DeskRun]:
    """A run for this session: shared across sessions when the feed is empty, private when it is not.

    A run that includes the user's own Market Shock items is never stored or shared (privacy and correctness),
    and neither is a degraded online run (see ``is_shareable``).
    A shared run is the same object for every session; nothing downstream mutates a DeskRun (state keeps a
    reference, the tabs only read it, Ask/Forward/Ledger keep their own results in session state), so no copy
    is needed.
    """
    if extra:
        return Lookup(_run_desk(choice, data, extra), datetime.now(UTC), from_cache=False)
    compute = partial(_run_desk, choice, data, [])
    return shared_runs().get_or_compute(run_key(choice, data), compute, keep=is_shareable)


def _manual_rerun_allowed(clicked: bool) -> bool:
    """Honour the Run button unless the cooldown is active (the first run is never blocked)."""
    wait = state.cooldown_wait()
    if clicked and state.current_run() is not None and wait > 0:
        st.info(
            f"⏳ Please wait {wait:.0f} more second(s) before re-running: this protects the shared AI quota."
        )
        return False
    return clicked


def _execute(choice: SidebarChoice, data: DeskData) -> DeskRun:
    """Run (or load the shared copy of) the pipeline with the user's feed items appended to the news."""
    previous = state.current_run()
    if previous is not None:
        state.remember_probabilities(previous)
    extra = [to_document(d) for d in state.feed()]
    with st.status(RUN_STATUS, expanded=True) as status:
        st.write(" → ".join(STEPS))
        result = desk_run(choice, data, extra)
        run = result.value
        _show_steps(run)
        if result.stale:
            label = _stale_label(result.made_at)
        else:
            label = _shared_label(result.made_at) if result.from_cache else _done_label(run)
        status.update(label=label, state="complete", expanded=False)
    state.set_run(run)  # a shared run still becomes this session's current run (cooldown, before/after)
    return run


def run_if_needed(choice: SidebarChoice, data: DeskData) -> DeskRun:
    """Draw the Run button and return the run to display, re-running only when something changed."""
    clicked = st.button("▶️ Run / Re-run analysis", type="primary", width="stretch", help=RUN_HELP)
    rerun = _manual_rerun_allowed(clicked)
    run = state.current_run()
    if rerun or run is None or run.focus != choice.focus:
        run = _execute(choice, data)
    return run
