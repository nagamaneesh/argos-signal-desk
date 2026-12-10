"""The result tabs; each module renders one tab and owns nothing else."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import streamlit as st

from argos.llm import LLM
from argos.pipeline import DeskRun
from argos.ui.tabs import ask, debate, evidence, forward, gate, how, ledger, portfolio, verdict

TABS_KEY = "result_tabs"  # a key makes the open tab survive the rerun a button inside it triggers
TAB_LABELS = [
    "🧑‍⚖️ Verdict",
    "💬 Ask Argos",
    "📲 Check a forward",
    "🗣️ Debate",
    "🛡️ Security gate",
    "📊 Portfolio & risk",
    "📒 Track record",
    "📚 Evidence",
    "ℹ️ How it works",
]


def render_tabs(
    run: DeskRun, focus: str, mode: str, close: pd.DataFrame, prev: dict[str, float], llm: LLM
) -> None:
    """Lay out the tabs and draw only the open one.

    Streamlit reruns the whole script on every click, and drawing all nine tabs (charts, tables, the portfolio
    maths) made each click slow. With ``on_change="rerun"`` switching tabs reruns the page, and each tab's
    ``open`` flag says which one the user is looking at, so the hidden ones cost nothing.
    """
    tabs = st.tabs(TAB_LABELS, key=TABS_KEY, on_change="rerun")
    report = run.reports[focus]
    ledger.log_once(run, close)  # the track record logs every run, whether or not its tab is open
    renderers: list[Callable[[], None]] = [
        lambda: verdict.render(report, focus, mode),
        lambda: ask.render(run, focus, mode, llm),
        lambda: forward.render(run, focus, mode),
        lambda: debate.render(run, report),
        lambda: gate.render(run),
        lambda: portfolio.render(run, close, prev),
        lambda: ledger.render(run, focus, close),
        lambda: evidence.render(report),
        how.render,
    ]
    for tab, draw in zip(tabs, renderers, strict=True):
        if is_open(tab):
            with tab:
                draw()


def is_open(tab: object) -> bool:
    """Whether a tab is the selected one; a container without the flag (e.g. in tests) counts as open."""
    return bool(getattr(tab, "open", True))
