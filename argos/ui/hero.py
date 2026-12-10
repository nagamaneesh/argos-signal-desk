"""The hero card: the probability as one big number, key facts as chips, and the stock against the Nifty 50.

Every interpolated string is passed through ``html.escape`` before it reaches the HTML, and the chart always
comes with a "Chart summary:" caption that says the same thing in words.
"""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from argos.data.universe import BENCHMARK, name_of
from argos.pipeline import DeskRun
from argos.ui.format import pp_change, up_down
from argos.ui.headline import kept_out, summary_text
from argos.ui.theme import BG, HERO_MUTED, LIME, TEXT, WHITE
from argos.ui_safety import escape_md

BENCHMARK_NAME = "Nifty 50"
REBASE_TO = 100.0
WINDOWS = {"1M": 21, "3M": 63, "6M": 126}  # trading days
DEFAULT_WINDOW = "6M"
WINDOW_WORDS = {"1M": "month", "3M": "3 months", "6M": "6 months"}
WINDOW_KEY = "hero_window"
WINDOW_LABEL = "Chart window"
WINDOW_HELP = "How far back the price chart goes: 1, 3 or 6 months of trading days."
CHART_HEIGHT = 380
Y_PADDING = 0.04  # share of the plotted range left free above and below the lines
MIN_POINTS = 2  # a line needs at least two prices
HATCH_OPACITY = 0.09
STOCK_LINE_WIDTH = 2.6
INDEX_LINE_WIDTH = 1.8
GRID_COLOUR = "rgba(255, 255, 255, 0.06)"
TRANSPARENT = "rgba(0, 0, 0, 0)"
PLOT_CONFIG = {"displayModeBar": False}

HERO_TEMPLATE = (
    '<div class="argos-hero">'
    "<div>"
    '<p class="argos-hero-label">{name}<span class="argos-hero-ticker">{ticker}</span></p>'
    '<div class="argos-hero-number"><span class="argos-hero-value">{probability}</span>'
    '<span class="argos-pill">{badge}</span></div>'
    '<p class="argos-hero-sub">{subtitle}</p>'
    "</div>"
    '<div class="argos-chips" role="list" aria-label="Key facts about this run">{chips}</div>'
    "</div>"
)
CHIP_TEMPLATE = '<span class="argos-pill{extra}" role="listitem">{text}</span>'


def short_ticker(ticker: str) -> str:
    """Drop the exchange suffix (``HDFCBANK.NS`` -> ``HDFCBANK``) for compact pills."""
    return ticker.split(".", 1)[0]


def hero_badge(probability: float, prev: float | None, direction: str) -> str:
    """The change since the last run in symbols and words, or the call itself on the first run."""
    if prev is None:
        return direction
    delta = probability - prev
    return f"{up_down(delta)} {pp_change(delta)} vs last run"


def _chips(run: DeskRun, focus: str) -> list[tuple[str, bool]]:
    """Key facts as (text, highlighted) pairs; the call is highlighted like the reference's active chip."""
    rep = run.reports[focus]
    return [
        (f"Call: {rep.forecast.direction}", True),
        (f"{rep.citations.passed}/{rep.citations.checked} citations verified", False),
        (f"{kept_out(run)} of {len(run.verdicts)} items kept out", False),
        (f"Run cost ₹{run.usage['cost_inr']:.2f}", False),
    ]


def hero_html(run: DeskRun, focus: str, prev: float | None) -> str:
    """The hero card's HTML; every dynamic value is escaped."""
    fc = run.reports[focus].forecast
    chips = "".join(
        CHIP_TEMPLATE.format(extra=" argos-chip-active" if active else "", text=html.escape(text))
        for text, active in _chips(run, focus)
    )
    name = name_of(focus)
    return HERO_TEMPLATE.format(
        name=html.escape(name),
        ticker=html.escape(short_ticker(focus)),
        probability=html.escape(f"{fc.probability:.0%}"),
        badge=html.escape(hero_badge(fc.probability, prev, fc.direction)),
        subtitle=html.escape(f"chance {name} beats the {BENCHMARK_NAME} over the next 4 weeks"),
        chips=chips,
    )


def rebased(close: pd.DataFrame, focus: str, days: int) -> pd.DataFrame:
    """The stock and the Nifty 50 over the last ``days`` bars, both starting at 100."""
    frame = close[[focus, BENCHMARK]].dropna().tail(days)
    return frame / frame.iloc[0] * REBASE_TO


def hero_figure(frame: pd.DataFrame, focus: str, window: str) -> go.Figure:
    """Lime stock line, white index line, faint hatching bars behind, transparent background."""
    name = name_of(focus)
    low, high = float(frame.min().min()), float(frame.max().max())
    pad = (high - low) * Y_PADDING or 1.0
    fig = go.Figure()
    fig.add_bar(
        x=frame.index,
        y=frame[focus],
        marker={"color": WHITE, "line": {"width": 0}},
        opacity=HATCH_OPACITY,
        hoverinfo="skip",
        showlegend=False,
    )
    for col, label, colour, width in (
        (BENCHMARK, BENCHMARK_NAME, WHITE, INDEX_LINE_WIDTH),
        (focus, name, LIME, STOCK_LINE_WIDTH),
    ):
        fig.add_scatter(
            x=frame.index,
            y=frame[col],
            name=label,
            mode="lines",
            line={"color": colour, "width": width},
            hovertemplate=f"{html.escape(label)}: %{{y:.1f}}<extra></extra>",
        )
    fig.update_layout(
        title={
            "text": f"{short_ticker(focus)} vs {BENCHMARK_NAME}, start = 100, {window}",
            "font": {"size": 14, "color": HERO_MUTED},
            "x": 0,
            "xanchor": "left",
            "y": 0.98,
        },
        height=CHART_HEIGHT,
        margin={"t": 70, "b": 10, "l": 10, "r": 10},
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=TRANSPARENT,
        font={"color": HERO_MUTED},
        bargap=0.55,
        hovermode="x unified",
        hoverlabel={"bgcolor": BG, "bordercolor": BG, "font": {"color": TEXT}},
        legend={"orientation": "h", "y": 1.0, "x": 0, "yanchor": "bottom", "font": {"color": WHITE}},
        yaxis={
            "range": [low - pad, high + pad],
            "gridcolor": GRID_COLOUR,
            "zeroline": False,
            "tickformat": ".0f",
            "automargin": True,
        },
        xaxis={
            "showgrid": False,
            "automargin": True,
            "showspikes": True,
            "spikecolor": LIME,
            "spikethickness": 1,
            "spikedash": "solid",
            "spikemode": "across",
        },
    )
    return fig


def chart_summary(frame: pd.DataFrame, focus: str, window: str) -> str:
    """The chart in words, for screen readers and anyone who skips the picture."""
    name = escape_md(name_of(focus))
    stock, index = (float(frame[c].iloc[-1] - REBASE_TO) for c in (focus, BENCHMARK))
    gap = stock - index
    verdict = "better" if gap >= 0 else "worse"
    return (
        f"Chart summary: over the last {WINDOW_WORDS[window]} ({len(frame)} trading days) {name} went "
        f"{up_down(stock)} {abs(stock):.1f}% and the {BENCHMARK_NAME} went {up_down(index)} {abs(index):.1f}%, "
        f"so {name} did {verdict} than the index by {abs(gap):.1f} percentage points. "
        "Lime line: the stock; white line: the index; faint bars repeat the stock's line."
    )


def _window() -> str:
    """The chosen chart window (falls back to 6 months if the user clears the selection)."""
    choice = st.segmented_control(
        WINDOW_LABEL, list(WINDOWS), default=DEFAULT_WINDOW, key=WINDOW_KEY, help=WINDOW_HELP
    )
    return str(choice) if choice in WINDOWS else DEFAULT_WINDOW


def render_hero(run: DeskRun, focus: str, close: pd.DataFrame, prev: float | None) -> None:
    """Big number and chips, the plain-words summary, then the stock-vs-index chart with its text alternative."""
    st.html(hero_html(run, focus, prev))
    st.markdown(summary_text(run, focus))
    _render_chart(close, focus)


@st.fragment
def _render_chart(close: pd.DataFrame, focus: str) -> None:
    """The window picker and chart; a fragment, so 1M/3M/6M redraws only the chart, not the whole page."""
    window = _window()
    frame = rebased(close, focus, WINDOWS[window])
    if len(frame) < MIN_POINTS:
        st.caption("Chart summary: not enough price history to draw the chart.")
        return
    st.plotly_chart(hero_figure(frame, focus, window), width="stretch", theme=None, config=PLOT_CONFIG)
    st.caption(chart_summary(frame, focus, window))
