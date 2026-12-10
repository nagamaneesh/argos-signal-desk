"""A compact grid of rounded stock cards, one per stock in the run, like the asset cards of a wallet app.

Each card says where the stock stands against a coin flip with a ▲/▼/■ symbol and words, so the green/red
accent is never the only signal. Every interpolated string is HTML-escaped.
"""

from __future__ import annotations

import html

import streamlit as st

from argos.data.universe import name_of
from argos.pipeline import DeskRun
from argos.ui.format import DOWN_SYMBOL, FLAT_SYMBOL, UP_SYMBOL
from argos.ui.hero import short_ticker
from argos.ui.sidebar import STOCK_KEY

COIN_FLIP = 0.5
PERCENT = 100
HEADING = "All stocks in this run"
CAPTION = (
    "Chance each stock beats the Nifty 50 in 4 weeks. The outlined card is the one you picked; "
    "press Open under any other card to switch to it."
)
COLUMNS = 2
BUTTON_KEY_PREFIX = "argos-card-btn-"  # theme.py styles buttons whose key starts with this

CARD_TEMPLATE = (
    '<div class="argos-card{focus_class}" role="{role}" aria-label="{aria}">'
    '<div class="argos-card-top"><span class="argos-card-icon" aria-hidden="true">{initial}</span>'
    '<span class="argos-card-ticker">{ticker}</span></div>'
    '<div class="argos-card-name">{name}</div>'
    '<div class="argos-card-prob">{probability}</div>'
    '<div class="argos-card-call">{call}</div>'
    '<div class="argos-card-{tone}">{lean}</div>'
    "</div>"
)
GRID_TEMPLATE = '<div class="argos-cards" role="list">{cards}</div>'


def lean(probability: float) -> tuple[str, str]:
    """(css tone, words) for where the probability sits against a coin flip."""
    gap = round(probability * PERCENT) - round(COIN_FLIP * PERCENT)  # matches the rounded % on the card
    if gap > 0:
        return "up", f"{UP_SYMBOL} {gap} pp over 50%"
    if gap < 0:
        return "down", f"{DOWN_SYMBOL} {-gap} pp under 50%"
    return "flat", f"{FLAT_SYMBOL} at 50%"


def card_html(ticker: str, probability: float, direction: str, focused: bool, role: str = "listitem") -> str:
    """One card; every dynamic value is escaped. `role` is "group" when the card stands alone (not in the list)."""
    name = name_of(ticker)
    tone, words = lean(probability)
    prob = f"{probability:.0%}"
    return CARD_TEMPLATE.format(
        focus_class=" argos-card-focus" if focused else "",
        role=role,
        aria=html.escape(f"{name}: {prob}, {direction}, {words}", quote=True),
        initial=html.escape(name[:1].upper()),
        ticker=html.escape(short_ticker(ticker)),
        name=html.escape(name),
        probability=html.escape(prob),
        call=html.escape(direction),
        tone=tone,
        lean=html.escape(words),
    )


def ordered(run: DeskRun, focus: str) -> list[str]:
    """Tickers with the picked stock first, the rest from most to least likely to beat the index."""
    items = sorted(run.reports.items(), key=lambda kv: (kv[0] != focus, -kv[1].forecast.probability))
    return [t for t, _ in items]


def cards_html(run: DeskRun, focus: str) -> str:
    """The whole grid as one static block (used for exports and tests)."""
    reports = [(t, run.reports[t]) for t in ordered(run, focus)]
    cards = "".join(
        card_html(t, r.forecast.probability, r.forecast.direction, t == focus) for t, r in reports
    )
    return GRID_TEMPLATE.format(cards=cards)


def pick(ticker: str) -> None:
    """Button callback: switch the sidebar's stock picker before the rerun draws it."""
    st.session_state[STOCK_KEY] = ticker


def _render_card(run: DeskRun, ticker: str, focus: str) -> None:
    """One card and its button: Open switches to that stock; the picked stock's button says Showing, disabled."""
    forecast = run.reports[ticker].forecast
    st.html(card_html(ticker, forecast.probability, forecast.direction, ticker == focus, role="group"))
    focused = ticker == focus
    st.button(
        "Showing" if focused else f"Open {short_ticker(ticker)}",
        key=f"{BUTTON_KEY_PREFIX}{ticker}",
        on_click=pick,
        args=(ticker,),
        help=f"{name_of(ticker)} is the stock shown now"
        if focused
        else f"Show the analysis for {name_of(ticker)}",
        disabled=focused,
        use_container_width=True,
    )


def render_stock_cards(run: DeskRun, focus: str) -> None:
    """A heading, a one-line explanation, and a 2-column grid of cards that switch stock when opened."""
    st.markdown(f"#### {HEADING}")
    st.caption(CAPTION)
    tickers = ordered(run, focus)
    for start in range(0, len(tickers), COLUMNS):
        for column, ticker in zip(st.columns(COLUMNS), tickers[start : start + COLUMNS], strict=False):
            with column:
                _render_card(run, ticker, focus)
