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

COIN_FLIP = 0.5
PERCENT = 100
HEADING = "All stocks in this run"
CAPTION = "Chance each stock beats the Nifty 50 in 4 weeks. The outlined card is the one you picked."

CARD_TEMPLATE = (
    '<div class="argos-card{focus_class}" role="listitem" aria-label="{aria}">'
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


def card_html(ticker: str, probability: float, direction: str, focused: bool) -> str:
    """One card; every dynamic value is escaped."""
    name = name_of(ticker)
    tone, words = lean(probability)
    prob = f"{probability:.0%}"
    return CARD_TEMPLATE.format(
        focus_class=" argos-card-focus" if focused else "",
        aria=html.escape(f"{name}: {prob}, {direction}, {words}", quote=True),
        initial=html.escape(name[:1].upper()),
        ticker=html.escape(short_ticker(ticker)),
        name=html.escape(name),
        probability=html.escape(prob),
        call=html.escape(direction),
        tone=tone,
        lean=html.escape(words),
    )


def cards_html(run: DeskRun, focus: str) -> str:
    """The whole grid, the picked stock first, the rest from most to least likely to beat the index."""
    reports = sorted(run.reports.items(), key=lambda kv: (kv[0] != focus, -kv[1].forecast.probability))
    cards = "".join(
        card_html(t, r.forecast.probability, r.forecast.direction, t == focus) for t, r in reports
    )
    return GRID_TEMPLATE.format(cards=cards)


def render_stock_cards(run: DeskRun, focus: str) -> None:
    """A heading, a one-line explanation, and the card grid."""
    st.markdown(f"#### {HEADING}")
    st.caption(CAPTION)
    st.html(cards_html(run, focus))
