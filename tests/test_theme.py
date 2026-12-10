"""The dashboard theme: WCAG contrast of every text/background pair, and safe HTML in the hero and cards."""

from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from argos.data.universe import BENCHMARK, UNIVERSE
from argos.ui import cards, hero, theme

HOSTILE = '<script>alert(1)</script><img src=x onerror="alert(2)">'


@pytest.mark.parametrize(("label", "fg", "bg", "minimum"), theme.CONTRAST_PAIRS)
def test_every_text_background_pair_meets_wcag_aa(label, fg, bg, minimum):
    assert theme.contrast_ratio(fg, bg) >= minimum, label


def test_contrast_ratio_matches_known_values():
    assert theme.contrast_ratio("#FFFFFF", "#000000") == pytest.approx(21.0)
    assert theme.contrast_ratio("#777777", "#777777") == pytest.approx(1.0)
    with pytest.raises(ValueError):
        theme.relative_luminance("#FFF")


def test_config_toml_matches_theme_constants():
    import tomllib
    from pathlib import Path

    cfg = tomllib.loads((Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml").read_text())
    t = cfg["theme"]
    assert (t["backgroundColor"], t["secondaryBackgroundColor"], t["textColor"], t["primaryColor"]) == (
        theme.BG,
        theme.PANEL,
        theme.TEXT,
        theme.LIME,
    )


def test_stylesheet_is_constant_and_fetches_nothing():
    css = theme.THEME_CSS
    assert css.startswith("<style>") and css.endswith("</style>")
    assert "@import" not in css and "url(" not in css and "googleapis" not in css


def _run(name_suffix: str = "") -> Any:
    """A minimal stand-in for DeskRun with the fields the hero and cards read."""
    reports = {
        t: SimpleNamespace(
            forecast=SimpleNamespace(probability=p, direction=d, confidence_label="low"),
            citations=SimpleNamespace(passed=3, checked=4, accuracy=0.75),
        )
        for t, p, d in (
            ("HDFCBANK.NS", 0.62, "outperform"),
            ("INFY.NS", 0.38, "underperform"),
            ("TCS.NS", 0.50, "no edge" + name_suffix),
        )
    }
    verdicts = {"a": SimpleNamespace(status="accepted"), "b": SimpleNamespace(status="blocked")}
    return SimpleNamespace(reports=reports, verdicts=verdicts, usage={"cost_inr": 0.12})


def test_hero_html_escapes_a_malicious_stock_name(monkeypatch):
    monkeypatch.setitem(UNIVERSE, "EVIL.NS", {"name": HOSTILE, "sector": "IT", "query": "x"})
    run = _run(name_suffix=HOSTILE)
    run.reports["EVIL.NS"] = run.reports["TCS.NS"]
    out = hero.hero_html(run, "EVIL.NS", prev=None)
    assert "<script>" not in out and "<img" not in out
    assert "&lt;script&gt;" in out
    card = cards.cards_html(run, "EVIL.NS")
    assert "<script>" not in card and "<img" not in card


def test_hero_badge_uses_words_and_symbols():
    assert hero.hero_badge(0.55, None, "no edge") == "no edge"
    assert hero.hero_badge(0.55, 0.50, "no edge") == "▲ up +5.0 pp vs last run"
    assert hero.hero_badge(0.45, 0.50, "no edge").startswith("▼ down")


def test_cards_render_every_stock_with_words_not_colour_alone():
    run = _run()
    out = cards.cards_html(run, "INFY.NS")
    assert out.count('role="listitem"') == len(run.reports)
    assert out.index("INFY") < out.index("HDFCBANK")  # the picked stock comes first
    assert "argos-card-focus" in out
    assert "▲ 12 pp over 50%" in out and "▼ 12 pp under 50%" in out and "■ at 50%" in out


def test_chart_summary_and_figure_describe_both_lines():
    idx = pd.date_range("2026-01-01", periods=5, freq="B")
    close = pd.DataFrame(
        {"HDFCBANK.NS": [100, 101, 102, 103, 110], BENCHMARK: [200, 200, 202, 204, 210]}, index=idx
    )
    frame = hero.rebased(close, "HDFCBANK.NS", 5)
    assert frame.iloc[0].tolist() == [100.0, 100.0]
    text = hero.chart_summary(frame, "HDFCBANK.NS", "1M")
    assert text.startswith("Chart summary:") and "▲ up 10.0%" in text and "better" in text
    fig = hero.hero_figure(frame, "HDFCBANK.NS", "1M")
    assert fig.layout.title.text and len(fig.data) == 3
