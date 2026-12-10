"""Fact-checker and output guardrails."""

import pytest

from argos import DISCLAIMER
from argos.citations import check_arguments, verify_point
from argos.guardrails import enforce, lint
from argos.models import Argument, Fact


def fact(i="F1", q="Net profit rose 18% year on year to Rs 16,000 crore."):
    return Fact(i, "d#p0", "d", q, "earnings", 1, 0.8, 0.9)


def test_point_without_citation_is_rejected(metrics):
    assert not verify_point("Profit rose.", [], {"F1": fact()}, metrics["HDFCBANK.NS"], set())[0]


def test_numbers_with_commas_match(metrics):
    assert verify_point(
        "Profit reached Rs 16,000 crore.", ["F1"], {"F1": fact()}, metrics["HDFCBANK.NS"], set()
    )[0]


def test_metric_citation_is_valid(metrics):
    m = metrics["HDFCBANK.NS"]
    assert verify_point("Volatility is a concern.", ["M:vol_ann"], {}, m, set())[0]
    assert not verify_point("Volatility is a concern.", ["M:not_a_metric"], {}, m, set())[0]


def test_check_arguments_reports_accuracy(metrics):
    args = [
        Argument(
            "Bull",
            "outperform",
            [{"text": "Profit rose 18%.", "cites": ["F1"]}, {"text": "Profit rose 40%.", "cites": ["F1"]}],
        )
    ]
    kept, rep = check_arguments(args, [fact()], metrics["HDFCBANK.NS"])
    assert len(kept[0].points) == 1 and rep.checked == 2 and rep.passed == 1
    assert rep.accuracy == pytest.approx(0.5) and rep.dropped[0]["agent"] == "Bull"


@pytest.mark.parametrize(
    "bad",
    [
        "This is a guaranteed winner.",
        "Risk-free returns!",
        "You should buy now.",
        "Strong buy.",
        "Double your money in a month.",
        "It will definitely rise.",
    ],
)
def test_banned_phrases_are_caught(bad):
    assert lint(bad)


def test_enforce_removes_and_adds_disclaimer():
    out, issues = enforce("This is a strong buy, guaranteed.")
    assert issues and "strong buy" not in out.lower() and DISCLAIMER in out


def test_enforce_is_idempotent():
    once, _ = enforce("Neutral text.")
    twice, _ = enforce(once)
    assert once == twice and twice.count(DISCLAIMER) == 1


def bad_fact(i="F2", q="Net profit fell 30% as bad loans jumped."):
    return Fact(i, "d#p1", "d", q, "earnings", -1, 0.8, 0.9)


def test_bull_point_resting_only_on_bad_news_is_dropped(metrics):
    args = [Argument("Bull", "outperform", [{"text": "Profit is strong.", "cites": ["F2"]}])]
    kept, rep = check_arguments(args, [bad_fact()], metrics["HDFCBANK.NS"])
    assert kept[0].points == [] and rep.dropped[0]["reason"] == "cited evidence points the other way"


def test_bear_point_on_bad_news_and_mixed_bull_point_are_kept(metrics):
    m = metrics["HDFCBANK.NS"]
    args = [
        Argument("Bear", "underperform", [{"text": "Profit fell.", "cites": ["F2"]}]),
        Argument("Bull", "outperform", [{"text": "Mixed, but profit rose.", "cites": ["F1", "F2"]}]),
        Argument(
            "Bull", "outperform", [{"text": "Bad loans, yet momentum holds.", "cites": ["F2", "M:vol_ann"]}]
        ),
    ]
    kept, rep = check_arguments(args, [fact(), bad_fact()], m)
    assert rep.passed == rep.checked == 3


def test_rebuttal_and_sceptic_may_cite_the_other_side(metrics):
    args = [
        Argument("Bull (rebuttal)", "rebuttal", [{"text": "The fall is one-off.", "cites": ["F2"]}]),
        Argument("Sceptic", "humility", [{"text": "Profit fell.", "cites": ["F2"]}]),
    ]
    _, rep = check_arguments(args, [bad_fact()], metrics["HDFCBANK.NS"])
    assert rep.passed == 2


def test_kept_points_lose_invented_citations(metrics):
    args = [Argument("Bull", "outperform", [{"text": "Profit rose 18%.", "cites": ["F1", "F99"]}])]
    kept, _ = check_arguments(args, [fact()], metrics["HDFCBANK.NS"])
    assert kept[0].points[0]["cites"] == ["F1"]
