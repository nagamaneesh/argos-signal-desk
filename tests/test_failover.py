"""Model failover: when Google returns 5xx for one Gemini model, the call moves to the other configured model,
and the broken model is skipped for a cooldown. Fake HTTP only: no real key, no network."""

import pytest
import requests

from argos import llm as L
from tests.test_gemini import FAKE_KEY, FakeResp, ok

READER = "gemini-3.1-flash-lite"
JUDGE = "gemini-3.5-flash"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(L, "_load_dotenv", lambda: None)
    for k in (
        "ARGOS_READER_MODEL",
        "ARGOS_JUDGE_MODEL",
        "ARGOS_GEMINI_READER_MODEL",
        "ARGOS_GEMINI_JUDGE_MODEL",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ARGOS_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    L._WINDOW.clear()
    L._unhealthy_until.clear()
    yield L.LLM()
    L._WINDOW.clear()
    L._unhealthy_until.clear()


def _route(monkeypatch, statuses):
    """Fake requests.post: per-model HTTP status; records which models were called, in order."""
    calls = []

    def post(url, **_):
        model = url.split("/models/")[1].split(":")[0]
        calls.append(model)
        code = statuses.get(model, 200)
        return ok(f"answer from {model}") if code == 200 else FakeResp(code)

    monkeypatch.setattr(requests, "post", post)
    return calls


def test_reader_outage_fails_over_to_the_judge_model(client, monkeypatch):
    calls = _route(monkeypatch, {READER: 503})
    assert client.models["reader"] == READER
    assert client.complete("s", "u", role="reader") == f"answer from {JUDGE}"
    assert calls == [READER, JUDGE]


def test_broken_model_is_skipped_during_cooldown(client, monkeypatch):
    calls = _route(monkeypatch, {READER: 503})
    client.complete("s", "u", role="reader")
    calls.clear()
    assert client.complete("s", "u", role="reader") == f"answer from {JUDGE}"
    assert calls == [JUDGE]  # no second wasted request to the broken model


def test_model_is_tried_again_after_the_cooldown(client, monkeypatch):
    calls = _route(monkeypatch, {})
    L._unhealthy_until[READER] = 0.0  # cooldown already over
    client.complete("s", "u", role="reader")
    assert calls == [READER]


def test_bad_request_does_not_fail_over(client, monkeypatch):
    calls = _route(monkeypatch, {READER: 400})
    assert client.complete("s", "u", role="reader") is None
    assert calls == [READER]
    assert L.model_order(READER, JUDGE) == [READER, JUDGE]  # a 4xx is our problem, not an outage


def test_both_models_down_falls_back_to_rules_with_reasons(client, monkeypatch):
    _route(monkeypatch, {READER: 503, JUDGE: 500})
    assert client.complete("s", "u", role="reader") is None
    assert len(client.usage.errors) == 2
    assert all(row["engine"] == "rules" for row in client.usage.trace)


def test_judge_outage_fails_over_to_the_reader_model(client, monkeypatch):
    calls = _route(monkeypatch, {JUDGE: 503})
    assert client.complete("s", "u", role="judge") == f"answer from {READER}"
    assert calls == [JUDGE, READER]


def test_timeout_counts_as_an_outage():
    assert L._is_outage(requests.Timeout())
    assert L._is_outage(requests.ConnectionError())
    assert not L._is_outage(ValueError("bad json"))


def test_same_model_for_both_roles_has_nothing_to_fail_over_to():
    assert L.model_order(JUDGE, JUDGE) == [JUDGE]


def test_unusable_reply_is_traced_as_rules_not_ok(client, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda url, **_: ok("sorry, no json here"))
    assert client.complete_json("s", "u", role="reader", agent="Bull") is None
    row = client.usage.trace[-1]
    assert row["agent"] == "Bull" and row["engine"] == "rules" and "no JSON" in row["reason"]
    assert row["tokens"] > 0  # the spend is still shown


def test_note_fallback_adds_a_row_when_none_exists(client):
    client.note_fallback("Judge", "missing thesis")
    assert client.usage.trace == [
        {
            "agent": "Judge",
            "engine": "rules",
            "model": "-",
            "reason": "AI reply unusable (missing thesis); rules used instead",
        }
    ]


def test_spent_quota_fails_over_to_the_other_model(client, monkeypatch):
    calls = _route(monkeypatch, {READER: 429})
    assert client.complete("s", "u", role="reader") == f"answer from {JUDGE}"
    assert calls == [READER, JUDGE]
