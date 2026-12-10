"""The shared default-run cache: one desk run per (stock, data, engine) for all sessions, never for feed items."""

import threading
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from argos.llm import LLM
from argos.models import Document
from argos.ui import data as ui_data
from argos.ui import run_cache, runner
from argos.ui.data import DeskData
from argos.ui.run_cache import RunKey, SharedRunCache
from argos.ui.sidebar import SidebarChoice

APP = Path(__file__).resolve().parent.parent / "app.py"
TTL = 1800.0
THREADS = 8
SLOW_RUN_SECONDS = 0.2


class FakeRun:
    """Stands in for a DeskRun: identity, focus, provider and usage are all the cache looks at."""

    def __init__(self, focus: str, provider: str = "offline", usage: dict | None = None) -> None:
        self.focus = focus
        self.provider = provider
        self.usage = usage or {"llm_errors": 0, "trace": []}


@pytest.fixture
def counter(monkeypatch):
    """Replace run_desk with a counting fake and start from an empty shared cache."""
    calls: list[str] = []

    def fake_run_desk(close, volume, news, focus, **kwargs):
        calls.append(focus)
        return FakeRun(focus)

    monkeypatch.setattr(runner, "run_desk", fake_run_desk)
    ui_data.shared_runs().clear(stand_ins=True)
    yield calls
    ui_data.shared_runs().clear(stand_ins=True)


def _data(n_docs: int = 2) -> DeskData:
    close = pd.DataFrame({"X.NS": [1.0, 2.0]}, index=pd.to_datetime(["2026-12-01", "2026-12-02"]))
    docs = [Document(id=f"d{i}", title="t", text="x", source="s", source_type="news") for i in range(n_docs)]
    return DeskData(close, close, "prices snapshot", docs, "news snapshot")


def _choice(focus: str = "HDFCBANK.NS") -> SidebarChoice:
    return SidebarChoice(focus=focus, mode="simple", llm=LLM())


def _feed_item() -> Document:
    return Document(
        id="user-1", title="shock", text="private", source="me", source_type="user", user_added=True
    )


def _key(focus: str = "A") -> RunKey:
    return RunKey(focus, "snapshot", "2026-12-02", 2, "news", "offline", (("judge", "rules"),))


def test_same_key_runs_the_desk_once_and_returns_the_same_object(counter):
    first = runner.desk_run(_choice(), _data(), [])
    second = runner.desk_run(_choice(), _data(), [])
    assert counter == ["HDFCBANK.NS"]
    assert not first.from_cache and second.from_cache
    assert second.value is first.value


def test_degraded_online_run_is_shown_but_not_shared(counter, monkeypatch):
    fallback = {
        "llm_errors": 1,
        "trace": [{"agent": "Judge", "engine": "rules", "reason": "LLM call failed"}],
    }
    monkeypatch.setattr(
        runner, "run_desk", lambda *a, **k: counter.append("x") or FakeRun("A", "gemini", fallback)
    )
    first = runner.desk_run(_choice(), _data(), [])
    second = runner.desk_run(_choice(), _data(), [])
    assert isinstance(first.value, FakeRun) and not first.from_cache and not second.from_cache
    assert len(counter) == 2 and len(ui_data.shared_runs()) == 0


def test_refused_call_without_error_count_is_still_degraded(desk_run):
    refused = replace(desk_run, provider="gemini", usage={"llm_errors": 0, "trace": [{"engine": "rules"}]})
    clean = replace(desk_run, provider="gemini", usage={"llm_errors": 0, "trace": [{"engine": "llm"}]})
    assert not runner.is_shareable(refused) and runner.is_shareable(clean)


def test_clean_offline_run_from_the_real_desk_is_shared(desk_run):
    assert desk_run.provider == "offline" and runner.is_shareable(desk_run)
    ui_data.clear_caches()
    cache = ui_data.shared_runs()
    stored = cache.get_or_compute(_key(), lambda: desk_run, keep=runner.is_shareable)
    assert not stored.from_cache and cache.get_or_compute(_key(), lambda: desk_run).from_cache
    ui_data.clear_caches()


def test_runs_with_feed_items_are_never_cached_or_shared(counter):
    private = runner.desk_run(_choice(), _data(), [_feed_item()])
    again = runner.desk_run(_choice(), _data(), [_feed_item()])
    assert not private.from_cache and not again.from_cache
    assert len(ui_data.shared_runs()) == 0
    default = runner.desk_run(_choice(), _data(), [])
    assert not default.from_cache and default.value is not private.value
    assert len(counter) == 3


def test_different_stock_gets_its_own_entry(counter):
    a = runner.desk_run(_choice("HDFCBANK.NS"), _data(), [])
    b = runner.desk_run(_choice("INFY.NS"), _data(), [])
    assert counter == ["HDFCBANK.NS", "INFY.NS"]
    assert a.value is not b.value and len(ui_data.shared_runs()) == 2


def test_new_data_snapshot_is_a_new_key(counter):
    runner.desk_run(_choice(), _data(n_docs=2), [])
    runner.desk_run(_choice(), _data(n_docs=3), [])
    assert len(counter) == 2


def test_clear_caches_clears_the_shared_runs(counter):
    runner.desk_run(_choice(), _data(), [])
    ui_data.clear_caches()
    assert len(ui_data.shared_runs()) == 0
    assert not runner.desk_run(_choice(), _data(), []).from_cache
    assert len(counter) == 2


def test_concurrent_requests_for_one_key_run_the_desk_once():
    calls: list[int] = []
    cache: SharedRunCache[object] = SharedRunCache(TTL)
    start = threading.Barrier(THREADS)
    results: list[object] = []

    def compute() -> object:
        calls.append(1)
        time.sleep(SLOW_RUN_SECONDS)
        return object()

    def visitor() -> None:
        start.wait()
        results.append(cache.get_or_compute(_key(), compute).value)

    threads = [threading.Thread(target=visitor) for _ in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1
    assert len(results) == THREADS and all(r is results[0] for r in results)


def test_ttl_is_respected_with_an_injected_clock():
    now = [0.0]
    cache: SharedRunCache[int] = SharedRunCache(TTL, clock=lambda: now[0])
    made = iter(range(10))
    assert cache.get_or_compute(_key(), lambda: next(made)).value == 0
    now[0] = TTL - 1
    assert cache.get_or_compute(_key(), lambda: next(made)).from_cache
    now[0] = TTL
    fresh = cache.get_or_compute(_key(), lambda: next(made))
    assert fresh.value == 1 and not fresh.from_cache


def test_expired_entries_are_pruned_when_a_new_one_is_stored():
    now = [0.0]
    cache: SharedRunCache[int] = SharedRunCache(TTL, clock=lambda: now[0])
    cache.get_or_compute(_key("A"), lambda: 1)
    now[0] = TTL + 1
    cache.get_or_compute(_key("B"), lambda: 2)
    assert len(cache) == 1


def test_a_failed_run_is_not_cached():
    cache: SharedRunCache[int] = SharedRunCache(TTL)

    def boom() -> int:
        raise RuntimeError("quota")

    with pytest.raises(RuntimeError):
        cache.get_or_compute(_key(), boom)
    assert len(cache) == 0 and not cache.get_or_compute(_key(), lambda: 3).from_cache


def test_shared_label_shows_ist_time_and_refresh_interval():
    made = datetime(2026, 12, 10, 4, 0, tzinfo=UTC)
    assert runner._shared_label(made) == "Loaded the shared analysis from 09:30 IST (refreshes every 30 min)"


def test_second_session_is_served_from_the_shared_cache(monkeypatch):
    monkeypatch.setenv("ARGOS_DATA", "snapshot")
    ui_data.clear_caches()
    first = AppTest.from_file(str(APP), default_timeout=90)
    first.run()
    second = AppTest.from_file(str(APP), default_timeout=90)
    second.run()
    assert not first.exception and not second.exception
    labels = [s.label for s in second.status]
    assert any(label.startswith("Loaded the shared analysis") for label in labels), labels
    p_first = next(m for m in first.metric if m.label.startswith("P(beats")).value
    p_second = next(m for m in second.metric if m.label.startswith("P(beats")).value
    assert p_first == p_second


DEGRADED = {"llm_errors": 1, "trace": [{"agent": "Judge", "engine": "rules", "reason": "LLM call failed"}]}
CLEAN = {"llm_errors": 0, "trace": [{"agent": "Judge", "engine": "llm", "reason": "ok"}]}


def test_degraded_run_is_replaced_by_the_last_good_analysis():
    now = [0.0]
    cache: SharedRunCache[FakeRun] = SharedRunCache(TTL, clock=lambda: now[0])
    good = FakeRun("A", "gemini", CLEAN)
    cache.get_or_compute(_key(), lambda: good, keep=runner.is_shareable)
    now[0] = TTL + 1  # the shared copy expired and the provider is failing now
    got = cache.get_or_compute(_key(), lambda: FakeRun("A", "gemini", DEGRADED), keep=runner.is_shareable)
    assert got.value is good and got.stale and got.from_cache


def test_stand_in_survives_refresh_but_not_a_day():
    now = [0.0]
    cache: SharedRunCache[FakeRun] = SharedRunCache(TTL, clock=lambda: now[0])
    good = FakeRun("A", "gemini", CLEAN)
    cache.get_or_compute(_key(), lambda: good, keep=runner.is_shareable)
    cache.clear()  # Refresh button
    bad = FakeRun("A", "gemini", DEGRADED)
    assert cache.get_or_compute(_key(), lambda: bad, keep=runner.is_shareable).value is good
    now[0] = run_cache.LAST_GOOD_MAX_AGE_S
    late = cache.get_or_compute(_key(), lambda: bad, keep=runner.is_shareable)
    assert late.value is bad and not late.stale


def test_stand_in_is_per_stock():
    cache: SharedRunCache[FakeRun] = SharedRunCache(TTL)
    cache.get_or_compute(_key("A"), lambda: FakeRun("A", "gemini", CLEAN), keep=runner.is_shareable)
    bad = FakeRun("B", "gemini", DEGRADED)
    assert cache.get_or_compute(_key("B"), lambda: bad, keep=runner.is_shareable).value is bad


def test_failover_that_recovered_is_a_full_ai_run():
    recovered = {
        "llm_errors": 1,
        "trace": [
            {"agent": "Bull", "engine": "rules", "reason": "LLM call failed (503)"},
            {"agent": "Bull", "engine": "llm", "reason": "ok"},
        ],
    }
    assert runner.is_shareable(FakeRun("A", "gemini", recovered))
    still_down = {"trace": [{"agent": "Bull", "engine": "llm"}, {"agent": "Bull", "engine": "rules"}]}
    assert not runner.is_shareable(FakeRun("A", "gemini", still_down))


def test_stale_label_says_the_ai_is_busy():
    label = runner._stale_label(datetime(2026, 12, 10, 14, 30, tzinfo=UTC))
    assert "busy" in label and "20:00 IST" in label
