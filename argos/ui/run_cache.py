"""A process-wide, TTL-bound cache for the default desk run, shared by every visitor session.

Pure Python (no Streamlit), so the expiry and locking rules can be tested with an injectable clock.

Only runs built from public data belong here: the caller must never store a run that includes a user's own
Market Shock items, because every session that asks for the same key gets the very same object back.

Thundering herd: the first session to miss a key takes that key's lock and runs the desk; any session that asks
for the same key meanwhile blocks on the lock and, once it gets it, finds the fresh entry instead of running the
desk again. Different keys use different locks, so one slow stock never holds up another. (Streamlit 1.68's own
``st.cache_data`` / ``st.cache_resource`` do the same thing internally with a per-value-key
``compute_value_lock``; this module does it explicitly because the desk run takes unhashable inputs such as
DataFrames and the LLM client, and because the expiry must be testable without sleeping.)
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class RunKey:
    """What makes two default runs interchangeable: same stock, same data, same reasoning engine."""

    focus: str
    data_mode: str
    last_price_date: str
    n_documents: int
    news_source: str  # carries the live/snapshot marker that switches live corroboration on
    provider: str
    models: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Cached(Generic[T]):
    """A stored value plus when it was made (wall clock for display, monotonic clock for expiry)."""

    value: T
    made_at: datetime
    made_tick: float


@dataclass(frozen=True)
class Lookup(Generic[T]):
    """What ``get_or_compute`` hands back: the value, when it was made, and whether it came from the cache."""

    value: T
    made_at: datetime
    from_cache: bool


class SharedRunCache(Generic[T]):
    """Key → value with a time-to-live, a lock per key and a ``clear`` for the Refresh button."""

    def __init__(
        self,
        ttl_seconds: float,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        """``clock`` measures expiry (monotonic); ``wall_clock`` stamps the time shown to the user."""
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._wall_clock = wall_clock
        self._entries: dict[RunKey, Cached[T]] = {}
        self._key_locks: dict[RunKey, threading.Lock] = {}
        self._guard = threading.Lock()  # protects the two dicts above, never held while computing

    def _lock_for(self, key: RunKey) -> threading.Lock:
        """The lock that serialises computing ``key`` (created on first use)."""
        with self._guard:
            return self._key_locks.setdefault(key, threading.Lock())

    def _fresh(self, key: RunKey) -> Cached[T] | None:
        """The entry for ``key`` if it has not expired; expired entries are dropped."""
        with self._guard:
            entry = self._entries.get(key)
            if entry is not None and self._clock() - entry.made_tick >= self.ttl_seconds:
                del self._entries[key]
                entry = None
            return entry

    def _store(self, key: RunKey, value: T) -> Cached[T]:
        """Save a new entry and drop every expired one, so old data snapshots do not pile up."""
        now = self._clock()
        entry = Cached(value=value, made_at=self._wall_clock(), made_tick=now)
        with self._guard:
            self._entries = {k: e for k, e in self._entries.items() if now - e.made_tick < self.ttl_seconds}
            self._entries[key] = entry
        return entry

    def get_or_compute(
        self, key: RunKey, compute: Callable[[], T], keep: Callable[[T], bool] = lambda _: True
    ) -> Lookup[T]:
        """Return the cached value for ``key``, or compute it once while other callers for that key wait.

        A computed value for which ``keep`` is false (a degraded run) is returned to this caller only and not
        stored, so the next caller for the key computes again instead of inheriting it.
        """
        entry = self._fresh(key)
        if entry is not None:
            return Lookup(entry.value, entry.made_at, from_cache=True)
        with self._lock_for(key):
            entry = self._fresh(key)  # another session may have finished while we waited
            if entry is not None:
                return Lookup(entry.value, entry.made_at, from_cache=True)
            value = compute()  # an exception leaves nothing cached
            if not keep(value):
                return Lookup(value, self._wall_clock(), from_cache=False)
            entry = self._store(key, value)
        return Lookup(entry.value, entry.made_at, from_cache=False)

    def clear(self) -> None:
        """Forget every entry (the sidebar's Refresh button)."""
        with self._guard:
            self._entries.clear()

    def __len__(self) -> int:
        """Number of stored entries, expired or not (for tests and diagnostics)."""
        with self._guard:
            return len(self._entries)
