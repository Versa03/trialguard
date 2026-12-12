"""FR-10 server-side guards: per-IP rate limit and a daily USD cap on the shared LLM key."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone


class RateLimited(Exception):
    pass


class BudgetExhausted(Exception):
    pass


class RateLimiter:
    def __init__(self, limit: int = 10, window_s: float = 60.0, clock=time.monotonic) -> None:
        self.limit, self.window_s, self.clock = limit, window_s, clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = self.clock()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                raise RateLimited(key)
            hits.append(now)
            for stale in [k for k, v in self._hits.items() if not v or now - v[-1] >= self.window_s]:
                del self._hits[stale]


class DailyBudget:
    def __init__(self, cap_usd: float, today=lambda: datetime.now(timezone.utc).date()) -> None:
        self.cap_usd, self.today = cap_usd, today
        self._day = today()
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def _roll(self) -> None:
        if self.today() != self._day:
            self._day, self.spent_usd = self.today(), 0.0

    def check(self) -> None:
        with self._lock:
            self._roll()
            if self.spent_usd >= self.cap_usd:
                raise BudgetExhausted(f"daily cap ${self.cap_usd:.2f} reached")

    def charge(self, usd: float) -> None:
        with self._lock:
            self._roll()
            self.spent_usd += usd
