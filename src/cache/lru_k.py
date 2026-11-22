"""
LRU-K Cache
===========
LRU-K keeps the K most recent access timestamps per page and evicts the page
whose K-th-most-recent access is oldest (i.e., lowest backward K-distance).
Pages accessed fewer than K times are treated as "new" and form a cold queue
evicted before any K-history page.

Default K = 2 (matches the original LRU-2 paper by O'Neil et al. 1993).
"""

import time
from collections import defaultdict, OrderedDict
from typing import Any, Dict, Optional


class LRUKCache:
    """LRU-K buffer cache policy."""

    def __init__(self, capacity: int, k: int = 2, **kwargs):
        self.capacity = capacity
        self.k = k
        # history[page_id] = list of last-K access timestamps (oldest first)
        self._history: Dict[int, list] = defaultdict(list)
        self._cache: Dict[int, Any] = {}
        # Cold queue: pages with < k accesses, in FIFO order
        self._cold: OrderedDict = OrderedDict()
        self._hits = 0
        self._misses = 0

    @property
    def hits(self):
        return self._hits

    @property
    def misses(self):
        return self._misses

    @property
    def hit_rate(self):
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    def access(self, page_id: int, value: Any = None) -> bool:
        now = time.monotonic()
        hit = page_id in self._cache

        if hit:
            self._hits += 1
        else:
            self._misses += 1
            if len(self._cache) >= self.capacity:
                self._evict()
            self._cache[page_id] = value

        # Update history
        hist = self._history[page_id]
        hist.append(now)
        if len(hist) > self.k:
            hist.pop(0)

        # Manage cold vs. warm classification
        if len(hist) < self.k:
            if page_id not in self._cold:
                self._cold[page_id] = True
            else:
                self._cold.move_to_end(page_id)
        else:
            # Graduated to warm; remove from cold if present
            if page_id in self._cold:
                del self._cold[page_id]

        return hit

    def contains(self, page_id: int) -> bool:
        return page_id in self._cache

    def _evict(self) -> None:
        # First evict from cold queue (FIFO)
        if self._cold:
            victim = next(iter(self._cold))
            del self._cold[victim]
            del self._cache[victim]
            del self._history[victim]
            return

        # Evict the warm page with the smallest backward K-distance
        # (i.e., oldest K-th access)
        victim = None
        oldest_kth = float("inf")
        for pid in list(self._cache.keys()):
            if pid in self._cold:
                continue
            hist = self._history[pid]
            if len(hist) >= self.k:
                kth = hist[0]   # oldest of last-K accesses
            else:
                kth = hist[0] if hist else float("inf")
            if kth < oldest_kth:
                oldest_kth = kth
                victim = pid

        if victim is not None:
            del self._cache[victim]
            del self._history[victim]

    def get_stats(self) -> Dict:
        return {
            "policy": f"lru_k(k={self.k})",
            "capacity": self.capacity,
            "size": len(self._cache),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self.hit_rate,
        }

    def reset_stats(self):
        self._hits = 0
        self._misses = 0
