"""
W-TinyLFU Cache
===============
Window-TinyLFU (Einziger & Friedman 2017, used in Caffeine Java cache):

Architecture:
  - Window cache (1% of capacity) — LRU, admits all new pages
  - Protected segment (80% of main) — LRU, frequently accessed
  - Probationary segment (20% of main) — LRU, recently promoted from window

Admission to main cache: TinyLFU gate uses a Count-Min Sketch to track
approximate frequency.  A window evictee is admitted only if its estimated
frequency exceeds the probationary evictee's frequency.

Count-Min Sketch uses 4 hash functions over a table of size 2^ceil(log2(capacity)).
Frequencies are halved (aged) every `reset_interval` accesses.
"""

import math
import hashlib
from collections import OrderedDict
from typing import Any, Dict


class _CountMinSketch:
    """Space-efficient approximate frequency counter with aging."""

    def __init__(self, capacity: int):
        self._width = 1 << math.ceil(math.log2(max(capacity, 2)))
        self._depth = 4
        self._table = [[0] * self._width for _ in range(self._depth)]
        self._total = 0
        self._reset_interval = capacity * 8    # reset every 8*capacity insertions
        self._seeds = [0xABCD_1234, 0xDEAD_BEEF, 0x1234_5678, 0xCAFE_BABE]

    def _hash(self, item: int, depth_idx: int) -> int:
        seed = self._seeds[depth_idx]
        h = ((item ^ seed) * 0x9E3779B9) & 0xFFFFFFFF
        h ^= (h >> 16)
        return h % self._width

    def add(self, item: int) -> None:
        for d in range(self._depth):
            col = self._hash(item, d)
            if self._table[d][col] < 15:   # 4-bit saturation
                self._table[d][col] += 1
        self._total += 1
        if self._total >= self._reset_interval:
            self._reset()

    def estimate(self, item: int) -> int:
        return min(self._table[d][self._hash(item, d)] for d in range(self._depth))

    def _reset(self) -> None:
        """Halve all counters (aging)."""
        for row in self._table:
            for i in range(len(row)):
                row[i] >>= 1
        self._total >>= 1


class WTinyLFUCache:
    """Window-TinyLFU cache policy."""

    def __init__(self, capacity: int, window_pct: float = 0.01, **kwargs):
        self.capacity = max(capacity, 4)
        win_size = max(1, int(self.capacity * window_pct))
        main_size = self.capacity - win_size
        protected_size = max(1, int(main_size * 0.80))
        probation_cap = max(1, main_size - protected_size)

        self._win_cap = win_size
        self._pro_cap = protected_size

        self._window: OrderedDict = OrderedDict()       # LRU window
        self._protected: OrderedDict = OrderedDict()    # LRU protected
        self._probation: OrderedDict = OrderedDict()    # LRU probation

        self._sketch = _CountMinSketch(self.capacity)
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

    def _total_size(self) -> int:
        return len(self._window) + len(self._protected) + len(self._probation)

    def access(self, page_id: int, value: Any = None) -> bool:
        self._sketch.add(page_id)

        if page_id in self._window:
            self._hits += 1
            self._window.move_to_end(page_id)
            return True

        if page_id in self._protected:
            self._hits += 1
            self._protected.move_to_end(page_id)
            return True

        if page_id in self._probation:
            self._hits += 1
            # Promote from probation → protected
            del self._probation[page_id]
            self._protected[page_id] = value
            self._protected.move_to_end(page_id)
            # Demote from protected → probation if protected overflows
            if len(self._protected) > self._pro_cap:
                demote_id, demote_val = self._protected.popitem(last=False)
                self._probation[demote_id] = demote_val
            return True

        # Miss — admit to window
        self._misses += 1
        self._window[page_id] = value
        self._window.move_to_end(page_id)

        # Evict from window if overflow
        while len(self._window) > self._win_cap:
            evict_id, evict_val = self._window.popitem(last=False)
            self._admit_to_main(evict_id, evict_val)

        return False

    def _admit_to_main(self, candidate_id: int, candidate_val: Any) -> None:
        """TinyLFU admission gate: compare candidate vs. probation victim."""
        total_main = len(self._protected) + len(self._probation)
        main_cap = self._pro_cap + max(1, self.capacity - self._win_cap - self._pro_cap)

        if total_main < main_cap:
            self._probation[candidate_id] = candidate_val
            return

        # Find LRU victim in probation
        if self._probation:
            victim_id = next(iter(self._probation))
            cand_freq = self._sketch.estimate(candidate_id)
            vict_freq = self._sketch.estimate(victim_id)
            if cand_freq > vict_freq:
                del self._probation[victim_id]
                self._probation[candidate_id] = candidate_val
        # else: candidate rejected (not admitted to main)

    def contains(self, page_id: int) -> bool:
        return (page_id in self._window or
                page_id in self._protected or
                page_id in self._probation)

    def get_stats(self) -> Dict:
        return {
            "policy": "wtinylfu",
            "capacity": self.capacity,
            "size": self._total_size(),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self.hit_rate,
            "window_size": len(self._window),
            "protected_size": len(self._protected),
            "probation_size": len(self._probation),
        }

    def reset_stats(self):
        self._hits = 0
        self._misses = 0
