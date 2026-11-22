"""
Adaptive Replacement Cache (ARC)
=================================
ARC (Megiddo & Modha 2003) maintains four lists:
  T1  – recently accessed once  (recency)
  T2  – frequently accessed     (frequency)
  B1  – ghost entries for T1 evictees (history)
  B2  – ghost entries for T2 evictees (history)

ARC dynamically balances the target size `p` for T1 vs T2 based on
where ghost hits occur, adapting to workload shifts automatically.
"""

from collections import OrderedDict
from typing import Any, Dict


class ARCCache:
    """Adaptive Replacement Cache."""

    def __init__(self, capacity: int, **kwargs):
        self.capacity = capacity
        self._p = 0          # target size for T1
        self._T1: OrderedDict = OrderedDict()   # recent, once
        self._T2: OrderedDict = OrderedDict()   # frequent
        self._B1: OrderedDict = OrderedDict()   # ghost T1
        self._B2: OrderedDict = OrderedDict()   # ghost T2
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
        # Case 1: Cache hit in T1 or T2
        if page_id in self._T1:
            self._hits += 1
            # Promote to T2 (now frequently used)
            del self._T1[page_id]
            self._T2[page_id] = value
            return True

        if page_id in self._T2:
            self._hits += 1
            # Move to MRU end of T2
            self._T2.move_to_end(page_id)
            return True

        self._misses += 1

        # Case 2: Ghost hit in B1 (missed in T1 recently)
        if page_id in self._B1:
            # Adapt: increase recency target
            delta = max(1, len(self._B2) // max(len(self._B1), 1))
            self._p = min(self._p + delta, self.capacity)
            self._replace(page_id)
            del self._B1[page_id]
            self._T2[page_id] = value
            return False

        # Case 3: Ghost hit in B2 (missed in T2 recently)
        if page_id in self._B2:
            # Adapt: increase frequency target
            delta = max(1, len(self._B1) // max(len(self._B2), 1))
            self._p = max(self._p - delta, 0)
            self._replace(page_id)
            del self._B2[page_id]
            self._T2[page_id] = value
            return False

        # Case 4: Complete miss
        t1_b1_len = len(self._T1) + len(self._B1)
        t1_t2_len = len(self._T1) + len(self._T2)

        if t1_b1_len == self.capacity:
            if len(self._T1) < self.capacity:
                # Evict LRU from B1
                if self._B1:
                    self._B1.popitem(last=False)
                self._replace(page_id)
            else:
                if self._T1:
                    self._T1.popitem(last=False)
        elif t1_b1_len < self.capacity and t1_t2_len >= self.capacity:
            if t1_t2_len + len(self._B1) + len(self._B2) >= 2 * self.capacity:
                if self._B2:
                    self._B2.popitem(last=False)
            self._replace(page_id)

        self._T1[page_id] = value
        return False

    def _replace(self, page_id: int) -> None:
        """Evict from T1 or T2 and place in ghost list."""
        t1_len = len(self._T1)
        if t1_len > 0 and (t1_len > self._p or
           (page_id in self._B2 and t1_len == self._p)):
            # Evict LRU of T1 to B1
            evict_id, _ = self._T1.popitem(last=False)
            self._B1[evict_id] = None
        else:
            if self._T2:
                evict_id, _ = self._T2.popitem(last=False)
                self._B2[evict_id] = None

    def contains(self, page_id: int) -> bool:
        return page_id in self._T1 or page_id in self._T2

    def get_stats(self) -> Dict:
        return {
            "policy": "arc",
            "capacity": self.capacity,
            "size": len(self._T1) + len(self._T2),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self.hit_rate,
            "p": self._p,
            "T1_size": len(self._T1),
            "T2_size": len(self._T2),
        }

    def reset_stats(self):
        self._hits = 0
        self._misses = 0
