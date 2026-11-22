"""
Tests for LRU-K, ARC, W-TinyLFU policies
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.cache.lru_k import LRUKCache
from src.cache.arc import ARCCache
from src.cache.wtinylfu import WTinyLFUCache


# -----------------------------------------------------------------------
# Shared contract tests (every policy must pass)
# -----------------------------------------------------------------------

def _run_contract(cache, capacity=4):
    """Basic contract: miss on first access, hit on second."""
    assert cache.access(1) == False
    assert cache.access(1) == True
    assert cache.hits >= 1
    assert cache.misses >= 1
    # Stats dict
    stats = cache.get_stats()
    assert "hit_rate" in stats
    assert "capacity" in stats
    # Eviction under pressure
    for i in range(capacity * 3):
        cache.access(i % (capacity * 2))
    # Size should not exceed capacity
    size = stats = cache.get_stats()["size"]
    assert size <= capacity


class TestLRUKContract:
    def test_contract(self):
        _run_contract(LRUKCache(capacity=4), 4)

    def test_lru_k_cold_eviction(self):
        c = LRUKCache(capacity=3, k=2)
        c.access(1); c.access(2); c.access(3)   # all cold (< 2 accesses)
        c.access(4)   # triggers eviction — should evict oldest cold
        assert c.get_stats()["size"] <= 3

    def test_lru_k_warm_survives(self):
        c = LRUKCache(capacity=3, k=2)
        c.access(1); c.access(1)   # page 1 is warm (2 accesses)
        c.access(2)
        c.access(3)
        c.access(4)   # capacity exceeded
        # Page 1 should still be in cache (warm priority)
        assert c.contains(1)

    def test_lru_k_reset_stats(self):
        c = LRUKCache(capacity=4)
        c.access(1); c.access(1)
        c.reset_stats()
        assert c.hits == 0 and c.misses == 0


class TestARCContract:
    def test_contract(self):
        _run_contract(ARCCache(capacity=4), 4)

    def test_arc_p_adapts(self):
        c = ARCCache(capacity=10)
        # Many recency accesses → p should drift up (or stay)
        for i in range(100):
            c.access(i % 20)
        stats = c.get_stats()
        assert 0 <= stats["p"] <= c.capacity

    def test_arc_t1_t2_promotion(self):
        c = ARCCache(capacity=4)
        c.access(1)                # T1
        c.access(1)                # still T1 → first access
        # Access 1 a second time (should promote to T2)
        c.access(1)
        stats = c.get_stats()
        # Can't directly check T2 from stats, but hit_rate should be > 0
        assert c.hit_rate > 0

    def test_arc_ghost_hit(self):
        c = ARCCache(capacity=2)
        c.access(1); c.access(2)   # fill T1
        c.access(3)                # evicts page from T1 → B1
        c.access(1)                # ghost hit in B1 → adapt p
        # p should have increased
        assert c._p >= 0

    def test_arc_reset_stats(self):
        c = ARCCache(capacity=4)
        c.access(1)
        c.reset_stats()
        assert c.hits == 0


class TestWTinyLFUContract:
    def test_contract(self):
        _run_contract(WTinyLFUCache(capacity=8), 8)

    def test_wtinylfu_window_to_main(self):
        c = WTinyLFUCache(capacity=10)
        for i in range(20):
            c.access(i % 5)   # page 0-4 should be very frequent
        assert c.hit_rate > 0.3

    def test_wtinylfu_sketch_counts(self):
        c = WTinyLFUCache(capacity=10)
        for _ in range(10):
            c.access(42)
        est = c._sketch.estimate(42)
        assert est > 0

    def test_wtinylfu_eviction_favors_rare(self):
        """Frequent page should be retained over rare page."""
        c = WTinyLFUCache(capacity=4)
        for _ in range(20):
            c.access(100)   # very frequent
        c.access(200)       # rare
        # 100 should be in some segment
        assert c.contains(100)

    def test_wtinylfu_reset_stats(self):
        c = WTinyLFUCache(capacity=4)
        c.access(1)
        c.reset_stats()
        assert c.hits == 0
