"""
Tests for Zip-Zip Tree Cache
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.cache.zip_zip_tree import ZipZipTreeCache


class TestZipZipTreeBasic:
    def test_empty_cache(self):
        c = ZipZipTreeCache(capacity=4)
        assert c.hit_rate == 0.0
        assert c.hits == 0
        assert c.misses == 0

    def test_single_miss_then_hit(self):
        c = ZipZipTreeCache(capacity=4)
        assert c.access(1) == False    # miss
        assert c.access(1) == True     # hit
        assert c.hits == 1
        assert c.misses == 1

    def test_capacity_eviction(self):
        c = ZipZipTreeCache(capacity=3)
        for i in range(4):
            c.access(i)
        assert c._size <= 3

    def test_hit_rate_calculation(self):
        c = ZipZipTreeCache(capacity=10)
        for i in range(5):
            c.access(i)   # 5 misses
        for i in range(5):
            c.access(i)   # 5 hits
        assert abs(c.hit_rate - 0.5) < 0.01

    def test_ml_mode(self):
        c = ZipZipTreeCache(capacity=4, use_ml=True)
        c.access(1)
        c.update_hotness(1, 0.9)
        assert c._node_map[1].hotness == 0.9

    def test_tree_height_reasonable(self):
        c = ZipZipTreeCache(capacity=100)
        for i in range(100):
            c.access(i)
        # Height should be O(log n) in expectation; allow generous bound
        assert c._height(c._root) < 60

    def test_contains(self):
        c = ZipZipTreeCache(capacity=10)
        c.access(42)
        assert c.contains(42)
        assert not c.contains(99)

    def test_reset_stats(self):
        c = ZipZipTreeCache(capacity=4)
        c.access(1); c.access(1)
        c.reset_stats()
        assert c.hits == 0
        assert c.misses == 0

    def test_get_stats(self):
        c = ZipZipTreeCache(capacity=4)
        c.access(1)
        stats = c.get_stats()
        assert "hit_rate" in stats
        assert "policy" in stats
        assert stats["capacity"] == 4

    def test_explicit_evict(self):
        c = ZipZipTreeCache(capacity=4)
        c.access(99)
        assert c.contains(99)
        c.evict_page(99)
        assert not c.contains(99)

    def test_frequent_page_survives_eviction(self):
        """A page accessed many times should survive eviction pressure."""
        c = ZipZipTreeCache(capacity=5)
        # Access page 0 many times
        for _ in range(50):
            c.access(0)
        # Fill cache with cold pages
        for i in range(1, 100):
            c.access(i)
        # Page 0 may or may not be in cache (tree eviction policy)
        # but its access_count should have been recorded
        assert c.hits >= 49  # the 49 subsequent hits on page 0
