"""
Tests for Workload Generator and Trace Loader
"""
import sys
import os
import json
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.workload.generator import WorkloadGenerator
from src.workload.trace_loader import TraceLoader


class TestWorkloadGenerator:
    def setup_method(self):
        self.gen = WorkloadGenerator(n_pages=1000, n_requests=500, seed=1)

    def test_random_length(self):
        t = self.gen.get_trace("random")
        assert len(t) == 500

    def test_sequential_length(self):
        t = self.gen.get_trace("sequential")
        assert len(t) == 500

    def test_zipfian_length(self):
        t = self.gen.get_trace("zipfian")
        assert len(t) == 500

    def test_hot_page_length(self):
        t = self.gen.get_trace("hot_page")
        assert len(t) == 500

    def test_changing_hotspot_length(self):
        t = self.gen.get_trace("changing_hotspot")
        assert len(t) == 500

    def test_random_page_range(self):
        t = self.gen.get_trace("random")
        for pid, _, _ in t:
            assert 0 <= pid < 1000

    def test_sequential_pattern(self):
        t = self.gen.get_trace("sequential")
        for i, (pid, _, _) in enumerate(t):
            assert pid == i % 1000

    def test_zipfian_skew(self):
        """Most accesses should be to a small set of pages."""
        t = self.gen.get_trace("zipfian")
        from collections import Counter
        counts = Counter(pid for pid, _, _ in t)
        top_10_pct = sum(v for _, v in counts.most_common(100))
        # Top 10% of pages should have significantly more than 10% of accesses
        assert top_10_pct / 500 > 0.5

    def test_hot_page_skew(self):
        """Hot pages (< 10% of universe) should get > 80% of accesses."""
        t = self.gen.get_trace("hot_page",
                               hot_fraction=0.1, hot_access_prob=0.9)
        hot_accesses = sum(1 for pid, _, _ in t if pid < 100)
        assert hot_accesses / 500 > 0.7

    def test_changing_hotspot_phase_shift(self):
        """Different phases should produce different dominant pages."""
        gen = WorkloadGenerator(n_pages=1000, n_requests=1000, seed=7)
        t = gen.get_trace("changing_hotspot", n_phases=4)
        from collections import Counter
        first_half = Counter(pid for pid, _, _ in t[:500])
        second_half = Counter(pid for pid, _, _ in t[500:])
        top_first = set(pid for pid, _ in first_half.most_common(50))
        top_second = set(pid for pid, _ in second_half.most_common(50))
        # Hot sets should differ
        overlap = len(top_first & top_second)
        assert overlap < 50   # not identical

    def test_mixed_length(self):
        t = self.gen.get_trace("mixed")
        assert len(t) > 0

    def test_invalid_workload(self):
        with pytest.raises(ValueError):
            self.gen.get_trace("nonexistent_workload")

    def test_event_tuple_structure(self):
        t = self.gen.get_trace("random")
        pid, tbl, atype = t[0]
        assert isinstance(pid, int)
        assert isinstance(tbl, str)
        assert atype in ("read", "write")


class TestTraceLoader:
    def test_save_and_load_json(self):
        loader = TraceLoader(trace_dir=tempfile.mkdtemp())
        events = [(i, "test_table", "read") for i in range(100)]
        path = loader.save_json_trace(events, "test.json")
        loaded = loader.load("test.json", fmt="json")
        assert len(loaded) == 100
        assert loaded[0][0] == 0

    def test_load_csv_generic(self):
        import csv
        tmpdir = tempfile.mkdtemp()
        path = os.path.join(tmpdir, "test.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            for i in range(50):
                w.writerow([i, "read"])
        loader = TraceLoader(trace_dir=tmpdir)
        events = loader.load("test.csv", fmt="csv")
        assert len(events) == 50
        assert events[0][0] == 0

    def test_load_missing_file(self):
        loader = TraceLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("nonexistent_file.lis")

    def test_max_requests_truncation(self):
        loader = TraceLoader(trace_dir=tempfile.mkdtemp())
        events = [(i, "t", "read") for i in range(500)]
        loader.save_json_trace(events, "big.json")
        loaded = loader.load("big.json", fmt="json", max_requests=100)
        assert len(loaded) == 100
