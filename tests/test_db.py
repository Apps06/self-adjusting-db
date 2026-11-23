"""
Tests for RDBMS (3NF schema) and NoSQL stores
"""
import sys
import os
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.db.rdbms import RDBMSManager
from src.db.nosql import NoSQLTraceStore


class TestRDBMS:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        db_path = os.path.join(self.tmpdir, "test.db")
        self.db = RDBMSManager(db_path)

    def teardown_method(self):
        self.db.close()

    # ------------------------------------------------------------------
    # Schema integrity
    # ------------------------------------------------------------------

    def test_all_tables_created(self):
        tables = {r[0] for r in self.db._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        for t in ("PAGE", "WORKLOAD", "CACHE_POLICY", "BENCHMARK_RUN",
                  "ACCESS_EVENT", "CACHE_FRAME", "METRIC_SUMMARY"):
            assert t in tables, f"Missing table: {t}"

    def test_views_created(self):
        views = {r[0] for r in self.db._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='view'"
        ).fetchall()}
        assert "V_METRIC_COMPUTED" in views, "Missing view: V_METRIC_COMPUTED"
        assert "V_RUN_SUMMARY"     in views, "Missing view: V_RUN_SUMMARY"

    def test_access_event_no_table_name_column(self):
        """3NF: ACCESS_EVENT must NOT have a table_name column (lives in PAGE)."""
        cols = {r[1] for r in self.db._conn.execute(
            "PRAGMA table_info(ACCESS_EVENT)"
        ).fetchall()}
        assert "table_name" not in cols, \
            "3NF violation: ACCESS_EVENT still has table_name"

    def test_cache_frame_no_table_name_column(self):
        """3NF: CACHE_FRAME must NOT have a table_name column (lives in PAGE)."""
        cols = {r[1] for r in self.db._conn.execute(
            "PRAGMA table_info(CACHE_FRAME)"
        ).fetchall()}
        assert "table_name" not in cols, \
            "3NF violation: CACHE_FRAME still has table_name"

    def test_metric_summary_no_derived_rate_columns(self):
        """3NF: METRIC_SUMMARY must NOT store hit_rate or miss_rate (derived)."""
        cols = {r[1] for r in self.db._conn.execute(
            "PRAGMA table_info(METRIC_SUMMARY)"
        ).fetchall()}
        assert "hit_rate"  not in cols, \
            "3NF violation: METRIC_SUMMARY still stores derived hit_rate"
        assert "miss_rate" not in cols, \
            "3NF violation: METRIC_SUMMARY still stores derived miss_rate"

    def test_metric_summary_has_raw_counts(self):
        """METRIC_SUMMARY must store total_hits, total_misses, total_requests."""
        cols = {r[1] for r in self.db._conn.execute(
            "PRAGMA table_info(METRIC_SUMMARY)"
        ).fetchall()}
        assert "total_hits"     in cols
        assert "total_misses"   in cols
        assert "total_requests" in cols

    def test_view_computes_hit_rate(self):
        """V_METRIC_COMPUTED must expose hit_rate computed from raw counts."""
        # Insert minimal data
        self.db.upsert_page(1, "t", "data", 8192)
        wid = self.db.insert_workload("random", 100, 100)
        pid = self.db.upsert_policy("lru_k")
        run_id = self.db.start_run(wid, pid, 32)
        self.db.finish_run(run_id, 100.0)
        self.db.insert_metrics(run_id, {
            "total_requests": 100,
            "total_hits": 60,
            "total_misses": 40,
            "avg_latency_us": 5.0,
            "throughput_rps": 1000.0,
            "adaptability_score": 0.6,
        })
        row = self.db.get_metric_computed(run_id)
        assert row is not None
        assert abs(row["hit_rate"]  - 0.60) < 1e-6
        assert abs(row["miss_rate"] - 0.40) < 1e-6

    # ------------------------------------------------------------------
    # Functional tests
    # ------------------------------------------------------------------

    def test_insert_workload(self):
        wid = self.db.insert_workload("zipfian", 1000, 5000)
        assert isinstance(wid, int) and wid > 0

    def test_upsert_policy_idempotent(self):
        pid1 = self.db.upsert_policy("arc", "ARC")
        pid2 = self.db.upsert_policy("arc", "ARC")
        assert pid1 == pid2

    def test_full_run_lifecycle_3nf(self):
        """Full experiment lifecycle with 3NF-compliant inserts."""
        # 1. Register pages in PAGE first (FK requirement)
        self.db.upsert_page(42, "orders", "data", 8192)
        self.db.upsert_page(99, "products", "index", 4096)

        wid = self.db.insert_workload("zipfian", 1000, 1000)
        pid = self.db.upsert_policy("arc", "ARC")
        run_id = self.db.start_run(wid, pid, cache_size=64)
        assert run_id > 0

        # 2. Insert 3NF events (5-tuple: no table_name)
        events = [(run_id, 42, "read", 1, i) for i in range(50)] + \
                 [(run_id, 99, "write", 0, i + 50) for i in range(50)]
        self.db.bulk_insert_events(events)

        # 3. Finish run + insert raw metrics
        self.db.finish_run(run_id, 1500.0)
        self.db.insert_metrics(run_id, {
            "total_requests": 100,
            "total_hits": 50,
            "total_misses": 50,
            "avg_latency_us": 10.0,
            "throughput_rps": 1000.0,
            "adaptability_score": 0.5,
        })

        # 4. Query via view — derived rates computed
        all_m = self.db.get_all_metrics()
        assert len(all_m) >= 1
        row = next(r for r in all_m if r["run_id"] == run_id)
        assert abs(row["hit_rate"]  - 0.5) < 1e-6
        assert abs(row["miss_rate"] - 0.5) < 1e-6

    def test_access_event_joined_query(self):
        """get_run_events_with_page() must retrieve table_name from PAGE (FK join)."""
        self.db.upsert_page(7, "inventory", "data", 8192)
        wid = self.db.insert_workload("hot_page", 100, 100)
        pid = self.db.upsert_policy("wtinylfu")
        run_id = self.db.start_run(wid, pid, 16)
        self.db.bulk_insert_events([(run_id, 7, "read", 1, 0)])
        self.db.finish_run(run_id, 50.0)

        events = self.db.get_run_events_with_page(run_id)
        assert len(events) == 1
        assert events[0]["table_name"] == "inventory"   # from PAGE via FK join

    def test_snapshot_frames_3nf(self):
        """CACHE_FRAME snapshots without table_name; join PAGE to get it."""
        self.db.upsert_page(5, "logs", "data", 8192)
        wid = self.db.insert_workload("hot_page", 100, 100)
        pid = self.db.upsert_policy("zip_zip_tree")
        run_id = self.db.start_run(wid, pid, 128)

        frames = [{"page_id": 5, "is_dirty": False,
                   "pin_count": 0, "hotness": 0.9}]
        self.db.snapshot_frames(run_id, frames)

        rows = self.db._conn.execute(
            "SELECT COUNT(*) FROM CACHE_FRAME WHERE run_id=?", (run_id,)
        ).fetchone()[0]
        assert rows == 1

        joined = self.db.get_frames_with_page(run_id)
        assert joined[0]["table_name"] == "logs"  # page registered as logs


class TestNoSQLStore:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.store = NoSQLTraceStore(store_dir=self.tmpdir)

    def test_backend_type(self):
        assert self.store.backend_type in ("filesystem", "mongodb")

    def test_insert_and_retrieve(self):
        events = [(i, "t", "read") for i in range(50)]
        self.store.insert_trace("trace_01", events,
                                {"workload": "random", "n_pages": 1000})
        loaded = self.store.get_trace("trace_01")
        assert len(loaded) == 50
        assert loaded[0][0] == 0

    def test_list_traces(self):
        self.store.insert_trace("t1", [(1, "t", "r")], {})
        self.store.insert_trace("t2", [(2, "t", "r")], {})
        trace_ids = [t["trace_id"] for t in self.store.list_traces()]
        assert "t1" in trace_ids
        assert "t2" in trace_ids

    def test_delete_trace(self):
        self.store.insert_trace("del_me", [(1, "t", "r")], {})
        assert self.store.delete_trace("del_me")
        assert self.store.get_trace("del_me") == []

    def test_query_traces(self):
        self.store.insert_trace("q1", [], {"workload": "zipfian"})
        self.store.insert_trace("q2", [], {"workload": "random"})
        results = self.store.query_traces(
            lambda d: d.get("metadata", {}).get("workload") == "zipfian"
        )
        ids = [r["trace_id"] for r in results]
        assert "q1" in ids
        assert "q2" not in ids

    def test_replay_trace(self):
        events = [(42, "my_table", "write")]
        self.store.insert_trace("replay_test", events, {})
        replayed = self.store.replay_trace("replay_test")
        assert replayed[0][0] == 42
        assert replayed[0][2] == "write"

    def test_path_traversal_blocked(self):
        """Security: attempting directory traversal in trace_id must raise ValueError."""
        with pytest.raises(ValueError, match="path traversal|illegal character"):
            self.store.insert_trace("../../malicious", [(1, "t", "read")], {})

        with pytest.raises(ValueError, match="path traversal|illegal character"):
            self.store.get_trace("../evil")

        with pytest.raises(ValueError, match="path traversal|illegal character"):
            self.store.delete_trace("..\\secret")

    def test_invalid_event_structure_rejected(self):
        """Validation: non-tuple or bad page_id events must be rejected."""
        with pytest.raises(ValueError, match="Invalid access event"):
            self.store.insert_trace("bad_trace", ["not_a_tuple"], {})

        with pytest.raises(ValueError, match="Invalid page_id"):
            self.store.insert_trace("bad_page", [(-5, "t", "read")], {})


class TestDBMSValidationAndSecurity:
    """Security and domain validation test suite for RDBMS."""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        db_path = os.path.join(self.tmpdir, "secure_test.db")
        self.db = RDBMSManager(db_path)

    def teardown_method(self):
        self.db.close()

    def test_sql_injection_resilience(self):
        """Parameterized queries must neutralize SQL injection attempts."""
        evil_name = "test_policy'; DROP TABLE PAGE; --"
        pid = self.db.upsert_policy(evil_name, "Injected policy")
        assert pid > 0

        # PAGE table must still exist and be intact
        tables = {r[0] for r in self.db._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        assert "PAGE" in tables

    def test_page_validation_rejects_negative_or_bad_type(self):
        """Validation: page_id and size must be positive, page_type must be valid."""
        with pytest.raises(ValueError, match="Invalid page_id"):
            self.db.upsert_page(-1, "orders", "data", 8192)

        with pytest.raises(ValueError, match="Invalid page_type"):
            self.db.upsert_page(10, "orders", "invalid_type", 8192)

        with pytest.raises(ValueError, match="Invalid size_bytes"):
            self.db.upsert_page(10, "orders", "data", -4096)

    def test_workload_validation(self):
        """Validation: Workload dimensions must be strictly positive."""
        with pytest.raises(ValueError, match="n_pages must be positive"):
            self.db.insert_workload("test", n_pages=0, n_requests=100)

        with pytest.raises(ValueError, match="n_requests must be positive"):
            self.db.insert_workload("test", n_pages=100, n_requests=-1)

    def test_benchmark_run_validation(self):
        """Validation: cache size must be > 0 and ml_type must be allowed."""
        wid = self.db.insert_workload("zipfian", 100, 100)
        pid = self.db.upsert_policy("arc")

        with pytest.raises(ValueError, match="Invalid cache_size"):
            self.db.start_run(wid, pid, cache_size=-10)

        with pytest.raises(ValueError, match="Invalid ml_type"):
            self.db.start_run(wid, pid, cache_size=64, ml_type="unsupported_model")

    def test_cascade_delete_integrity(self):
        """Referential integrity: deleting a BENCHMARK_RUN cascades to child tables."""
        self.db.upsert_page(1, "t", "data", 8192)
        wid = self.db.insert_workload("random", 10, 10)
        pid = self.db.upsert_policy("lru_k")
        run_id = self.db.start_run(wid, pid, 16)

        self.db.bulk_insert_events([(run_id, 1, "read", 1, 0)])
        self.db.snapshot_frames(run_id, [{"page_id": 1, "is_dirty": 0, "pin_count": 0, "hotness": 0.5}])
        self.db.insert_metrics(run_id, {"total_requests": 1, "total_hits": 1, "total_misses": 0})
        self.db.finish_run(run_id, 10.0)

        # Verify child records exist
        assert self.db._conn.execute("SELECT COUNT(*) FROM ACCESS_EVENT WHERE run_id=?", (run_id,)).fetchone()[0] == 1
        assert self.db._conn.execute("SELECT COUNT(*) FROM CACHE_FRAME WHERE run_id=?", (run_id,)).fetchone()[0] == 1
        assert self.db._conn.execute("SELECT COUNT(*) FROM METRIC_SUMMARY WHERE run_id=?", (run_id,)).fetchone()[0] == 1

        # Delete parent BENCHMARK_RUN
        with self.db._tx():
            self.db._conn.execute("DELETE FROM BENCHMARK_RUN WHERE run_id=?", (run_id,))

        # Verify CASCADE cleaned up all child records
        assert self.db._conn.execute("SELECT COUNT(*) FROM ACCESS_EVENT WHERE run_id=?", (run_id,)).fetchone()[0] == 0
        assert self.db._conn.execute("SELECT COUNT(*) FROM CACHE_FRAME WHERE run_id=?", (run_id,)).fetchone()[0] == 0
        assert self.db._conn.execute("SELECT COUNT(*) FROM METRIC_SUMMARY WHERE run_id=?", (run_id,)).fetchone()[0] == 0


