"""
RDBMS Manager (SQLite) — 3NF-Compliant Schema
===============================================
Implements the full relational schema in Third Normal Form (3NF):

  3NF Rules Enforced:
  -------------------
  1NF: All attributes are atomic; every table has a single-column primary key.
  2NF: No partial functional dependencies (all PKs are single-column, so 2NF
       is trivially satisfied).
  3NF: No transitive functional dependencies:
       • ACCESS_EVENT: 'table_name' removed — it was transitively dependent via
         page_id → PAGE.table_name. Now uses FOREIGN KEY page_id → PAGE(page_id).
       • CACHE_FRAME: same fix as ACCESS_EVENT.
       • METRIC_SUMMARY: derived attributes 'hit_rate' and 'miss_rate' removed.
         They are deterministically computed from total_hits / total_requests and
         total_misses / total_requests respectively. A VIEW (V_METRIC_COMPUTED)
         exposes them on demand without storing redundant data.

  Entities:
  ---------
  PAGE          – page metadata (the base relation for all page references)
  WORKLOAD      – workload configurations
  CACHE_POLICY  – caching strategies being evaluated
  BENCHMARK_RUN – experiment runs (links workload + policy)
  ACCESS_EVENT  – sampled page accesses with hit/miss (FK → PAGE, BENCHMARK_RUN)
  CACHE_FRAME   – buffer pool frame snapshots (FK → PAGE, BENCHMARK_RUN)
  METRIC_SUMMARY– raw aggregated counts + latency (derived rates in a VIEW)

  Views (derived / computed attributes):
  ---------------------------------------
  V_METRIC_COMPUTED – hit_rate, miss_rate computed from stored raw counts
  V_RUN_SUMMARY     – full join: BENCHMARK_RUN + WORKLOAD + CACHE_POLICY + metrics

Uses Python's built-in sqlite3 — no external DB server required.
"""

import sqlite3
import os
import json
from typing import Any, Dict, List, Optional, Tuple
from contextlib import contextmanager


# ============================================================
# 3NF-COMPLIANT SCHEMA DDL
# ============================================================

SCHEMA_SQL = """
-- ---------------------------------------------------------------
-- PAGE: Metadata for each database page (master dimension table)
-- PK: page_id (single attribute → automatically in 2NF & 3NF)
-- FDs: page_id → table_name, page_type, size_bytes, created_at
-- ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS PAGE (
    page_id     INTEGER PRIMARY KEY CHECK (page_id >= 0),
    table_name  TEXT    NOT NULL DEFAULT 'default',
    page_type   TEXT    NOT NULL DEFAULT 'data'
                        CHECK (page_type IN ('data','index','overflow','free')),
    size_bytes  INTEGER NOT NULL DEFAULT 8192 CHECK (size_bytes > 0),
    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- ---------------------------------------------------------------
-- WORKLOAD: Workload configuration (dimension table)
-- PK: workload_id
-- FDs: workload_id → {all attributes}  — no transitive deps
-- ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS WORKLOAD (
    workload_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT    NOT NULL,
    n_pages         INTEGER NOT NULL CHECK (n_pages > 0),
    n_requests      INTEGER NOT NULL CHECK (n_requests > 0),
    alpha           REAL    DEFAULT 1.1 CHECK (alpha > 0),
    hot_fraction    REAL    DEFAULT 0.1 CHECK (hot_fraction >= 0.0 AND hot_fraction <= 1.0),
    hot_access_prob REAL    DEFAULT 0.9 CHECK (hot_access_prob >= 0.0 AND hot_access_prob <= 1.0),
    n_phases        INTEGER DEFAULT 5 CHECK (n_phases >= 1),
    seed            INTEGER DEFAULT 42,
    description     TEXT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- ---------------------------------------------------------------
-- CACHE_POLICY: Caching strategies (dimension table)
-- PK: policy_id  |  AK: name (UNIQUE)
-- FDs: policy_id → name, description, parameters
-- ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS CACHE_POLICY (
    policy_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE CHECK (length(name) > 0),
    description TEXT,
    parameters  TEXT    -- JSON text: {"k": 2}  (atomic scalar TEXT column)
);

-- ---------------------------------------------------------------
-- BENCHMARK_RUN: Experiment run (fact / bridge table)
-- PK: run_id
-- FDs: run_id → workload_id (FK), policy_id (FK), cache_size,
--               use_ml, ml_type, start_time, end_time, duration_ms, status
-- No transitive deps: workload_id and policy_id are FKs, not descriptive attrs
-- ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS BENCHMARK_RUN (
    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    workload_id     INTEGER NOT NULL REFERENCES WORKLOAD(workload_id) ON DELETE CASCADE,
    policy_id       INTEGER NOT NULL REFERENCES CACHE_POLICY(policy_id) ON DELETE RESTRICT,
    cache_size      INTEGER NOT NULL CHECK (cache_size > 0),
    use_ml          INTEGER NOT NULL DEFAULT 0 CHECK (use_ml IN (0, 1)),
    ml_type         TEXT    DEFAULT NULL CHECK (ml_type IS NULL OR ml_type IN ('online','rf')),
    start_time      TEXT    NOT NULL DEFAULT (datetime('now')),
    end_time        TEXT,
    duration_ms     REAL,
    status          TEXT    NOT NULL DEFAULT 'running'
                            CHECK (status IN ('running','completed','failed'))
);

-- ---------------------------------------------------------------
-- ACCESS_EVENT: Sampled page accesses with hit/miss information
-- PK: event_id
-- FDs: event_id → run_id (FK), page_id (FK), access_type, is_hit, sequence_no
--
-- 3NF FIX: 'table_name' REMOVED.
--   Previously: event_id → page_id → table_name  (transitive dep via PAGE)
--   Now:        table_name is retrieved by joining PAGE on page_id.
--   Query:  SELECT ae.*, p.table_name FROM ACCESS_EVENT ae
--           JOIN PAGE p ON ae.page_id = p.page_id
-- ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ACCESS_EVENT (
    event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL REFERENCES BENCHMARK_RUN(run_id) ON DELETE CASCADE,
    page_id     INTEGER NOT NULL REFERENCES PAGE(page_id),
    access_type TEXT    CHECK (access_type IN ('read','write')),
    is_hit      INTEGER NOT NULL CHECK (is_hit IN (0, 1)),  -- 1 = cache hit, 0 = cache miss
    sequence_no INTEGER CHECK (sequence_no IS NULL OR sequence_no >= 0),
    timestamp   TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- ---------------------------------------------------------------
-- CACHE_FRAME: Buffer pool frame snapshots at a point in time
-- PK: frame_id
-- FDs: frame_id → run_id (FK), page_id (FK), is_dirty, pin_count,
--                hotness, snapshot_at
--
-- 3NF FIX: 'table_name' REMOVED.
--   Previously: frame_id → page_id → table_name  (transitive dep via PAGE)
--   Now:        table_name is retrieved by joining PAGE on page_id.
--   Query:  SELECT cf.*, p.table_name FROM CACHE_FRAME cf
--           JOIN PAGE p ON cf.page_id = p.page_id
-- ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS CACHE_FRAME (
    frame_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL REFERENCES BENCHMARK_RUN(run_id) ON DELETE CASCADE,
    page_id     INTEGER NOT NULL REFERENCES PAGE(page_id),
    is_dirty    INTEGER NOT NULL DEFAULT 0 CHECK (is_dirty IN (0, 1)),
    pin_count   INTEGER NOT NULL DEFAULT 0 CHECK (pin_count >= 0),
    hotness     REAL    NOT NULL DEFAULT 0.0 CHECK (hotness >= 0.0 AND hotness <= 1.0),
    snapshot_at TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- ---------------------------------------------------------------
-- METRIC_SUMMARY: Raw aggregated performance counts per benchmark run
-- PK: metric_id  |  UK: run_id
-- FDs: metric_id → run_id (FK), total_requests, total_hits, total_misses,
--                 avg_latency_us, p50_latency_us, p95_latency_us,
--                 p99_latency_us, throughput_rps, disk_reads, disk_writes,
--                 total_io_us, adaptability_score, ml_accuracy, extra_metrics
--
-- 3NF FIX: 'hit_rate' and 'miss_rate' REMOVED.
--   Previously stored: hit_rate = total_hits / total_requests (derived/transitive)
--                      miss_rate = total_misses / total_requests (derived/transitive)
--   Both are deterministic functions of stored raw counts → violate 3NF.
--   They are now computed on demand by the view V_METRIC_COMPUTED below.
-- ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS METRIC_SUMMARY (
    metric_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              INTEGER NOT NULL UNIQUE REFERENCES BENCHMARK_RUN(run_id) ON DELETE CASCADE,
    total_requests      INTEGER NOT NULL CHECK (total_requests >= 0),
    total_hits          INTEGER NOT NULL CHECK (total_hits >= 0),
    total_misses        INTEGER NOT NULL CHECK (total_misses >= 0),
    avg_latency_us      REAL,
    p50_latency_us      REAL,
    p95_latency_us      REAL,
    p99_latency_us      REAL,
    throughput_rps      REAL,
    disk_reads          INTEGER,
    disk_writes         INTEGER,
    total_io_us         REAL,
    adaptability_score  REAL,   -- hit rate on second half of changing_hotspot trace
    ml_accuracy         REAL,
    extra_metrics       TEXT    -- JSON text for policy-specific diagnostics
);

-- ---------------------------------------------------------------
-- INDEXES for query performance
-- ---------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_access_event_run    ON ACCESS_EVENT(run_id);
CREATE INDEX IF NOT EXISTS idx_access_event_page   ON ACCESS_EVENT(page_id);
CREATE INDEX IF NOT EXISTS idx_cache_frame_run     ON CACHE_FRAME(run_id);
CREATE INDEX IF NOT EXISTS idx_cache_frame_page    ON CACHE_FRAME(page_id);
CREATE INDEX IF NOT EXISTS idx_benchmark_run_wl    ON BENCHMARK_RUN(workload_id);
CREATE INDEX IF NOT EXISTS idx_benchmark_run_pol   ON BENCHMARK_RUN(policy_id);

-- ---------------------------------------------------------------
-- VIEW: V_METRIC_COMPUTED
-- Exposes derived attributes (hit_rate, miss_rate) that are
-- deterministic functions of raw counts stored in METRIC_SUMMARY.
-- Keeping them in a VIEW instead of base tables satisfies 3NF.
-- ---------------------------------------------------------------
CREATE VIEW IF NOT EXISTS V_METRIC_COMPUTED AS
SELECT
    ms.metric_id,
    ms.run_id,
    ms.total_requests,
    ms.total_hits,
    ms.total_misses,
    -- Derived: computed on query, NOT stored (3NF compliant)
    CAST(ms.total_hits   AS REAL) / MAX(ms.total_requests, 1) AS hit_rate,
    CAST(ms.total_misses AS REAL) / MAX(ms.total_requests, 1) AS miss_rate,
    ms.avg_latency_us,
    ms.p50_latency_us,
    ms.p95_latency_us,
    ms.p99_latency_us,
    ms.throughput_rps,
    ms.disk_reads,
    ms.disk_writes,
    ms.total_io_us,
    ms.adaptability_score,
    ms.ml_accuracy,
    ms.extra_metrics
FROM METRIC_SUMMARY ms;

-- ---------------------------------------------------------------
-- VIEW: V_RUN_SUMMARY
-- Full denormalized reporting view joining all dimension tables.
-- Denormalization is acceptable in VIEWS (not base tables) for
-- analytical queries and reporting without violating 3NF in the
-- underlying base table schema.
-- ---------------------------------------------------------------
CREATE VIEW IF NOT EXISTS V_RUN_SUMMARY AS
SELECT
    br.run_id,
    wp.name            AS workload,
    wp.n_pages,
    wp.n_requests      AS workload_requests,
    cp.name            AS policy,
    cp.parameters      AS policy_parameters,
    br.cache_size,
    br.use_ml,
    br.ml_type,
    br.duration_ms,
    br.status,
    ms.total_requests,
    ms.total_hits,
    ms.total_misses,
    -- Derived attributes exposed in view only
    CAST(ms.total_hits   AS REAL) / MAX(ms.total_requests, 1) AS hit_rate,
    CAST(ms.total_misses AS REAL) / MAX(ms.total_requests, 1) AS miss_rate,
    ms.avg_latency_us,
    ms.p50_latency_us,
    ms.p95_latency_us,
    ms.p99_latency_us,
    ms.throughput_rps,
    ms.disk_reads,
    ms.disk_writes,
    ms.adaptability_score,
    ms.ml_accuracy
FROM BENCHMARK_RUN br
JOIN WORKLOAD    wp ON br.workload_id = wp.workload_id
JOIN CACHE_POLICY cp ON br.policy_id  = cp.policy_id
LEFT JOIN METRIC_SUMMARY ms ON br.run_id = ms.run_id
WHERE br.status = 'completed';
"""


# ============================================================
# ORM — Python interface to the 3NF schema
# ============================================================

class RDBMSManager:
    """
    SQLite-based RDBMS for benchmark experiment storage.
    Schema is in Third Normal Form (3NF) — see SCHEMA_SQL docstrings.
    """

    VALID_PAGE_TYPES = {"data", "index", "overflow", "free"}
    VALID_STATUSES = {"running", "completed", "failed"}
    VALID_ML_TYPES = {None, "online", "rf"}
    VALID_ACCESS_TYPES = {"read", "write"}

    def __init__(self, db_path: str = "data/results/benchmark.db"):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    @contextmanager
    def _tx(self):
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # ------------------------------------------------------------------
    # PAGE
    # ------------------------------------------------------------------

    def upsert_page(self, page_id: int, table_name: str = "default",
                    page_type: str = "data", size_bytes: int = 8192) -> None:
        """Insert a page record if it doesn't already exist with validation."""
        if not isinstance(page_id, int) or page_id < 0:
            raise ValueError(f"Invalid page_id: {page_id} (must be non-negative integer)")
        if page_type not in self.VALID_PAGE_TYPES:
            raise ValueError(f"Invalid page_type: {page_type} (must be one of {self.VALID_PAGE_TYPES})")
        if not isinstance(size_bytes, int) or size_bytes <= 0:
            raise ValueError(f"Invalid size_bytes: {size_bytes} (must be positive integer)")

        with self._tx():
            self._conn.execute(
                "INSERT OR IGNORE INTO PAGE(page_id, table_name, page_type, size_bytes) "
                "VALUES (?,?,?,?)",
                (page_id, str(table_name), page_type, size_bytes)
            )

    def bulk_upsert_pages(self, pages: List[Tuple]) -> None:
        """Batch upsert pages. pages: list of (page_id, table_name, page_type, size_bytes)."""
        valid_pages = []
        for p in pages:
            pid = p[0]
            tbl = str(p[1]) if len(p) > 1 else "default"
            ptype = p[2] if len(p) > 2 else "data"
            sz = p[3] if len(p) > 3 else 8192
            if not isinstance(pid, int) or pid < 0:
                raise ValueError(f"Invalid page_id in batch: {pid}")
            if ptype not in self.VALID_PAGE_TYPES:
                raise ValueError(f"Invalid page_type in batch: {ptype}")
            if not isinstance(sz, int) or sz <= 0:
                raise ValueError(f"Invalid size_bytes in batch: {sz}")
            valid_pages.append((pid, tbl, ptype, sz))

        with self._tx():
            self._conn.executemany(
                "INSERT OR IGNORE INTO PAGE(page_id, table_name, page_type, size_bytes) "
                "VALUES (?,?,?,?)",
                valid_pages
            )

    # ------------------------------------------------------------------
    # WORKLOAD
    # ------------------------------------------------------------------

    def insert_workload(self, name: str, n_pages: int, n_requests: int,
                        **kwargs) -> int:
        if not name or not isinstance(name, str):
            raise ValueError("Workload name must be a non-empty string")
        if not isinstance(n_pages, int) or n_pages <= 0:
            raise ValueError(f"n_pages must be positive integer, got {n_pages}")
        if not isinstance(n_requests, int) or n_requests <= 0:
            raise ValueError(f"n_requests must be positive integer, got {n_requests}")

        with self._tx():
            cur = self._conn.execute(
                "INSERT INTO WORKLOAD(name, n_pages, n_requests, alpha, "
                "hot_fraction, hot_access_prob, n_phases, seed, description) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (name, n_pages, n_requests,
                 float(kwargs.get("alpha", 1.1)),
                 float(kwargs.get("hot_fraction", 0.1)),
                 float(kwargs.get("hot_access_prob", 0.9)),
                 int(kwargs.get("n_phases", 5)),
                 int(kwargs.get("seed", 42)),
                 str(kwargs.get("description", "")))
            )
            return cur.lastrowid

    # ------------------------------------------------------------------
    # CACHE_POLICY
    # ------------------------------------------------------------------

    def upsert_policy(self, name: str, description: str = "",
                       parameters: Dict = None) -> int:
        if not name or not isinstance(name, str):
            raise ValueError("Policy name must be a non-empty string")
        params_json = json.dumps(parameters or {})
        with self._tx():
            self._conn.execute(
                "INSERT OR IGNORE INTO CACHE_POLICY(name, description, parameters) "
                "VALUES (?,?,?)",
                (name, str(description), params_json)
            )
        row = self._conn.execute(
            "SELECT policy_id FROM CACHE_POLICY WHERE name=?", (name,)
        ).fetchone()
        return row["policy_id"]

    # ------------------------------------------------------------------
    # BENCHMARK_RUN
    # ------------------------------------------------------------------

    def start_run(self, workload_id: int, policy_id: int, cache_size: int,
                  use_ml: bool = False, ml_type: str = None) -> int:
        if not isinstance(workload_id, int) or workload_id <= 0:
            raise ValueError(f"Invalid workload_id: {workload_id}")
        if not isinstance(policy_id, int) or policy_id <= 0:
            raise ValueError(f"Invalid policy_id: {policy_id}")
        if not isinstance(cache_size, int) or cache_size <= 0:
            raise ValueError(f"Invalid cache_size: {cache_size}")
        if ml_type not in self.VALID_ML_TYPES:
            raise ValueError(f"Invalid ml_type: {ml_type}")

        with self._tx():
            cur = self._conn.execute(
                "INSERT INTO BENCHMARK_RUN(workload_id, policy_id, cache_size, "
                "use_ml, ml_type) VALUES (?,?,?,?,?)",
                (workload_id, policy_id, cache_size, int(use_ml), ml_type)
            )
            return cur.lastrowid

    def finish_run(self, run_id: int, duration_ms: float,
                   status: str = "completed") -> None:
        if not isinstance(run_id, int) or run_id <= 0:
            raise ValueError(f"Invalid run_id: {run_id}")
        if status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}")

        with self._tx():
            self._conn.execute(
                "UPDATE BENCHMARK_RUN SET end_time=datetime('now'), "
                "duration_ms=?, status=? WHERE run_id=?",
                (float(duration_ms), status, run_id)
            )

    # ------------------------------------------------------------------
    # ACCESS_EVENT  (3NF: no table_name — join PAGE for it)
    # ------------------------------------------------------------------

    def bulk_insert_events(self, events: List[Tuple]) -> None:
        """
        Batch-insert sampled access events with validation.

        events: list of (run_id, page_id, access_type, is_hit, seq_no)

        3NF Note: table_name is NOT stored here. It lives only in PAGE.
        Use get_run_events_with_page() for a joined view.
        """
        valid_events = []
        for e in events:
            rid, pid, atype, is_hit = e[0], e[1], e[2], e[3]
            seq = e[4] if len(e) > 4 else None
            if not isinstance(rid, int) or rid <= 0:
                raise ValueError(f"Invalid run_id in event: {rid}")
            if not isinstance(pid, int) or pid < 0:
                raise ValueError(f"Invalid page_id in event: {pid}")
            if atype not in self.VALID_ACCESS_TYPES:
                raise ValueError(f"Invalid access_type in event: {atype}")
            valid_events.append((rid, pid, atype, 1 if is_hit else 0, seq))

        with self._tx():
            self._conn.executemany(
                "INSERT INTO ACCESS_EVENT(run_id, page_id, "
                "access_type, is_hit, sequence_no) VALUES (?,?,?,?,?)",
                valid_events
            )

    def get_run_events(self, run_id: int) -> List[Dict]:
        """Return raw access events for a run (no join)."""
        rows = self._conn.execute(
            "SELECT * FROM ACCESS_EVENT WHERE run_id=? ORDER BY sequence_no",
            (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_run_events_with_page(self, run_id: int) -> List[Dict]:
        """Return access events joined with PAGE to retrieve table_name (3NF query)."""
        rows = self._conn.execute("""
            SELECT ae.event_id, ae.run_id, ae.page_id, ae.access_type,
                   ae.is_hit, ae.sequence_no, ae.timestamp,
                   p.table_name, p.page_type
            FROM ACCESS_EVENT ae
            JOIN PAGE p ON ae.page_id = p.page_id
            WHERE ae.run_id = ?
            ORDER BY ae.sequence_no
        """, (run_id,)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # CACHE_FRAME  (3NF: no table_name — join PAGE for it)
    # ------------------------------------------------------------------

    def snapshot_frames(self, run_id: int, frames: List[Dict]) -> None:
        """
        Snapshot the current buffer pool frame state.

        frames: list of {page_id, is_dirty, pin_count, hotness}

        3NF Note: table_name is NOT stored. PAGE(page_id) holds it.
        """
        # Ensure all page_ids exist in PAGE first (FK constraint)
        page_rows = [(f["page_id"], "unknown", "data", 8192) for f in frames]
        self.bulk_upsert_pages(page_rows)

        rows = [
            (run_id, f["page_id"],
             int(f.get("is_dirty", 0)),
             f.get("pin_count", 0),
             f.get("hotness", 0.0))
            for f in frames
        ]
        with self._tx():
            self._conn.executemany(
                "INSERT INTO CACHE_FRAME(run_id, page_id, "
                "is_dirty, pin_count, hotness) VALUES (?,?,?,?,?)",
                rows
            )

    def get_frames_with_page(self, run_id: int) -> List[Dict]:
        """Return frame snapshot joined with PAGE for table_name (3NF query)."""
        rows = self._conn.execute("""
            SELECT cf.frame_id, cf.run_id, cf.page_id, cf.is_dirty,
                   cf.pin_count, cf.hotness, cf.snapshot_at,
                   p.table_name, p.page_type
            FROM CACHE_FRAME cf
            JOIN PAGE p ON cf.page_id = p.page_id
            WHERE cf.run_id = ?
            ORDER BY cf.hotness DESC
        """, (run_id,)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # METRIC_SUMMARY  (3NF: raw counts only; derived rates via VIEW)
    # ------------------------------------------------------------------

    def insert_metrics(self, run_id: int, metrics: Dict) -> None:
        """
        Insert raw metric counts with domain validation.

        3NF Note: hit_rate and miss_rate are NOT stored — they are derived
        from total_hits / total_requests and total_misses / total_requests.
        Query V_METRIC_COMPUTED or V_RUN_SUMMARY to get the computed rates.
        """
        if not isinstance(run_id, int) or run_id <= 0:
            raise ValueError(f"Invalid run_id: {run_id}")
        reqs = int(metrics.get("total_requests", 0))
        hits = int(metrics.get("total_hits", 0))
        misses = int(metrics.get("total_misses", 0))
        if reqs < 0 or hits < 0 or misses < 0:
            raise ValueError(f"Metrics counts must be non-negative: reqs={reqs}, hits={hits}, misses={misses}")

        with self._tx():
            self._conn.execute(
                "INSERT OR REPLACE INTO METRIC_SUMMARY("
                "run_id, total_requests, total_hits, total_misses, "
                "avg_latency_us, p50_latency_us, "
                "p95_latency_us, p99_latency_us, throughput_rps, "
                "disk_reads, disk_writes, total_io_us, adaptability_score, "
                "ml_accuracy, extra_metrics) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id,
                 reqs,
                 hits,
                 misses,
                 metrics.get("avg_latency_us"),
                 metrics.get("p50_latency_us"),
                 metrics.get("p95_latency_us"),
                 metrics.get("p99_latency_us"),
                 metrics.get("throughput_rps"),
                 metrics.get("disk_reads"),
                 metrics.get("disk_writes"),
                 metrics.get("total_io_us"),
                 metrics.get("adaptability_score"),
                 metrics.get("ml_accuracy"),
                 json.dumps(metrics.get("extra", {})))
            )

    # ------------------------------------------------------------------
    # Query helpers — use 3NF-compliant VIEW: V_RUN_SUMMARY
    # ------------------------------------------------------------------

    def get_all_metrics(self) -> List[Dict]:
        """
        Return all completed run metrics via the V_RUN_SUMMARY view.
        hit_rate and miss_rate are computed by the view from raw counts.
        """
        rows = self._conn.execute(
            "SELECT * FROM V_RUN_SUMMARY ORDER BY run_id"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_metric_computed(self, run_id: int) -> Optional[Dict]:
        """Return computed metrics for a single run via V_METRIC_COMPUTED."""
        row = self._conn.execute(
            "SELECT * FROM V_METRIC_COMPUTED WHERE run_id=?", (run_id,)
        ).fetchone()
        return dict(row) if row else None

    def close(self):
        self._conn.close()
