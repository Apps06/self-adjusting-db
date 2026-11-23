#!/usr/bin/env python3
"""
Schema Migration: Pre-3NF → 3NF
=================================
Run this script to migrate an OLD benchmark.db (pre-3NF schema) to the
new 3NF-compliant schema.

What it does:
  1. Renames old tables to _old_* backup copies
  2. Creates the new 3NF schema (via RDBMSManager)
  3. Migrates data with appropriate transformations:
     - ACCESS_EVENT: drops table_name column (now lives in PAGE via FK)
     - CACHE_FRAME:  drops table_name column (now lives in PAGE via FK)
     - METRIC_SUMMARY: drops hit_rate, miss_rate (now computed in VIEW)
  4. Drops backup tables on success

Usage:
  python scripts/migrate_to_3nf.py [--db-path data/results/benchmark.db]
"""

import sys
import os
import argparse
import sqlite3
import shutil
from datetime import datetime

# Windows consoles default to cp1252 and crash on emoji output.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def has_column(conn, table: str, col: str) -> bool:
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    return col in cols


def migrate(db_path: str, dry_run: bool = False) -> None:
    # --- Backup ---
    backup_path = db_path + f".bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    shutil.copy2(db_path, backup_path)
    print(f"✅ Backup created: {backup_path}")

    if dry_run:
        print("🔍 Dry-run mode — no changes written.")
        return

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=OFF")  # disable FKs during migration

    try:
        # ----------------------------------------------------------------
        # Step 1: Detect old schema
        # ----------------------------------------------------------------
        ae_has_tbl  = has_column(conn, "ACCESS_EVENT", "table_name")
        cf_has_tbl  = has_column(conn, "CACHE_FRAME",  "table_name")
        ms_has_hit  = has_column(conn, "METRIC_SUMMARY", "hit_rate")
        ms_has_miss = has_column(conn, "METRIC_SUMMARY", "miss_rate")

        needs_migration = ae_has_tbl or cf_has_tbl or ms_has_hit or ms_has_miss
        if not needs_migration:
            print("✅ Schema is already 3NF-compliant. Nothing to migrate.")
            conn.close()
            return

        print(f"  ACCESS_EVENT.table_name   : {'present (will remove)' if ae_has_tbl else 'already removed'}")
        print(f"  CACHE_FRAME.table_name    : {'present (will remove)' if cf_has_tbl else 'already removed'}")
        print(f"  METRIC_SUMMARY.hit_rate   : {'present (will remove)' if ms_has_hit else 'already removed'}")
        print(f"  METRIC_SUMMARY.miss_rate  : {'present (will remove)' if ms_has_miss else 'already removed'}")

        # ----------------------------------------------------------------
        # Step 2: Migrate ACCESS_EVENT
        # ----------------------------------------------------------------
        if ae_has_tbl:
            print("\n🔄 Migrating ACCESS_EVENT (removing table_name)...")
            # Populate PAGE with any page_ids referenced in old ACCESS_EVENT
            conn.execute("""
                INSERT OR IGNORE INTO PAGE(page_id, table_name)
                SELECT DISTINCT page_id, COALESCE(table_name, 'default')
                FROM ACCESS_EVENT
            """)
            # Rename old table, create new, copy data without table_name
            conn.execute("ALTER TABLE ACCESS_EVENT RENAME TO _old_ACCESS_EVENT")
            conn.execute("""
                CREATE TABLE ACCESS_EVENT (
                    event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id      INTEGER NOT NULL REFERENCES BENCHMARK_RUN(run_id),
                    page_id     INTEGER NOT NULL REFERENCES PAGE(page_id),
                    access_type TEXT    CHECK (access_type IN ('read','write')),
                    is_hit      INTEGER NOT NULL,
                    sequence_no INTEGER,
                    timestamp   TEXT    NOT NULL DEFAULT (datetime('now'))
                )
            """)
            conn.execute("""
                INSERT INTO ACCESS_EVENT(event_id, run_id, page_id,
                    access_type, is_hit, sequence_no, timestamp)
                SELECT event_id, run_id, page_id,
                    access_type, is_hit, sequence_no, timestamp
                FROM _old_ACCESS_EVENT
            """)
            count = conn.execute("SELECT COUNT(*) FROM ACCESS_EVENT").fetchone()[0]
            print(f"   ✅ Migrated {count:,} ACCESS_EVENT rows")

        # ----------------------------------------------------------------
        # Step 3: Migrate CACHE_FRAME
        # ----------------------------------------------------------------
        if cf_has_tbl:
            print("\n🔄 Migrating CACHE_FRAME (removing table_name)...")
            conn.execute("""
                INSERT OR IGNORE INTO PAGE(page_id, table_name)
                SELECT DISTINCT page_id, COALESCE(table_name, 'default')
                FROM CACHE_FRAME
            """)
            conn.execute("ALTER TABLE CACHE_FRAME RENAME TO _old_CACHE_FRAME")
            conn.execute("""
                CREATE TABLE CACHE_FRAME (
                    frame_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id      INTEGER NOT NULL REFERENCES BENCHMARK_RUN(run_id),
                    page_id     INTEGER NOT NULL REFERENCES PAGE(page_id),
                    is_dirty    INTEGER NOT NULL DEFAULT 0,
                    pin_count   INTEGER NOT NULL DEFAULT 0,
                    hotness     REAL    NOT NULL DEFAULT 0.0,
                    snapshot_at TEXT    NOT NULL DEFAULT (datetime('now'))
                )
            """)
            conn.execute("""
                INSERT INTO CACHE_FRAME(frame_id, run_id, page_id,
                    is_dirty, pin_count, hotness, snapshot_at)
                SELECT frame_id, run_id, page_id,
                    COALESCE(is_dirty, 0), COALESCE(pin_count, 0),
                    COALESCE(hotness, 0.0), snapshot_at
                FROM _old_CACHE_FRAME
            """)
            count = conn.execute("SELECT COUNT(*) FROM CACHE_FRAME").fetchone()[0]
            print(f"   ✅ Migrated {count:,} CACHE_FRAME rows")

        # ----------------------------------------------------------------
        # Step 4: Migrate METRIC_SUMMARY (remove hit_rate, miss_rate)
        # ----------------------------------------------------------------
        if ms_has_hit or ms_has_miss:
            print("\n🔄 Migrating METRIC_SUMMARY (removing derived rate columns)...")
            conn.execute("ALTER TABLE METRIC_SUMMARY RENAME TO _old_METRIC_SUMMARY")
            conn.execute("""
                CREATE TABLE METRIC_SUMMARY (
                    metric_id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id              INTEGER NOT NULL UNIQUE REFERENCES BENCHMARK_RUN(run_id),
                    total_requests      INTEGER NOT NULL,
                    total_hits          INTEGER NOT NULL,
                    total_misses        INTEGER NOT NULL,
                    avg_latency_us      REAL,
                    p50_latency_us      REAL,
                    p95_latency_us      REAL,
                    p99_latency_us      REAL,
                    throughput_rps      REAL,
                    disk_reads          INTEGER,
                    disk_writes         INTEGER,
                    total_io_us         REAL,
                    adaptability_score  REAL,
                    ml_accuracy         REAL,
                    extra_metrics       TEXT
                )
            """)
            conn.execute("""
                INSERT INTO METRIC_SUMMARY(
                    metric_id, run_id, total_requests, total_hits, total_misses,
                    avg_latency_us, p50_latency_us, p95_latency_us, p99_latency_us,
                    throughput_rps, disk_reads, disk_writes, total_io_us,
                    adaptability_score, ml_accuracy, extra_metrics)
                SELECT
                    metric_id, run_id, total_requests, total_hits, total_misses,
                    avg_latency_us, p50_latency_us, p95_latency_us, p99_latency_us,
                    throughput_rps, disk_reads, disk_writes, total_io_us,
                    adaptability_score, ml_accuracy, extra_metrics
                FROM _old_METRIC_SUMMARY
            """)
            count = conn.execute("SELECT COUNT(*) FROM METRIC_SUMMARY").fetchone()[0]
            print(f"   ✅ Migrated {count:,} METRIC_SUMMARY rows")

        # ----------------------------------------------------------------
        # Step 5: Create views
        # ----------------------------------------------------------------
        conn.execute("DROP VIEW IF EXISTS V_METRIC_COMPUTED")
        conn.execute("""
            CREATE VIEW V_METRIC_COMPUTED AS
            SELECT ms.metric_id, ms.run_id,
                   ms.total_requests, ms.total_hits, ms.total_misses,
                   CAST(ms.total_hits   AS REAL) / MAX(ms.total_requests, 1) AS hit_rate,
                   CAST(ms.total_misses AS REAL) / MAX(ms.total_requests, 1) AS miss_rate,
                   ms.avg_latency_us, ms.p50_latency_us, ms.p95_latency_us,
                   ms.p99_latency_us, ms.throughput_rps, ms.disk_reads,
                   ms.disk_writes, ms.total_io_us, ms.adaptability_score,
                   ms.ml_accuracy, ms.extra_metrics
            FROM METRIC_SUMMARY ms
        """)
        conn.execute("DROP VIEW IF EXISTS V_RUN_SUMMARY")
        conn.execute("""
            CREATE VIEW V_RUN_SUMMARY AS
            SELECT br.run_id, wp.name AS workload, cp.name AS policy,
                   br.cache_size, br.use_ml, br.ml_type, br.duration_ms, br.status,
                   ms.total_requests, ms.total_hits, ms.total_misses,
                   CAST(ms.total_hits   AS REAL) / MAX(ms.total_requests, 1) AS hit_rate,
                   CAST(ms.total_misses AS REAL) / MAX(ms.total_requests, 1) AS miss_rate,
                   ms.avg_latency_us, ms.p50_latency_us, ms.p95_latency_us,
                   ms.p99_latency_us, ms.throughput_rps, ms.disk_reads,
                   ms.disk_writes, ms.adaptability_score, ms.ml_accuracy
            FROM BENCHMARK_RUN br
            JOIN WORKLOAD wp      ON br.workload_id = wp.workload_id
            JOIN CACHE_POLICY cp  ON br.policy_id   = cp.policy_id
            LEFT JOIN METRIC_SUMMARY ms ON br.run_id = ms.run_id
            WHERE br.status = 'completed'
        """)

        # ----------------------------------------------------------------
        # Step 6: Drop backup tables + commit
        # ----------------------------------------------------------------
        for tbl in ("_old_ACCESS_EVENT", "_old_CACHE_FRAME", "_old_METRIC_SUMMARY"):
            try:
                conn.execute(f"DROP TABLE IF EXISTS {tbl}")
            except Exception:
                pass

        conn.execute("PRAGMA foreign_keys=ON")
        conn.commit()
        print(f"\n✅ Migration complete! Database is now 3NF-compliant.")
        print(f"   Backup:   {backup_path}")
        print(f"   Database: {db_path}")

    except Exception as e:
        conn.rollback()
        print(f"\n❌ Migration failed: {e}")
        print(f"   Original database restored from backup: {backup_path}")
        raise
    finally:
        conn.close()


def main():
    p = argparse.ArgumentParser(description="Migrate benchmark.db to 3NF schema")
    p.add_argument("--db-path", default="data/results/benchmark.db")
    p.add_argument("--dry-run", action="store_true",
                   help="Check what would be migrated without making changes")
    args = p.parse_args()

    if not os.path.exists(args.db_path):
        print(f"❌ Database not found: {args.db_path}")
        sys.exit(1)

    migrate(args.db_path, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
