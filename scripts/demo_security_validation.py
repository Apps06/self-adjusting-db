#!/usr/bin/env python3
"""
Live Demo: Security & Validation
================================
Runs a self-contained, repeatable demonstration of the project's
database security and data-validation mechanisms.

Usage:
    python scripts/demo_security_validation.py
    python scripts/demo_security_validation.py --db-path data/results/demo.db

Sections:
    1. Schema integrity (tables, views, 3NF columns)
    2. Database-level constraint validation (CHECK / NOT NULL / UNIQUE / FK / PK)
    3. SQL-injection resistance (parameterized queries)
    4. Transaction atomicity / rollback
    5. Derived-value integrity via views (no redundant storage)
    6. Application-level input validation
    7. Access control (read-only connection, FK enforcement, WAL)
    8. Known limitations (stated honestly, not exploited)

The demo writes only to its own DB file (deleted and recreated on start).
"""

import argparse
import json
import os
import sqlite3
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.db.rdbms import RDBMSManager
from src.cache.zip_zip_tree import ZipZipTreeCache
from src.workload.generator import WorkloadGenerator
from src.workload.trace_loader import TraceLoader

PASS = "[PASS]"
BLOCKED = "[BLOCKED]"
INFO = "       "
PAUSE = False


def pause():
    global PAUSE
    if PAUSE:
        try:
            input("\n  [press Enter for next section] ")
        except EOFError:
            PAUSE = False


def section(n, title):
    print("\n" + "=" * 72)
    print(f"  {n}. {title}")
    print("=" * 72)


def ok(msg):
    print(f"  {PASS} {msg}")


def blocked(msg):
    print(f"  {BLOCKED} {msg}")


def info(msg):
    print(f"  {INFO} {msg}")


def expect_error(label, fn, exc_types, conn=None):
    """Run fn(); require it to raise one of exc_types. Roll back afterwards."""
    try:
        fn()
    except exc_types as e:
        blocked(f"{label} -> {type(e).__name__}: {str(e).splitlines()[0][:90]}")
        if conn is not None:
            conn.rollback()
        return True
    else:
        print(f"  [FAIL] {label} was ACCEPTED (should have been rejected)")
        if conn is not None:
            conn.rollback()
        return False


def reset_db(path):
    for suffix in ("", "-wal", "-shm"):
        p = path + suffix
        if os.path.exists(p):
            os.remove(p)


def count(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# ----------------------------------------------------------------------
# 1. Schema integrity
# ----------------------------------------------------------------------
def demo_schema(db):
    section(1, "Schema integrity - 7 base tables + 2 views, 3NF shape")
    conn = db._conn
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
    views = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='view'")}
    expected = {"PAGE", "WORKLOAD", "CACHE_POLICY", "BENCHMARK_RUN",
                "ACCESS_EVENT", "CACHE_FRAME", "METRIC_SUMMARY"}
    ok(f"Base tables present: {', '.join(sorted(tables))}")
    ok(f"Views present: {', '.join(sorted(views))}")
    assert expected <= tables, f"Missing tables: {expected - tables}"
    assert {"V_METRIC_COMPUTED", "V_RUN_SUMMARY"} <= views

    # 3NF evidence: redundant columns must be absent
    for table, forbidden in (
        ("ACCESS_EVENT", "table_name"),
        ("CACHE_FRAME", "table_name"),
        ("METRIC_SUMMARY", "hit_rate"),
        ("METRIC_SUMMARY", "miss_rate"),
    ):
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        assert forbidden not in cols, f"{table}.{forbidden} should not exist"
        ok(f"{table} has no redundant column '{forbidden}'")

    fks = list(conn.execute("PRAGMA foreign_key_list(ACCESS_EVENT)"))
    ok(f"Foreign keys on ACCESS_EVENT: {[(f[3], f[2]) for f in fks]}")
    info("=> 1NF (atomic columns, single PK), 2NF (no composite keys),")
    info("   3NF (table_name + derived rates moved to PAGE / views).")


# ----------------------------------------------------------------------
# 2. Database-level constraints
# ----------------------------------------------------------------------
def demo_constraints(db):
    section(2, "Database-level validation - constraints reject bad data")
    conn = db._conn
    conn.execute("PRAGMA foreign_keys=ON")

    db.upsert_page(1, "orders", "data", 8192)
    wid = db.insert_workload("zipfian", 100, 100)
    pid = db.upsert_policy("arc", "Adaptive Replacement Cache")
    run_id = db.start_run(wid, pid, 64)

    before = count(conn, "PAGE")

    expect_error(
        "Invalid page_type 'banana' (CHECK)",
        lambda: conn.execute(
            "INSERT INTO PAGE(page_id, page_type) VALUES (2, 'banana')"),
        sqlite3.IntegrityError, conn)

    expect_error(
        "NULL table_name (NOT NULL)",
        lambda: conn.execute(
            "INSERT INTO PAGE(page_id, table_name) VALUES (3, NULL)"),
        sqlite3.IntegrityError, conn)

    expect_error(
        "Invalid run status 'hacked' (CHECK)",
        lambda: conn.execute(
            "INSERT INTO BENCHMARK_RUN(workload_id, policy_id, cache_size, status) "
            "VALUES (?,?,?, 'hacked')", (wid, pid, 32)),
        sqlite3.IntegrityError, conn)

    expect_error(
        "Invalid access_type 'delete' (CHECK)",
        lambda: conn.execute(
            "INSERT INTO ACCESS_EVENT(run_id, page_id, access_type, is_hit) "
            "VALUES (?,?,?,1)", (run_id, 1, "delete")),
        sqlite3.IntegrityError, conn)

    expect_error(
        "Event for non-existent run (FK)",
        lambda: conn.execute(
            "INSERT INTO ACCESS_EVENT(run_id, page_id, access_type, is_hit) "
            "VALUES (?,?,?,1)", (999999, 1, "read")),
        sqlite3.IntegrityError, conn)

    expect_error(
        "Event for non-existent page (FK)",
        lambda: conn.execute(
            "INSERT INTO ACCESS_EVENT(run_id, page_id, access_type, is_hit) "
            "VALUES (?,?,?,1)", (run_id, 888888, "read")),
        sqlite3.IntegrityError, conn)

    # Application-level idempotency: upsert returns the existing id.
    pid_again = db.upsert_policy("arc", "duplicate")
    assert pid_again == pid, "upsert_policy should be idempotent"
    ok(f"upsert_policy('arc') twice -> same policy_id={pid} (idempotent)")

    # Database-level backstop: a raw duplicate INSERT is still rejected.
    expect_error(
        "Raw duplicate policy name 'arc' (UNIQUE)",
        lambda: conn.execute(
            "INSERT INTO CACHE_POLICY(name) VALUES ('arc')"),
        sqlite3.IntegrityError, conn)

    expect_error(
        "Duplicate primary key page_id=1 (PK)",
        lambda: conn.execute(
            "INSERT INTO PAGE(page_id, table_name) VALUES (1, 'dup')"),
        sqlite3.IntegrityError, conn)

    assert count(conn, "PAGE") == before, "Rejected inserts must not change rows"
    ok(f"PAGE row count unchanged after all rejected writes ({before})")
    info("=> Invalid rows never reach the tables; the DB enforces the rules,")
    info("   not just the Python code.")


# ----------------------------------------------------------------------
# 3. SQL injection
# ----------------------------------------------------------------------
def demo_injection(db):
    section(3, "SQL-injection resistance - data is never treated as SQL")
    conn = db._conn

    malicious = "arc'); DROP TABLE PAGE; --"
    db.upsert_policy(malicious, "injection attempt")

    row = conn.execute(
        "SELECT name FROM CACHE_POLICY WHERE name = ?", (malicious,)).fetchone()
    ok(f"Malicious string stored literally: {row['name']!r}")

    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "PAGE" in tables, "PAGE table was dropped - injection succeeded!"
    ok("PAGE table still exists; no injected SQL executed")

    # Login-bypass payload: ' OR '1'='1
    payload = "' OR '1'='1"
    safe = conn.execute(
        "SELECT COUNT(*) FROM CACHE_POLICY WHERE name = ?", (payload,)).fetchone()[0]
    vulnerable_sql = f"SELECT COUNT(*) FROM CACHE_POLICY WHERE name = '{payload}'"
    vulnerable = conn.execute(vulnerable_sql).fetchone()[0]
    ok(f"Parameterized query returns {safe} row(s) for the payload")
    info(f"String-concatenated query would return {vulnerable} row(s) - the bug")
    info("the code avoids by using '?' placeholders everywhere in src/db/rdbms.py.")


# ----------------------------------------------------------------------
# 4. Transactions
# ----------------------------------------------------------------------
def demo_transactions(db):
    section(4, "Transaction atomicity - a bad row rolls back the whole batch")
    conn = db._conn
    wid = db.insert_workload("hot_page", 50, 50)
    pid = db.upsert_policy("lru_k", "LRU-K")
    run_id = db.start_run(wid, pid, 16)
    db.upsert_page(1, "orders", "data", 8192)

    before = count(conn, "ACCESS_EVENT")
    bad_batch = [
        (run_id, 1, "read", 1, 0),          # valid
        (run_id, 999999, "read", 1, 1),     # invalid FK -> aborts batch
    ]
    expect_error("Batch with one invalid FK",
                 lambda: db.bulk_insert_events(bad_batch),
                 sqlite3.IntegrityError)
    after = count(conn, "ACCESS_EVENT")
    assert after == before, f"Partial insert! {before} -> {after}"
    ok(f"ACCESS_EVENT count unchanged ({before}) - no partial writes")

    good_batch = [(run_id, 1, "read", 1, i) for i in range(5)]
    db.bulk_insert_events(good_batch)
    ok(f"Valid batch committed: {before} -> {count(conn, 'ACCESS_EVENT')} rows")
    info("=> db._tx() commits on success, rolls back on any exception.")


# ----------------------------------------------------------------------
# 5. Derived values
# ----------------------------------------------------------------------
def demo_derived(db):
    section(5, "Derived-value integrity - rates computed, never stored")
    conn = db._conn
    run_id = conn.execute(
        "SELECT run_id FROM BENCHMARK_RUN ORDER BY run_id LIMIT 1").fetchone()[0]

    db.insert_metrics(run_id, {
        "total_requests": 100, "total_hits": 60, "total_misses": 40,
        "avg_latency_us": 10.0, "throughput_rps": 1000.0,
    })
    row = db.get_metric_computed(run_id)
    assert abs(row["hit_rate"] - 0.60) < 1e-9
    assert abs(row["miss_rate"] - 0.40) < 1e-9
    ok(f"View computed hit_rate={row['hit_rate']:.2f}, "
       f"miss_rate={row['miss_rate']:.2f} from raw counts")

    expect_error(
        "Attempt to store a redundant hit_rate column",
        lambda: conn.execute(
            "INSERT INTO METRIC_SUMMARY(run_id, total_requests, total_hits, "
            "total_misses, hit_rate) VALUES (?,?,?,?,?)",
            (run_id + 1, 1, 1, 0, 1.0)),
        sqlite3.OperationalError, conn)

    expect_error(
        "Second METRIC_SUMMARY for same run (UNIQUE run_id)",
        lambda: conn.execute(
            "INSERT INTO METRIC_SUMMARY(run_id, total_requests, total_hits, "
            "total_misses) VALUES (?,?,?,?)", (run_id, 1, 1, 0)),
        sqlite3.IntegrityError, conn)
    info("=> One metrics row per run; rates cannot drift from the raw counts.")


# ----------------------------------------------------------------------
# 6. Application-level validation
# ----------------------------------------------------------------------
def demo_input_validation(db):
    section(6, "Application-level input validation")
    gen = WorkloadGenerator(n_pages=10, n_requests=10, seed=1)
    expect_error("Unknown workload name",
                 lambda: gen.get_trace("drop_table"),
                 ValueError)

    expect_error("Cache capacity 0",
                 lambda: ZipZipTreeCache(0),
                 ValueError)

    expect_error("Missing trace file",
                 lambda: TraceLoader().load("does_not_exist.lis"),
                 FileNotFoundError)

    tmp = tempfile.mkdtemp(prefix="trace_demo_")
    path = os.path.join(tmp, "trace.json")
    with open(path, "w") as f:
        json.dump([
            {"page_id": 1, "table_name": "orders", "access_type": "read"},
            {"page_id": "not-an-int", "table_name": "orders"},   # invalid
            {"table_name": "missing_page_id"},                   # invalid
            {"page_id": 2, "table_name": "products", "access_type": "write"},
        ], f)
    events = TraceLoader(trace_dir=tmp).load(path)
    ok(f"Malformed trace rows skipped; {len(events)} valid events loaded: {events}")
    info("=> Bad records are rejected or skipped with explicit errors,")
    info("   rather than crashing the run or corrupting the database.")


# ----------------------------------------------------------------------
# 7. Access control
# ----------------------------------------------------------------------
def demo_access_control(db, db_path):
    section(7, "Access control & connection hardening")
    conn = db._conn
    fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    jm = conn.execute("PRAGMA journal_mode").fetchone()[0]
    ok(f"foreign_keys = {fk} (FKs actually enforced, not decorative)")
    ok(f"journal_mode = {jm} (WAL: durable, concurrent reads)")

    uri = "file:" + db_path.replace("\\", "/") + "?mode=ro"
    ro = sqlite3.connect(uri, uri=True)
    try:
        expect_error(
            "Write through a read-only connection",
            lambda: ro.execute(
                "INSERT INTO PAGE(page_id, table_name) VALUES (999, 'x')"),
            sqlite3.OperationalError)
        ok("Read-only connection can query but not modify data")
    finally:
        ro.close()
    info("=> SQLite is a local single-user engine: no usernames/roles. Access")
    info("   is controlled by connection mode + OS file permissions.")


# ----------------------------------------------------------------------
# 8. Known limitations
# ----------------------------------------------------------------------
def demo_limitations(db):
    section(8, "Known limitations (state these before an examiner asks)")
    info("1. No authentication/role-based access - SQLite has no users.")
    info("2. NoSQL filesystem store does not validate trace_id; a value like")
    info("   '../../evil' could escape the store directory (path traversal).")
    info("   Fix: reject trace_id not matching ^[A-Za-z0-9_-]{1,64}$.")
    info("3. CLI --cache-size/--n-pages/--requests have no lower-bound check.")
    info("4. JSON columns (parameters, extra_metrics) are atomic TEXT by")
    info("   convention; a strict 1NF reading would call them non-atomic.")
    info("5. No encryption at rest; the DB file is protected by OS permissions.")


def main():
    ap = argparse.ArgumentParser(description="Security & validation demo")
    ap.add_argument("--db-path", default="data/results/demo_security_validation.db")
    ap.add_argument("--pause", action="store_true",
                    help="Wait for Enter between sections (live presentation)")
    args = ap.parse_args()

    global PAUSE
    PAUSE = args.pause

    db_path = args.db_path
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    reset_db(db_path)

    print("\nSelf-Adjusting Buffer Cache - Security & Validation Demo")
    print(f"Database: {db_path}")
    print("All checks are live; every [BLOCKED] line is a rejected attack/error.")

    db = RDBMSManager(db_path)
    try:
        demo_schema(db)
        pause()
        demo_constraints(db)
        pause()
        demo_injection(db)
        pause()
        demo_transactions(db)
        pause()
        demo_derived(db)
        pause()
        demo_input_validation(db)
        pause()
        demo_access_control(db, db_path)
        pause()
        demo_limitations(db)
    finally:
        db.close()

    print("\n" + "=" * 72)
    print("  DEMO COMPLETE")
    print("=" * 72)
    print(f"  Inspect the result: sqlite3 {db_path}")
    print("  Try: .tables   /   SELECT * FROM V_RUN_SUMMARY;")
    print()


if __name__ == "__main__":
    main()
