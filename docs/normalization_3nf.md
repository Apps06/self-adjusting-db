# Third Normal Form (3NF) — Schema Design Document

## Overview

This document explains the normalization decisions applied to the relational schema of the **Self-Adjusting Tree-Based Buffer Cache** benchmarking system.

The schema satisfies **First (1NF)**, **Second (2NF)**, and **Third Normal Form (3NF)** in all base tables. Derived/computed attributes are exposed exclusively through SQL **Views**, not stored in base tables.

---

## Normal Form Definitions

| NF | Rule |
|----|------|
| **1NF** | All attributes are atomic; every table has a unique primary key. |
| **2NF** | In 1NF + no non-prime attribute depends on a *proper subset* of any candidate key. |
| **3NF** | In 2NF + no non-prime attribute transitively depends on any candidate key (*"The key, the whole key, and nothing but the key"*). |

---

## 1NF Compliance

All 7 base tables satisfy 1NF:

- Every attribute holds an **atomic** (indivisible) scalar value.
- Every table has a **single-column integer primary key** (`page_id`, `workload_id`, `policy_id`, `run_id`, `event_id`, `frame_id`, `metric_id`).
- The `parameters` and `extra_metrics` columns store `TEXT` values (JSON strings). These are single atomic `TEXT` scalars — the JSON structure is application-level logic, not a relational multi-value attribute.

---

## 2NF Compliance

All 7 base tables satisfy 2NF **trivially**:

Because every table uses a **single-column** primary key, partial dependencies are algebraically impossible (a partial dependency requires a composite key). Therefore, every table that is in 1NF with a simple PK is automatically in 2NF.

---

## 3NF Compliance — Base Tables

### Tables with no violations

| Table | PK | All Non-Prime Attributes Depend Directly on PK? |
|-------|----|-------------------------------------------------|
| `PAGE` | `page_id` | ✅ Yes |
| `WORKLOAD` | `workload_id` | ✅ Yes |
| `CACHE_POLICY` | `policy_id` | ✅ Yes |
| `BENCHMARK_RUN` | `run_id` | ✅ Yes (`workload_id`, `policy_id` are FKs, not descriptive attributes) |

---

### Fix 1: `ACCESS_EVENT` — Removed `table_name`

**Before (violated 3NF):**
```sql
ACCESS_EVENT(event_id, run_id, page_id, table_name, access_type, is_hit, sequence_no)
```

**Transitive dependency:**
```
event_id → page_id → table_name   (via PAGE.table_name)
```
`table_name` is a property of `page_id`, not of `event_id` directly. Storing it in `ACCESS_EVENT` creates update anomalies: if a page's `table_name` changes in `PAGE`, `ACCESS_EVENT` rows would become stale.

**After (3NF compliant):**
```sql
ACCESS_EVENT(event_id, run_id, page_id [FK→PAGE], access_type, is_hit, sequence_no)
```

`table_name` is retrieved on demand by joining `PAGE`:
```sql
SELECT ae.*, p.table_name
FROM ACCESS_EVENT ae
JOIN PAGE p ON ae.page_id = p.page_id
```

---

### Fix 2: `CACHE_FRAME` — Removed `table_name`

**Before (violated 3NF):**
```sql
CACHE_FRAME(frame_id, run_id, page_id, table_name, is_dirty, pin_count, hotness, snapshot_at)
```

**Transitive dependency:**
```
frame_id → page_id → table_name   (via PAGE.table_name)
```
Same reasoning as `ACCESS_EVENT`.

**After (3NF compliant):**
```sql
CACHE_FRAME(frame_id, run_id, page_id [FK→PAGE], is_dirty, pin_count, hotness, snapshot_at)
```

---

### Fix 3: `METRIC_SUMMARY` — Removed `hit_rate` and `miss_rate`

**Before (violated 3NF):**
```sql
METRIC_SUMMARY(..., total_requests, total_hits, total_misses, hit_rate, miss_rate, ...)
```

**Transitive / derived dependency:**
```
hit_rate  = total_hits   / total_requests   (deterministic function of stored attrs)
miss_rate = total_misses / total_requests   (deterministic function of stored attrs)
```

Storing computed values derived from other attributes in the same tuple violates 3NF. These are **functionally determined** by `{total_hits, total_requests}` and `{total_misses, total_requests}` respectively — not independently by the primary key.

**After (3NF compliant):**
```sql
-- Base table: raw counts only
METRIC_SUMMARY(..., total_requests, total_hits, total_misses, avg_latency_us, ...)
-- No hit_rate or miss_rate columns

-- Derived attributes exposed via VIEW (not in base table)
CREATE VIEW V_METRIC_COMPUTED AS
SELECT
    ...,
    CAST(total_hits   AS REAL) / MAX(total_requests, 1) AS hit_rate,
    CAST(total_misses AS REAL) / MAX(total_requests, 1) AS miss_rate,
    ...
FROM METRIC_SUMMARY;
```

---

## SQL Views (Derived / Computed Attributes)

Storing computed values in views rather than base tables is **the standard 3NF-compliant approach** in relational database design. Views offer:

- **No redundancy**: Values are always current, never stale.
- **No update anomalies**: No need to recalculate and re-store when raw counts change.
- **Full query transparency**: Consumers see `hit_rate` and `miss_rate` as if they were stored columns.

| View | Purpose |
|------|---------|
| `V_METRIC_COMPUTED` | Exposes `hit_rate` and `miss_rate` computed from `METRIC_SUMMARY` raw counts |
| `V_RUN_SUMMARY` | Full denormalized reporting view joining all dimension tables + computed rates |

---

## Foreign Key Relationships (Entity-Relationship)

```
PAGE (page_id PK)
  ←── ACCESS_EVENT.page_id  (FK)
  ←── CACHE_FRAME.page_id   (FK)

WORKLOAD (workload_id PK)
  ←── BENCHMARK_RUN.workload_id (FK)

CACHE_POLICY (policy_id PK)
  ←── BENCHMARK_RUN.policy_id (FK)

BENCHMARK_RUN (run_id PK)
  ←── ACCESS_EVENT.run_id  (FK)
  ←── CACHE_FRAME.run_id   (FK)
  ←── METRIC_SUMMARY.run_id (FK, UNIQUE)
```

---

## Functional Dependencies Summary

| Table | FDs (non-trivial) | 3NF Status |
|-------|-------------------|------------|
| `PAGE` | `page_id → {table_name, page_type, size_bytes, created_at}` | ✅ 3NF |
| `WORKLOAD` | `workload_id → {name, n_pages, n_requests, alpha, ...}` | ✅ 3NF |
| `CACHE_POLICY` | `policy_id → {name, description, parameters}`; `name → policy_id` (AK) | ✅ 3NF |
| `BENCHMARK_RUN` | `run_id → {workload_id, policy_id, cache_size, use_ml, ml_type, ...}` | ✅ 3NF |
| `ACCESS_EVENT` | `event_id → {run_id, page_id, access_type, is_hit, sequence_no, timestamp}` | ✅ 3NF (table_name removed) |
| `CACHE_FRAME` | `frame_id → {run_id, page_id, is_dirty, pin_count, hotness, snapshot_at}` | ✅ 3NF (table_name removed) |
| `METRIC_SUMMARY` | `metric_id → {run_id, total_requests, total_hits, total_misses, avg_latency_us, ...}` | ✅ 3NF (hit_rate/miss_rate removed) |
