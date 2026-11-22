# Self-Adjusting Tree-Based Buffer Cache with ML-Assisted Page-Reuse Prediction

A complete DBMS buffer cache research and benchmarking platform combining:
- **Self-Adjusting Zip-Zip Tree Cache** (`ZipZipTreeCache`) with randomized geometric rank reorganizations.
- **Baselines**: LRU-K ($k=2$), Adaptive Replacement Cache (ARC), and Window-TinyLFU (W-TinyLFU).
- **AI/ML Page-Reuse Prediction**: Online Passive-Aggressive learner and Batch Random Forest classifier extracting 8 temporal and spatial access features.
- **Relational DBMS (SQLite)**: Tracking experiments, page metadata, frames, access events, and aggregated performance metrics.
- **NoSQL Trace Store (MongoDB-compatible)**: High-throughput ingestion, storage, and replay of semi-structured access traces.
- **Workload Generator & Trace Loader**: Synthetic workloads (Random, Sequential, Zipfian, Hot-Page, Changing-Hotspot) and real-trace loaders (UMass `.lis`, FIU CSV).
- **Visualization & Reporting Suite**: Automated generation of comparative charts (Hit Rate, Throughput, Latency, Adaptability, Radar Spider Chart, and CSV export).

---

## Architecture Overview

```
self-adjusting-db/
├── README.md
├── requirements.txt
├── src/
│   ├── cache/
│   │   ├── zip_zip_tree.py       # Self-adjusting Zip-Zip Tree cache
│   │   ├── lru_k.py              # LRU-K baseline policy (k=2)
│   │   ├── arc.py                # Adaptive Replacement Cache (ARC)
│   │   ├── wtinylfu.py           # Window-TinyLFU with Count-Min Sketch
│   │   └── buffer_pool.py        # Buffer Pool Manager with simulated disk I/O
│   ├── ml/
│   │   ├── feature_extractor.py  # 8-dimensional page access feature engineering
│   │   ├── online_learner.py     # Passive-Aggressive online reuse classifier
│   │   └── rf_predictor.py       # Batch Random Forest predictor with auto-retraining
│   ├── workload/
│   │   ├── generator.py          # Synthetic workload generator
│   │   └── trace_loader.py       # Real-trace loader (UMass, FIU, generic CSV, JSON)
│   ├── db/
│   │   ├── rdbms.py              # SQLite schema & transactional experiment ORM
│   │   └── nosql.py              # MongoDB / JSON document trace store
│   └── benchmark/
│       ├── runner.py             # Matrix runner & trace replay orchestrator
│       └── reporter.py           # Matplotlib / Seaborn visualization generator
├── data/
│   ├── traces/nosql/             # Stored NoSQL trace documents
│   └── results/                  # Generated benchmark.db, plots, and CSV reports
├── scripts/
│   ├── run_benchmark.py          # Main benchmarking CLI
│   └── visualize.py              # Standalone visualization generator
└── tests/
    ├── test_zip_zip_tree.py      # Zip-Zip Tree contract & hierarchy tests
    ├── test_policies.py          # LRU-K, ARC, and W-TinyLFU tests
    ├── test_ml.py                # Feature extraction & ML model tests
    ├── test_workload.py          # Workload patterns & trace loader tests
    └── test_db.py                # RDBMS schema & NoSQL storage tests
```

---

## Quick Start

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Run Test Suite

Verify all 65 unit tests:

```bash
python -m pytest tests/ -v
```

### 3. Run Benchmark Matrix

Run all 5 caching policies across all 5 workload types:

```bash
python scripts/run_benchmark.py --all --cache-size 128 --requests 20000 --n-pages 5000
```

Run a specific experiment (e.g., Zip-Zip Tree with ML on a skewed Zipfian workload):

```bash
python scripts/run_benchmark.py --policy zip_zip_tree_ml --workload zipfian --cache-size 256 --requests 50000
```

### 4. Regenerate Visualizations

Regenerate plots directly from the SQLite database:

```bash
python scripts/visualize.py --db-path data/results/benchmark.db --results-dir data/results
```

---

## Relational Schema Entities (RDBMS)

The SQLite relational database maintains the following structured entities:

1. **`PAGE`**: Page metadata (`page_id`, `table_name`, `page_type`, `size_bytes`, `created_at`).
2. **`WORKLOAD`**: Workload characteristics (`workload_id`, `name`, `n_pages`, `n_requests`, `alpha`, `hot_fraction`, `hot_access_prob`, `n_phases`, `seed`).
3. **`CACHE_POLICY`**: Evaluated caching strategies (`policy_id`, `name`, `description`, `parameters`).
4. **`BENCHMARK_RUN`**: Experiment runs linking workloads with policies (`run_id`, `workload_id`, `policy_id`, `cache_size`, `use_ml`, `ml_type`, `duration_ms`, `status`).
5. **`ACCESS_EVENT`**: Sampled sequence of page accesses recording cache hits/misses (`event_id`, `run_id`, `page_id`, `table_name`, `access_type`, `is_hit`, `sequence_no`).
6. **`CACHE_FRAME`**: Snapshot of buffer pool state (`frame_id`, `run_id`, `page_id`, `table_name`, `is_dirty`, `pin_count`, `hotness`).
7. **`METRIC_SUMMARY`**: Aggregated performance summary (`metric_id`, `run_id`, `total_requests`, `total_hits`, `total_misses`, `hit_rate`, `miss_rate`, `avg_latency_us`, `throughput_rps`, `adaptability_score`, `ml_accuracy`).

---

## Machine Learning Feature Vector

The online feature extractor produces an 8-dimensional descriptor for each page:
- `access_frequency`: Total occurrences normalized by global access count.
- `recent_frequency`: Occurrence frequency in the last 100 requests.
- `recency`: Normalized inverse time since last access.
- `inter_access_variance`: Normalized variance of arrival intervals.
- `reuse_distance_mean`: Average number of unique pages between consecutive accesses.
- `reuse_distance_min`: Minimum observed reuse distance.
- `access_rate_trend`: Linear trend slope of access density across 5 rolling time windows.
- `is_hot`: Binary flag indicating if historical access frequency exceeds average page access count.

---

## Benchmark Results (Summary)

Evaluated across 25 configurations with cache capacity = 128 pages and page universe = 5,000 pages:

| Policy | Random | Sequential | Zipfian (Skewed) | Hot-Page | Changing-Hotspot (Adaptability) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`zip_zip_tree`** | 2.54% | 1.92% | 8.83% | 6.93% | 4.48% |
| **`zip_zip_tree_ml`** | 2.70% | 0.00% | **65.77%** | **22.23%** | 4.64% |
| **`lru_k`** | 2.70% | 0.00% | 65.76% | 22.10% | 4.85% |
| **`arc`** | 2.56% | 0.00% | **66.26%** | 21.09% | **18.78%** |
| **`wtinylfu`** | 2.67% | 0.00% | 66.02% | **22.50%** | **13.09%** |
