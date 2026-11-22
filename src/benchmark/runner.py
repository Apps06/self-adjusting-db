"""
Benchmark Runner
================
Orchestrates a full benchmark experiment:

  1. Generate / load workload trace
  2. Store trace in NoSQL store
  3. Create cache policy instance
  4. Optionally attach ML predictor
  5. Replay trace through buffer pool
  6. Collect per-request hit/miss events
  7. Store events + metrics in RDBMS
  8. Return structured result dict

Supports all 5 workload types × 5 policies × optional ML.
"""

import time
import os
import sys
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

# Ensure src is importable when run from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.cache import ZipZipTreeCache, LRUKCache, ARCCache, WTinyLFUCache
from src.cache.buffer_pool import BufferPoolManager
from src.ml.feature_extractor import PageFeatureExtractor
from src.ml.online_learner import OnlineReusePredictor
from src.ml.rf_predictor import RFReusePredictor
from src.workload.generator import WorkloadGenerator
from src.db.rdbms import RDBMSManager
from src.db.nosql import NoSQLTraceStore


POLICIES = {
    "zip_zip_tree": (ZipZipTreeCache, {"use_ml": False}),
    "zip_zip_tree_ml": (ZipZipTreeCache, {"use_ml": True}),
    "lru_k":         (LRUKCache,        {"k": 2}),
    "arc":           (ARCCache,         {}),
    "wtinylfu":      (WTinyLFUCache,    {}),
}

WORKLOADS = ["random", "sequential", "zipfian", "hot_page", "changing_hotspot"]

# Log every Nth access event to RDBMS (to avoid millions of rows)
EVENT_SAMPLE_RATE = 100


class BenchmarkRunner:
    """Runs cache policy experiments and stores results."""

    def __init__(self,
                 db_path: str = "data/results/benchmark.db",
                 nosql_dir: str = "data/traces/nosql",
                 mongo_uri: str = None,
                 simulate_io: bool = True,
                 verbose: bool = True):
        self.db = RDBMSManager(db_path)
        self.nosql = NoSQLTraceStore(nosql_dir, mongo_uri)
        self.simulate_io = simulate_io
        self.verbose = verbose

        # Register all policies in RDBMS
        self._policy_ids: Dict[str, int] = {}
        for name, (cls, params) in POLICIES.items():
            pid = self.db.upsert_policy(
                name=name,
                description=cls.__doc__.strip().split("\n")[0] if cls.__doc__ else name,
                parameters=params,
            )
            self._policy_ids[name] = pid

    def run(self,
            workload: str = "zipfian",
            policy: str = "zip_zip_tree",
            cache_size: int = 256,
            n_pages: int = 10000,
            n_requests: int = 50000,
            seed: int = 42,
            ml_type: str = None,     # None | 'online' | 'rf'
            trace_id: str = None,    # use existing NoSQL trace if given
            **workload_kwargs) -> Dict:
        """
        Run one benchmark experiment.

        Returns a dict with keys: run_id, policy, workload, hit_rate,
        miss_rate, throughput_rps, avg_latency_us, adaptability_score,
        ml_stats, pool_stats.
        """
        self._log(f"\n{'='*60}")
        self._log(f"Policy={policy}  Workload={workload}  "
                  f"CacheSize={cache_size}  N={n_requests}")

        # 1. Generate workload
        wl_id = self.db.insert_workload(
            name=workload, n_pages=n_pages, n_requests=n_requests,
            seed=seed, **workload_kwargs
        )
        trace = self._get_trace(trace_id, workload, n_pages, n_requests,
                                seed, wl_id, workload_kwargs)

        # 2. Build cache + buffer pool
        use_ml = (ml_type is not None) or policy.endswith("_ml")
        cache = self._build_cache(policy, cache_size)
        pool = BufferPoolManager(cache, simulate_io=self.simulate_io)

        # 3. Build ML components if needed
        extractor = None
        predictor = None
        if use_ml:
            extractor = PageFeatureExtractor(pool_size=cache_size)
            if ml_type == "rf":
                predictor = RFReusePredictor(n_features=8, horizon=100,
                                             retrain_interval=500, n_estimators=20)
            else:
                predictor = OnlineReusePredictor(n_features=8, horizon=50)
            if hasattr(cache, "set_predictor"):
                cache.set_predictor(
                    lambda pid, feat: predictor.predict_hotness(pid, feat)
                    if hasattr(predictor, "predict_hotness") else
                    predictor.predict_hotness(feat)
                )

        # 4. Register run
        policy_base = policy.replace("_ml", "")
        run_id = self.db.start_run(
            workload_id=wl_id,
            policy_id=self._policy_ids.get(policy,
                      self._policy_ids.get(policy_base, 1)),
            cache_size=cache_size,
            use_ml=use_ml,
            ml_type=ml_type,
        )

        # 5. Replay trace
        # Pre-register all unique pages in PAGE table (required for FK in ACCESS_EVENT)
        unique_pages = {(pid, tbl) for pid, tbl, _ in trace}
        self.db.bulk_upsert_pages([
            (pid, tbl, "data", 8192) for pid, tbl in unique_pages
        ])

        t_start = time.monotonic()
        event_buf: List[Tuple] = []
        latencies: List[float] = []
        hit_sequence: List[int] = []
        clock = 0
        prev_hits = 0

        for seq, (page_id, table_name, access_type) in enumerate(trace):
            t0 = time.monotonic()

            # ML feature extraction
            if extractor:
                extractor.record_access(page_id)
                feat = extractor.get_features(page_id)
                if predictor:
                    predictor.observe_access(page_id, feat, clock)
                    # Update hotness in cache
                    if hasattr(cache, "update_hotness") and feat is not None:
                        hotness = (predictor.predict_hotness(page_id, feat)
                                   if hasattr(predictor, "predict_hotness")
                                   and "page_id" in predictor.predict_hotness.__code__.co_varnames
                                   else predictor.predict_hotness(feat)
                                   if feat is not None else 0.5)
                        cache.update_hotness(page_id, hotness)

            pool.fetch_page(page_id, table_name)

            # Accurate hit tracking from cache stats delta
            if seq == 0:
                is_hit = cache.hits > 0
            else:
                is_hit = cache.hits > prev_hits

            prev_hits = cache.hits
            hit_sequence.append(1 if is_hit else 0)

            elapsed_us = (time.monotonic() - t0) * 1e6
            latencies.append(elapsed_us)

            # Sample events for RDBMS (3NF: 5-tuple — no table_name, lives in PAGE)
            if seq % EVENT_SAMPLE_RATE == 0:
                event_buf.append((run_id, page_id, access_type, int(is_hit), seq))

            # Flush events in batches
            if len(event_buf) >= 1000:
                self.db.bulk_insert_events(event_buf)
                event_buf.clear()

            clock += 1

        # Flush remaining events
        if event_buf:
            self.db.bulk_insert_events(event_buf)

        t_end = time.monotonic()
        duration_ms = (t_end - t_start) * 1000.0

        # 6. Compute metrics
        metrics = self._compute_metrics(
            cache, pool, latencies, hit_sequence, duration_ms, predictor
        )

        # 7. Store metrics + finish run
        self.db.insert_metrics(run_id, metrics)
        self.db.finish_run(run_id, duration_ms, "completed")

        # 8. Snapshot cache frames (3NF: no table_name in CACHE_FRAME)
        if hasattr(cache, "get_all_pages"):
            pages = cache.get_all_pages()
            frame_docs = [
                {"page_id": pid, "is_dirty": False,
                 "pin_count": 0, "hotness": info["hotness"]}
                for pid, info in list(pages.items())[:200]  # sample 200
            ]
            self.db.snapshot_frames(run_id, frame_docs)

        result = {
            "run_id": run_id,
            "policy": policy,
            "workload": workload,
            "cache_size": cache_size,
            "n_requests": n_requests,
            **metrics,
        }
        self._log(f"  Hit rate: {metrics['hit_rate']:.4f}  "
                  f"Throughput: {metrics['throughput_rps']:.0f} req/s  "
                  f"Duration: {duration_ms:.0f}ms")
        return result

    def run_all(self,
                policies: List[str] = None,
                workloads: List[str] = None,
                cache_size: int = 256,
                n_pages: int = 10000,
                n_requests: int = 50000) -> List[Dict]:
        """Run the full benchmark matrix: all policies × all workloads."""
        policies = policies or list(POLICIES.keys())
        workloads = workloads or WORKLOADS
        results = []
        for wl in workloads:
            for pol in policies:
                try:
                    r = self.run(workload=wl, policy=pol,
                                 cache_size=cache_size,
                                 n_pages=n_pages,
                                 n_requests=n_requests)
                    results.append(r)
                except Exception as e:
                    self._log(f"  ERROR: {pol}/{wl}: {e}")
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_cache(self, policy: str, cache_size: int):
        cls, params = POLICIES.get(policy, POLICIES["zip_zip_tree"])
        return cls(capacity=cache_size, **params)

    def _get_trace(self, trace_id, workload, n_pages, n_requests,
                   seed, wl_id, kwargs):
        if trace_id:
            events = self.nosql.get_trace(trace_id)
            if events:
                self._log(f"  Loaded trace '{trace_id}' from NoSQL "
                          f"({len(events)} events)")
                return events

        gen = WorkloadGenerator(n_pages=n_pages, n_requests=n_requests,
                                seed=seed)
        trace = gen.get_trace(workload, **kwargs)

        # Store in NoSQL — skip if this exact trace already exists (avoid
        # re-serialising large JSON files on every benchmark run)
        tid = f"{workload}_{n_pages}_{n_requests}_{seed}"
        existing = self.nosql.get_trace(tid)
        if not existing:
            self.nosql.insert_trace(tid, trace, {
                "workload": workload, "n_pages": n_pages,
                "n_requests": n_requests, "seed": seed,
                "workload_id": wl_id,
            })
            self._log(f"  Generated {workload} trace ({len(trace)} events) "
                      f"→ NoSQL '{tid}'")
        else:
            self._log(f"  Reusing cached {workload} trace ({len(trace)} events) "
                      f"[NoSQL '{tid}' already stored]")
        return trace

    def _compute_metrics(self, cache, pool, latencies, hit_seq,
                         duration_ms, predictor) -> Dict:
        lat = np.array(latencies)
        total = cache.hits + cache.misses
        hit_rate = cache.hit_rate        # used locally for result dict only
        miss_rate = 1.0 - hit_rate       # NOT stored in DB (derived via VIEW)

        # Adaptability: hit rate on the second half of the trace
        if len(hit_seq) >= 100:
            half = len(hit_seq) // 2
            adaptability = float(np.mean(hit_seq[half:]))
        else:
            adaptability = hit_rate

        pool_stats = pool.get_pool_stats()

        ml_acc = None
        if predictor:
            stats = predictor.get_stats()
            ml_acc = stats.get("accuracy") or stats.get("training_accuracy")

        return {
            # Raw counts — stored in METRIC_SUMMARY base table (3NF)
            "total_requests": total,
            "total_hits": cache.hits,
            "total_misses": cache.misses,
            # Derived — computed locally for result dict; NOT stored in DB
            # (DB uses V_METRIC_COMPUTED view to compute these on demand)
            "hit_rate": hit_rate,
            "miss_rate": miss_rate,
            # Measured latency metrics — stored in METRIC_SUMMARY
            "avg_latency_us": float(np.mean(lat)) if len(lat) else 0.0,
            "p50_latency_us": float(np.percentile(lat, 50)) if len(lat) else 0.0,
            "p95_latency_us": float(np.percentile(lat, 95)) if len(lat) else 0.0,
            "p99_latency_us": float(np.percentile(lat, 99)) if len(lat) else 0.0,
            "throughput_rps": total / (duration_ms / 1000.0) if duration_ms > 0 else 0,
            "disk_reads": pool_stats.get("disk_reads", 0),
            "disk_writes": pool_stats.get("disk_writes", 0),
            "total_io_us": pool_stats.get("total_io_us", 0.0),
            "adaptability_score": adaptability,
            "ml_accuracy": ml_acc,
            "extra": pool_stats,
        }

    def _log(self, msg: str):
        if self.verbose:
            print(msg)
