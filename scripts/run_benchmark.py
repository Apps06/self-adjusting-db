#!/usr/bin/env python3
"""
Main Benchmark Entry Point
===========================
Usage:
  python scripts/run_benchmark.py [options]

Examples:
  python scripts/run_benchmark.py --cache-size 256 --requests 50000
  python scripts/run_benchmark.py --policy zip_zip_tree --workload zipfian
  python scripts/run_benchmark.py --all --cache-size 128 --requests 20000
  python scripts/run_benchmark.py --policy zip_zip_tree_ml --ml-type rf
"""

import argparse
import sys
import os

# Windows consoles default to cp1252 and crash on emoji output.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

# Allow running from project root or scripts/ directory
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.benchmark.runner import BenchmarkRunner, POLICIES, WORKLOADS
from src.benchmark.reporter import BenchmarkReporter
from src.db.rdbms import RDBMSManager


def parse_args():
    p = argparse.ArgumentParser(
        description="Self-Adjusting Tree-Based Buffer Cache Benchmark"
    )
    p.add_argument("--policy", default="zip_zip_tree",
                   choices=list(POLICIES.keys()),
                   help="Cache policy to test (default: zip_zip_tree)")
    p.add_argument("--workload", default="zipfian",
                   choices=WORKLOADS,
                   help="Workload pattern (default: zipfian)")
    p.add_argument("--cache-size", type=int, default=256,
                   help="Buffer pool capacity in pages (default: 256)")
    p.add_argument("--n-pages", type=int, default=10000,
                   help="Total page universe size (default: 10000)")
    p.add_argument("--requests", type=int, default=50000,
                   help="Number of access requests (default: 50000)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed (default: 42)")
    p.add_argument("--ml-type", choices=["online", "rf"], default=None,
                   help="ML predictor type (default: none)")
    p.add_argument("--all", action="store_true",
                   help="Run full matrix: all policies × all workloads")
    p.add_argument("--db-path", default="data/results/benchmark.db",
                   help="SQLite database path")
    p.add_argument("--results-dir", default="data/results",
                   help="Output directory for charts")
    p.add_argument("--no-io-sim", action="store_true",
                   help="Disable simulated disk I/O latency")
    p.add_argument("--verbose", action="store_true", default=True)
    return p.parse_args()


def main():
    args = parse_args()

    runner = BenchmarkRunner(
        db_path=args.db_path,
        nosql_dir="data/traces/nosql",
        simulate_io=not args.no_io_sim,
        verbose=args.verbose,
    )
    reporter = BenchmarkReporter(results_dir=args.results_dir)

    if args.all:
        print("\n🚀 Running FULL benchmark matrix "
              f"({len(POLICIES)} policies × {len(WORKLOADS)} workloads)")
        results = runner.run_all(
            cache_size=args.cache_size,
            n_pages=args.n_pages,
            n_requests=args.requests,
        )
    else:
        print(f"\n🚀 Running: policy={args.policy}  "
              f"workload={args.workload}  cache={args.cache_size}")
        result = runner.run(
            workload=args.workload,
            policy=args.policy,
            cache_size=args.cache_size,
            n_pages=args.n_pages,
            n_requests=args.requests,
            seed=args.seed,
            ml_type=args.ml_type,
        )
        results = [result]

    # Pull all results from RDBMS for reporting
    db = RDBMSManager(args.db_path)
    all_metrics = db.get_all_metrics()

    reporter.print_summary_table(all_metrics)
    saved = reporter.report(results, db_metrics=all_metrics,
                            save_prefix="benchmark")

    print("\n✅ Benchmark complete!")
    print(f"   Database : {args.db_path}")
    print(f"   Charts   : {args.results_dir}/")
    print(f"   Summary  : {saved.get('csv', 'N/A')}")


if __name__ == "__main__":
    main()
