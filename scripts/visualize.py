#!/usr/bin/env python3
"""
Standalone Visualization Script
================================
Regenerates all plots from an existing benchmark.db without re-running experiments.

Usage:
  python scripts/visualize.py [--db-path data/results/benchmark.db]
"""

import sys
import os
import argparse

# Windows consoles default to cp1252 and crash on emoji output.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.db.rdbms import RDBMSManager
from src.benchmark.reporter import BenchmarkReporter


def main():
    p = argparse.ArgumentParser(description="Visualize benchmark results")
    p.add_argument("--db-path", default="data/results/benchmark.db")
    p.add_argument("--results-dir", default="data/results")
    p.add_argument("--prefix", default="benchmark")
    args = p.parse_args()

    if not os.path.exists(args.db_path):
        print(f"❌ Database not found: {args.db_path}")
        print("   Run scripts/run_benchmark.py first.")
        sys.exit(1)

    db = RDBMSManager(args.db_path)
    metrics = db.get_all_metrics()

    if not metrics:
        print("❌ No completed benchmark runs found in database.")
        sys.exit(1)

    print(f"📊 Found {len(metrics)} benchmark results")
    reporter = BenchmarkReporter(results_dir=args.results_dir)
    reporter.print_summary_table(metrics)
    saved = reporter.report(metrics, save_prefix=args.prefix)

    print("\n✅ Visualization complete!")
    for k, v in saved.items():
        print(f"   {k:15s}: {v}")


if __name__ == "__main__":
    main()
