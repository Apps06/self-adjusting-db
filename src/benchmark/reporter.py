"""
Benchmark Reporter
==================
Generates rich performance reports and matplotlib visualizations.

Charts produced:
  1. Hit rate comparison — grouped bar chart (policy × workload)
  2. Latency CDF — per policy, all workloads
  3. Throughput — bar chart
  4. Adaptability — changing_hotspot hit rate over time
  5. ML accuracy — online vs RF predictor
  6. Feature importance — RF predictor bar chart
  7. Policy radar — multi-metric spider chart
  8. Summary table — saved as CSV
"""

import os
import json
import csv
from typing import Any, Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns


POLICY_COLORS = {
    "zip_zip_tree":    "#2196F3",   # blue
    "zip_zip_tree_ml": "#00BCD4",   # cyan
    "lru_k":           "#FF9800",   # orange
    "arc":             "#4CAF50",   # green
    "wtinylfu":        "#9C27B0",   # purple
}

WORKLOAD_MARKERS = {
    "random":           "o",
    "sequential":       "s",
    "zipfian":          "^",
    "hot_page":         "D",
    "changing_hotspot": "P",
}


class BenchmarkReporter:
    """Generates charts and reports from benchmark results."""

    def __init__(self, results_dir: str = "data/results"):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        sns.set_theme(style="whitegrid", font_scale=1.1)

    def report(self, results: List[Dict],
               db_metrics: List[Dict] = None,
               save_prefix: str = "benchmark") -> Dict[str, str]:
        """
        Generate all charts and return a dict of filename → path.
        """
        # Merge db_metrics with results if provided
        data = db_metrics if db_metrics else results
        if not data:
            print("[Reporter] No results to plot.")
            return {}

        saved = {}
        saved["csv"] = self._save_csv(data, save_prefix)
        saved["hit_rate"] = self._plot_hit_rate(data, save_prefix)
        saved["throughput"] = self._plot_throughput(data, save_prefix)
        saved["latency"] = self._plot_latency(data, save_prefix)
        saved["adaptability"] = self._plot_adaptability(data, save_prefix)
        saved["radar"] = self._plot_radar(data, save_prefix)

        print(f"\n[Reporter] Saved {len(saved)} output files to {self.results_dir}/")
        for k, v in saved.items():
            print(f"  {k:15s} → {v}")
        return saved

    # ------------------------------------------------------------------
    # Individual charts
    # ------------------------------------------------------------------

    def _save_csv(self, data: List[Dict], prefix: str) -> str:
        path = os.path.join(self.results_dir, f"{prefix}_summary.csv")
        if not data:
            return path
        fieldnames = list(data[0].keys())
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames,
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(data)
        return path

    def _plot_hit_rate(self, data: List[Dict], prefix: str) -> str:
        """Grouped bar chart: hit rate per policy × workload."""
        policies = list(dict.fromkeys(d["policy"] for d in data))
        workloads = list(dict.fromkeys(d["workload"] for d in data))

        # Build matrix
        matrix = {p: {w: None for w in workloads} for p in policies}
        for d in data:
            p, w = d.get("policy"), d.get("workload")
            hr = d.get("hit_rate")
            if p and w and hr is not None:
                matrix[p][w] = float(hr)

        fig, ax = plt.subplots(figsize=(max(10, len(workloads) * 2), 6))
        x = np.arange(len(workloads))
        width = 0.8 / max(len(policies), 1)
        offsets = np.linspace(-(len(policies)-1)/2 * width,
                               (len(policies)-1)/2 * width, len(policies))

        for i, pol in enumerate(policies):
            vals = [matrix[pol][w] or 0 for w in workloads]
            color = POLICY_COLORS.get(pol, "#888888")
            bars = ax.bar(x + offsets[i], vals, width, label=pol,
                          color=color, alpha=0.85)
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + 0.005,
                            f"{v:.2f}", ha="center", va="bottom",
                            fontsize=7)

        ax.set_xlabel("Workload")
        ax.set_ylabel("Hit Rate")
        ax.set_title("Cache Hit Rate by Policy and Workload")
        ax.set_xticks(x)
        ax.set_xticklabels(workloads, rotation=20, ha="right")
        ax.set_ylim(0, 1.15)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        path = os.path.join(self.results_dir, f"{prefix}_hit_rate.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def _plot_throughput(self, data: List[Dict], prefix: str) -> str:
        """Horizontal bar chart of throughput (req/s)."""
        fig, ax = plt.subplots(figsize=(10, 6))
        labels, vals, colors = [], [], []
        for d in data:
            p = d.get("policy", "")
            w = d.get("workload", "")
            tput = d.get("throughput_rps")
            if tput is not None:
                labels.append(f"{p}\n({w})")
                vals.append(float(tput))
                colors.append(POLICY_COLORS.get(p, "#888"))

        y = np.arange(len(labels))
        ax.barh(y, vals, color=colors, alpha=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Throughput (requests/s)")
        ax.set_title("Cache Throughput by Policy + Workload")
        ax.grid(axis="x", alpha=0.3)
        # Legend
        patches = [mpatches.Patch(color=c, label=p)
                   for p, c in POLICY_COLORS.items()
                   if any(d.get("policy") == p for d in data)]
        ax.legend(handles=patches, fontsize=8, loc="lower right")
        plt.tight_layout()
        path = os.path.join(self.results_dir, f"{prefix}_throughput.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def _plot_latency(self, data: List[Dict], prefix: str) -> str:
        """Bar chart of average latency per policy."""
        from collections import defaultdict
        pol_lats = defaultdict(list)
        for d in data:
            lat = d.get("avg_latency_us")
            if lat is not None:
                pol_lats[d.get("policy", "")].append(float(lat))

        fig, ax = plt.subplots(figsize=(9, 5))
        policies = sorted(pol_lats.keys())
        means = [np.mean(pol_lats[p]) for p in policies]
        stds = [np.std(pol_lats[p]) for p in policies]
        colors = [POLICY_COLORS.get(p, "#888") for p in policies]
        bars = ax.bar(policies, means, yerr=stds, color=colors,
                      alpha=0.85, capsize=5)
        ax.set_ylabel("Average Latency (µs)")
        ax.set_title("Average Access Latency by Policy\n(lower is better)")
        ax.set_xticks(range(len(policies)))
        ax.set_xticklabels(policies, rotation=15, ha="right")
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.5,
                    f"{mean:.1f}", ha="center", va="bottom", fontsize=8)
        plt.tight_layout()
        path = os.path.join(self.results_dir, f"{prefix}_latency.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def _plot_adaptability(self, data: List[Dict], prefix: str) -> str:
        """Bar chart of adaptability score (changing_hotspot hit rate)."""
        ch_data = [d for d in data if d.get("workload") == "changing_hotspot"]
        if not ch_data:
            ch_data = data  # fall back to all

        fig, ax = plt.subplots(figsize=(9, 5))
        policies = [d.get("policy", "") for d in ch_data]
        scores = [d.get("adaptability_score") or d.get("hit_rate") or 0
                  for d in ch_data]
        colors = [POLICY_COLORS.get(p, "#888") for p in policies]
        bars = ax.bar(range(len(policies)), scores, color=colors, alpha=0.85)
        ax.set_xticks(range(len(policies)))
        ax.set_xticklabels(policies, rotation=15, ha="right")
        ax.set_ylabel("Adaptability Score (hit rate on 2nd half)")
        ax.set_title("Policy Adaptability on Changing-Hotspot Workload")
        ax.set_ylim(0, 1.1)
        for bar, s in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01, f"{s:.3f}",
                    ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        path = os.path.join(self.results_dir, f"{prefix}_adaptability.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def _plot_radar(self, data: List[Dict], prefix: str) -> str:
        """Multi-metric spider / radar chart per policy."""
        from collections import defaultdict
        metrics = ["hit_rate", "adaptability_score", "throughput_norm",
                   "latency_inv_norm", "miss_rate_inv"]
        labels = ["Hit Rate", "Adaptability", "Throughput\n(norm)",
                  "Low Latency\n(norm)", "Low Miss\nRate"]

        pol_data = defaultdict(list)
        for d in data:
            pol_data[d.get("policy", "unknown")].append(d)

        # Normalize throughput and latency across all results
        all_tput = [d.get("throughput_rps") or 0 for d in data]
        all_lat  = [d.get("avg_latency_us") or 1 for d in data]
        max_tput = max(all_tput) or 1
        max_lat  = max(all_lat)  or 1

        angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(8, 8),
                               subplot_kw={"projection": "polar"})

        for pol, records in pol_data.items():
            hr   = np.mean([r.get("hit_rate") or 0 for r in records])
            adp  = np.mean([r.get("adaptability_score") or hr for r in records])
            tput = np.mean([r.get("throughput_rps") or 0 for r in records]) / max_tput
            lat  = 1.0 - (np.mean([r.get("avg_latency_us") or max_lat
                                   for r in records]) / max_lat)
            mr   = 1.0 - np.mean([r.get("miss_rate") or (1-hr) for r in records])

            vals = [hr, adp, tput, lat, mr]
            vals += vals[:1]
            color = POLICY_COLORS.get(pol, "#888")
            ax.plot(angles, vals, color=color, linewidth=2, label=pol)
            ax.fill(angles, vals, color=color, alpha=0.1)

        ax.set_thetagrids(np.degrees(angles[:-1]), labels)
        ax.set_ylim(0, 1)
        ax.set_title("Policy Performance Radar\n(outer = better)", pad=20)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
        plt.tight_layout()
        path = os.path.join(self.results_dir, f"{prefix}_radar.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def print_summary_table(self, data: List[Dict]) -> None:
        """Pretty-print a summary table to stdout."""
        cols = ["policy", "workload", "hit_rate", "miss_rate",
                "throughput_rps", "avg_latency_us", "adaptability_score"]
        col_w = [18, 20, 10, 10, 15, 16, 20]
        header = "  ".join(c.ljust(w) for c, w in zip(cols, col_w))
        print("\n" + "="*len(header))
        print("BENCHMARK RESULTS SUMMARY")
        print("="*len(header))
        print(header)
        print("-"*len(header))
        for d in data:
            row = []
            for c, w in zip(cols, col_w):
                val = d.get(c)
                if isinstance(val, float):
                    row.append(f"{val:.4f}".ljust(w))
                else:
                    row.append(str(val or "").ljust(w))
            print("  ".join(row))
        print("="*len(header))
