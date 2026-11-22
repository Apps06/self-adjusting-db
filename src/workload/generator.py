"""
Synthetic Workload Generator
=============================
Generates page-access traces with configurable patterns:

  random           – Uniform random across the page universe
  sequential       – Sequential scan; cache-hostile (thrashes LRU)
  zipfian          – Zipf-distributed accesses (skewed, realistic OLTP)
  hot_page         – Small hot set (10% of universe, 90% of accesses)
  changing_hotspot – Hot set shifts periodically (tests adaptability)

Each generator yields (page_id, table_name, access_type) tuples.
"""

import random
import math
from typing import Iterator, Tuple, List


AccessEvent = Tuple[int, str, str]  # (page_id, table_name, access_type)


class WorkloadGenerator:
    """Generates synthetic page access traces."""

    def __init__(self,
                 n_pages: int = 10000,
                 n_requests: int = 100000,
                 seed: int = 42,
                 tables: List[str] = None):
        self.n_pages = n_pages
        self.n_requests = n_requests
        self.seed = seed
        self.tables = tables or ["orders", "products", "customers",
                                 "inventory", "logs"]
        self._rng = random.Random(seed)

    def _rand_table(self) -> str:
        return self._rng.choice(self.tables)

    def _rand_access_type(self) -> str:
        return self._rng.choices(["read", "write"], weights=[0.8, 0.2])[0]

    # ------------------------------------------------------------------
    # Workload types
    # ------------------------------------------------------------------

    def random(self) -> Iterator[AccessEvent]:
        """Uniform random across all pages."""
        for _ in range(self.n_requests):
            yield (self._rng.randint(0, self.n_pages - 1),
                   self._rand_table(),
                   self._rand_access_type())

    def sequential(self) -> Iterator[AccessEvent]:
        """Sequential scan — repeats if n_requests > n_pages."""
        for i in range(self.n_requests):
            yield (i % self.n_pages, self._rand_table(), "read")

    def zipfian(self, alpha: float = 1.1) -> Iterator[AccessEvent]:
        """Zipf-distributed accesses; alpha > 1 gives realistic skew."""
        # Pre-compute CDF
        probs = [1.0 / (i ** alpha) for i in range(1, self.n_pages + 1)]
        total = sum(probs)
        cdf = []
        cum = 0.0
        for p in probs:
            cum += p / total
            cdf.append(cum)

        for _ in range(self.n_requests):
            r = self._rng.random()
            lo, hi = 0, len(cdf) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if cdf[mid] < r:
                    lo = mid + 1
                else:
                    hi = mid
            yield (lo, self._rand_table(), self._rand_access_type())

    def hot_page(self,
                 hot_fraction: float = 0.1,
                 hot_access_prob: float = 0.9) -> Iterator[AccessEvent]:
        """
        A small 'hot set' receives most accesses.
        hot_fraction   – fraction of pages in the hot set
        hot_access_prob – probability that any given access goes to the hot set
        """
        n_hot = max(1, int(self.n_pages * hot_fraction))
        hot_pages = list(range(n_hot))
        cold_pages = list(range(n_hot, self.n_pages))

        for _ in range(self.n_requests):
            if self._rng.random() < hot_access_prob:
                pid = self._rng.choice(hot_pages)
            else:
                pid = self._rng.choice(cold_pages) if cold_pages else self._rng.randint(0, self.n_pages - 1)
            yield (pid, self._rand_table(), self._rand_access_type())

    def changing_hotspot(self,
                         n_phases: int = 5,
                         hot_fraction: float = 0.1,
                         hot_access_prob: float = 0.85) -> Iterator[AccessEvent]:
        """
        Hot set shifts to a different region every phase.
        This workload is key for testing cache adaptability.
        """
        n_hot = max(1, int(self.n_pages * hot_fraction))
        phase_len = self.n_requests // n_phases
        emitted = 0

        for phase in range(n_phases):
            # Choose a new non-overlapping hot set
            phase_start = (phase * n_hot * 2) % (self.n_pages - n_hot)
            hot_pages = list(range(phase_start, phase_start + n_hot))
            cold_pages = [p for p in range(self.n_pages) if p not in set(hot_pages)]

            count = phase_len if phase < n_phases - 1 else (self.n_requests - emitted)
            for _ in range(count):
                if self._rng.random() < hot_access_prob:
                    pid = self._rng.choice(hot_pages)
                else:
                    pid = self._rng.choice(cold_pages) if cold_pages else self._rng.randint(0, self.n_pages - 1)
                yield (pid, self._rand_table(), self._rand_access_type())
                emitted += 1

    def mixed(self, phases: List[str] = None) -> Iterator[AccessEvent]:
        """
        Interleaved workload mixing multiple patterns.
        phases: list of workload names to cycle through.
        """
        phases = phases or ["zipfian", "sequential", "hot_page", "changing_hotspot"]
        generators = {
            "random": self.random,
            "sequential": self.sequential,
            "zipfian": self.zipfian,
            "hot_page": self.hot_page,
            "changing_hotspot": self.changing_hotspot,
        }
        phase_len = self.n_requests // len(phases)
        # Save and restore n_requests
        orig = self.n_requests
        self.n_requests = phase_len
        for pname in phases:
            gen_fn = generators.get(pname, self.random)
            yield from gen_fn()
        self.n_requests = orig

    def get_trace(self, workload: str, **kwargs) -> List[AccessEvent]:
        """Return a full materialized trace list."""
        gen_map = {
            "random":            self.random,
            "sequential":        self.sequential,
            "zipfian":           self.zipfian,
            "hot_page":          self.hot_page,
            "changing_hotspot":  self.changing_hotspot,
            "mixed":             self.mixed,
        }
        if workload not in gen_map:
            raise ValueError(f"Unknown workload: {workload}. "
                             f"Choose from {list(gen_map.keys())}")
        fn = gen_map[workload]
        return list(fn(**kwargs))
