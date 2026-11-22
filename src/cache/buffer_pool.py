"""
Buffer Pool Manager
===================
Wraps any cache policy with a full buffer-pool interface:
  - Page fetch / pin / unpin (simulated disk I/O)
  - Dirty-page tracking (write-back on eviction)
  - Latency simulation (memory access vs disk I/O)
  - Per-frame metadata for RDBMS logging
"""

import time
import random
from typing import Any, Dict, Optional


# Simulated latency constants (microseconds)
MEM_LATENCY_US   = 0.1      # ~100 ns
DISK_LATENCY_US  = 500.0    # ~500 µs (SSD-class)
DISK_STDDEV_US   = 50.0     # jitter


class PageFrame:
    """A single buffer pool frame holding one page."""
    __slots__ = ("page_id", "table_name", "page_type", "size_bytes",
                 "data", "dirty", "pin_count", "loaded_at", "last_accessed")

    def __init__(self, page_id: int, table_name: str = "default",
                 page_type: str = "data", size_bytes: int = 8192):
        self.page_id = page_id
        self.table_name = table_name
        self.page_type = page_type
        self.size_bytes = size_bytes
        self.data: Any = None
        self.dirty: bool = False
        self.pin_count: int = 0
        self.loaded_at: float = time.monotonic()
        self.last_accessed: float = time.monotonic()


class BufferPoolManager:
    """
    Buffer pool manager sitting above a cache policy.

    Parameters
    ----------
    cache : cache policy instance
        Any of ZipZipTreeCache, LRUKCache, ARCCache, WTinyLFUCache.
    simulate_io : bool
        If True, add simulated disk latency on cache misses.
    """

    def __init__(self, cache, simulate_io: bool = True):
        self.cache = cache
        self.simulate_io = simulate_io
        self._frames: Dict[int, PageFrame] = {}
        self._total_io_time_us: float = 0.0
        self._total_mem_time_us: float = 0.0
        self._disk_reads: int = 0
        self._disk_writes: int = 0

    def fetch_page(self, page_id: int, table_name: str = "default",
                   page_type: str = "data") -> PageFrame:
        """
        Fetch a page into the buffer pool (or return existing frame).
        Returns the frame; latency is accumulated internally.
        """
        t0 = time.monotonic()
        hit = self.cache.access(page_id)

        if hit:
            frame = self._frames[page_id]
            frame.last_accessed = time.monotonic()
            elapsed_us = (time.monotonic() - t0) * 1e6 + MEM_LATENCY_US
            self._total_mem_time_us += elapsed_us
        else:
            # Simulate disk I/O
            if self.simulate_io:
                latency = max(0, random.gauss(DISK_LATENCY_US, DISK_STDDEV_US))
                # time.sleep(latency * 1e-6)  # commented for speed in benchmarks
                self._total_io_time_us += latency
            self._disk_reads += 1

            frame = PageFrame(page_id, table_name, page_type)
            self._frames[page_id] = frame
            elapsed_us = (time.monotonic() - t0) * 1e6 + DISK_LATENCY_US
            self._total_io_time_us += elapsed_us

        return frame

    def pin_page(self, page_id: int) -> None:
        if page_id in self._frames:
            self._frames[page_id].pin_count += 1

    def unpin_page(self, page_id: int, is_dirty: bool = False) -> None:
        if page_id in self._frames:
            frame = self._frames[page_id]
            frame.pin_count = max(0, frame.pin_count - 1)
            if is_dirty:
                frame.dirty = True

    def flush_page(self, page_id: int) -> None:
        """Flush a dirty page (simulated write)."""
        if page_id in self._frames and self._frames[page_id].dirty:
            self._disk_writes += 1
            self._frames[page_id].dirty = False

    def get_pool_stats(self) -> Dict:
        return {
            **self.cache.get_stats(),
            "disk_reads": self._disk_reads,
            "disk_writes": self._disk_writes,
            "total_io_us": self._total_io_time_us,
            "total_mem_us": self._total_mem_time_us,
            "avg_access_latency_us": (
                (self._total_io_time_us + self._total_mem_time_us) /
                max(1, self.cache.hits + self.cache.misses)
            ),
        }
