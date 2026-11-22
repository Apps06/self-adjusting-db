"""
Page Feature Extractor
======================
Converts raw page-access history into ML-ready feature vectors.

Features (per page):
  1. access_frequency       – total accesses / window_size
  2. recent_frequency       – accesses in last 100 requests / 100
  3. recency                – 1 / (1 + time_since_last_access)
  4. inter_access_variance  – variance of inter-access intervals (normalised)
  5. reuse_distance_mean    – mean reuse distance (normalised by pool size)
  6. reuse_distance_min     – minimum reuse distance seen
  7. access_rate_trend      – linear regression slope of access rate over windows
  8. is_hot                 – boolean: access_count > mean_count
"""

import math
import time
from collections import defaultdict, deque
from typing import Dict, List, Optional
import numpy as np


class PageAccessRecord:
    """Maintains a rolling access history for a single page."""

    def __init__(self, page_id: int, max_history: int = 500):
        self.page_id = page_id
        self.max_history = max_history
        self.access_times: deque = deque(maxlen=max_history)
        self.total_accesses: int = 0
        self.reuse_distances: deque = deque(maxlen=max_history)

    def record(self, timestamp: float, reuse_distance: int) -> None:
        self.access_times.append(timestamp)
        self.reuse_distances.append(reuse_distance)
        self.total_accesses += 1


class PageFeatureExtractor:
    """
    Maintains per-page access statistics and generates feature vectors
    for ML-based reuse prediction.
    """

    def __init__(self, pool_size: int = 256, window: int = 1000):
        self.pool_size = pool_size
        self.window = window
        self._records: Dict[int, PageAccessRecord] = {}
        self._global_clock: int = 0
        self._last_access_clock: Dict[int, int] = {}
        self._recent_window: deque = deque(maxlen=window)   # last N page_ids

    def record_access(self, page_id: int) -> None:
        """Call on every access before updating the cache."""
        self._global_clock += 1
        self._recent_window.append(page_id)

        # Compute reuse distance (position in recent window)
        reuse_dist = self._compute_reuse_distance(page_id)

        if page_id not in self._records:
            self._records[page_id] = PageAccessRecord(page_id)
        self._records[page_id].record(time.monotonic(), reuse_dist)
        self._last_access_clock[page_id] = self._global_clock

    def _compute_reuse_distance(self, page_id: int) -> int:
        """
        Reuse distance = number of distinct pages accessed since last access.
        Approximate: scan recent_window backward.
        """
        if page_id not in self._last_access_clock:
            return self.window   # never accessed = max distance
        last = self._last_access_clock[page_id]
        return min(self._global_clock - last, self.window)

    def get_features(self, page_id: int) -> Optional[np.ndarray]:
        """
        Return a feature vector for page_id, or None if no history.
        Feature order: [freq, recent_freq, recency, iav, rd_mean, rd_min,
                        trend, is_hot]
        """
        if page_id not in self._records:
            return None

        rec = self._records[page_id]
        now = time.monotonic()
        total_pages = max(len(self._records), 1)

        # 1. access_frequency
        freq = rec.total_accesses / max(self._global_clock, 1)

        # 2. recent_frequency (last 100 accesses in window)
        recent_100 = list(self._recent_window)[-100:]
        recent_freq = recent_100.count(page_id) / 100.0

        # 3. recency
        last_t = rec.access_times[-1] if rec.access_times else now
        recency = 1.0 / (1.0 + (now - last_t))

        # 4. inter-access variance
        times = list(rec.access_times)
        if len(times) >= 2:
            intervals = [times[i+1] - times[i] for i in range(len(times)-1)]
            iav = float(np.var(intervals)) if intervals else 0.0
            iav = math.tanh(iav)   # normalise to [0,1]
        else:
            iav = 0.0

        # 5. reuse_distance_mean
        rds = list(rec.reuse_distances)
        rd_mean = (np.mean(rds) / self.window) if rds else 1.0

        # 6. reuse_distance_min
        rd_min = (min(rds) / self.window) if rds else 1.0

        # 7. access_rate_trend (slope of access counts in 5 time windows)
        trend = self._access_trend(page_id)

        # 8. is_hot
        mean_count = sum(r.total_accesses for r in self._records.values()) / total_pages
        is_hot = 1.0 if rec.total_accesses > mean_count else 0.0

        return np.array([freq, recent_freq, recency, iav,
                         rd_mean, rd_min, trend, is_hot], dtype=np.float32)

    def _access_trend(self, page_id: int) -> float:
        """Linear trend of access rate over 5 equal windows."""
        if page_id not in self._records:
            return 0.0
        rec = self._records[page_id]
        times = list(rec.access_times)
        if len(times) < 5:
            return 0.0
        now = time.monotonic()
        window_dur = max(now - times[0], 1e-9) / 5
        counts = [0] * 5
        for t in times:
            bucket = min(int((t - times[0]) / window_dur), 4)
            counts[bucket] += 1
        x = np.arange(5, dtype=float)
        y = np.array(counts, dtype=float)
        # Simple slope via least squares
        slope = float(np.polyfit(x, y, 1)[0])
        return math.tanh(slope)   # normalise

    def get_all_features(self) -> Dict[int, np.ndarray]:
        """Return feature vectors for all known pages."""
        result = {}
        for pid in self._records:
            feat = self.get_features(pid)
            if feat is not None:
                result[pid] = feat
        return result

    @property
    def feature_names(self) -> List[str]:
        return ["access_frequency", "recent_frequency", "recency",
                "inter_access_variance", "reuse_distance_mean",
                "reuse_distance_min", "access_rate_trend", "is_hot"]
