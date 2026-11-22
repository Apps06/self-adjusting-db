"""
Online Reuse Predictor
======================
Uses Stochastic Gradient Descent (Passive-Aggressive classifier) to
predict whether a page will be reused within the next N accesses.

This is an *online* learner — it updates after every cache decision,
making it suitable for streaming/continuous workloads without
periodic retraining.

Label: 1 if the page was accessed again within `horizon` steps, 0 otherwise.
"""

import numpy as np
from typing import Dict, Optional, Tuple
from collections import deque


class OnlineReusePredictor:
    """
    Passive-Aggressive online learner for page reuse prediction.

    Parameters
    ----------
    n_features : int
        Number of input features (must match PageFeatureExtractor output).
    horizon : int
        Number of future accesses within which a reuse counts as "positive".
    C : float
        Aggressiveness parameter for PA-I update rule.
    """

    def __init__(self, n_features: int = 8, horizon: int = 50, C: float = 1.0):
        self.n_features = n_features
        self.horizon = horizon
        self.C = C
        self._weights = np.zeros(n_features, dtype=np.float64)
        self._bias = 0.0
        self._n_updates = 0
        self._pending: deque = deque()   # (page_id, features, clock_at_access)
        self._global_clock: int = 0
        self._future_buffer: deque = deque(maxlen=horizon)
        self._correct = 0
        self._total = 0

    def _predict_raw(self, features: np.ndarray) -> float:
        """Signed margin score."""
        return float(np.dot(self._weights, features) + self._bias)

    def predict_hotness(self, features: np.ndarray) -> float:
        """Return predicted reuse probability in [0, 1]."""
        margin = self._predict_raw(features)
        # Sigmoid activation
        return 1.0 / (1.0 + np.exp(-margin))

    def observe_access(self, page_id: int, features: Optional[np.ndarray],
                       clock: int) -> None:
        """
        Call on every access.  Schedules a label assignment `horizon` steps later.
        Also resolves pending labels for pages accessed before this point.
        """
        self._global_clock = clock
        self._future_buffer.append(page_id)

        # Resolve pending labels
        resolved = []
        for entry in list(self._pending):
            pid, feat, entry_clock = entry
            if clock - entry_clock >= self.horizon:
                # Determine label: was pid accessed in [entry_clock, entry_clock+horizon]?
                label = 1.0 if pid in self._future_buffer else 0.0
                self._pa_update(feat, label)
                resolved.append(entry)

        for entry in resolved:
            try:
                self._pending.remove(entry)
            except ValueError:
                pass

        if features is not None:
            self._pending.append((page_id, features, clock))

    def _pa_update(self, features: np.ndarray, label: float) -> None:
        """Passive-Aggressive I update."""
        y = 2.0 * label - 1.0   # convert to {-1, +1}
        margin = y * self._predict_raw(features)
        if margin < 1.0:
            loss = 1.0 - margin
            norm_sq = np.dot(features, features) + 1.0  # +1 for bias
            lr = min(self.C, loss / norm_sq)
            self._weights += lr * y * features
            self._bias += lr * y
            self._n_updates += 1

        pred = 1.0 if self._predict_raw(features) >= 0 else 0.0
        actual = 1.0 if label >= 0.5 else 0.0
        if pred == actual:
            self._correct += 1
        self._total += 1

    def get_stats(self) -> Dict:
        return {
            "predictor": "online_pa",
            "n_updates": self._n_updates,
            "accuracy": self._correct / max(1, self._total),
            "pending_labels": len(self._pending),
        }
