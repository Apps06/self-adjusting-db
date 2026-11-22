"""
Random Forest Reuse Predictor
==============================
Batch-trained Random Forest classifier for page-reuse prediction.
Retrained periodically (every `retrain_interval` accesses) using the
accumulated labeled access history.

Provides a stable, interpretable baseline for the online learner.
Also exposes feature importances for analysis.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class RFReusePredictor:
    """
    Random Forest-based page reuse predictor with periodic retraining.

    Parameters
    ----------
    n_features : int
        Number of input features.
    horizon : int
        Future-access window for positive label assignment.
    retrain_interval : int
        Number of labeled samples to accumulate before retraining.
    n_estimators : int
        Number of trees in the random forest.
    """

    def __init__(self, n_features: int = 8, horizon: int = 100,
                 retrain_interval: int = 500, n_estimators: int = 20):
        if not SKLEARN_AVAILABLE:
            raise RuntimeError("scikit-learn is required for RFReusePredictor")
        self.n_features = n_features
        self.horizon = horizon
        self.retrain_interval = retrain_interval

        self._model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=6,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=1,
            random_state=42,
        )
        self._scaler = StandardScaler()
        self._is_fitted = False

        # Training buffer
        self._X_buf: List[np.ndarray] = []
        self._y_buf: List[int] = []
        self._pending: deque = deque()   # (page_id, features, clock)
        self._future_buf: deque = deque(maxlen=horizon)   # rolling window of recent accesses
        self._future_buf: deque = deque(maxlen=horizon)   # rolling window of recent accesses
        self._global_clock: int = 0
        self._n_retrains: int = 0
        self._accuracy: float = 0.0

        # Fallback: simple frequency-based score when model not fitted
        self._freq: Dict[int, int] = {}

    def predict_hotness(self, page_id: int,
                        features: Optional[np.ndarray]) -> float:
        """Return predicted reuse probability in [0, 1]."""
        if not self._is_fitted or features is None:
            # Fallback: normalised frequency
            freq = self._freq.get(page_id, 0)
            return min(freq / 100.0, 1.0)

        X = features.reshape(1, -1)
        try:
            X_scaled = self._scaler.transform(X)
            prob = self._model.predict_proba(X_scaled)[0]
            # Class 1 probability
            classes = list(self._model.classes_)
            return float(prob[classes.index(1)] if 1 in classes else 0.0)
        except Exception:
            return 0.5

    def observe_access(self, page_id: int, features: Optional[np.ndarray],
                       clock: int) -> None:
        self._global_clock = clock
        self._future_buf.append(page_id)
        self._freq[page_id] = self._freq.get(page_id, 0) + 1

        # Resolve labels — drain from left (oldest first)
        while self._pending:
            pid, feat, entry_clock = self._pending[0]
            if clock - entry_clock >= self.horizon:
                self._pending.popleft()
                label = 1 if pid in self._future_buf else 0
                self._X_buf.append(feat)
                self._y_buf.append(label)
            else:
                break

        if features is not None:
            self._pending.append((page_id, features, clock))

        # Retrain if enough samples
        if len(self._y_buf) >= self.retrain_interval:
            self._retrain()

    def _retrain(self) -> None:
        X = np.array(self._X_buf)
        y = np.array(self._y_buf)
        if len(np.unique(y)) < 2:
            return  # need both classes
        X_scaled = self._scaler.fit_transform(X)
        self._model.fit(X_scaled, y)
        self._is_fitted = True
        self._n_retrains += 1

        # Compute training accuracy
        preds = self._model.predict(X_scaled)
        self._accuracy = float(np.mean(preds == y))

        # Keep last retrain_interval samples (sliding window)
        keep = self.retrain_interval
        self._X_buf = self._X_buf[-keep:]
        self._y_buf = self._y_buf[-keep:]

    @property
    def feature_importances(self) -> Optional[np.ndarray]:
        if self._is_fitted:
            return self._model.feature_importances_
        return None

    def get_stats(self) -> Dict:
        return {
            "predictor": "random_forest",
            "is_fitted": self._is_fitted,
            "n_retrains": self._n_retrains,
            "training_accuracy": self._accuracy,
            "training_samples": len(self._y_buf),
        }
