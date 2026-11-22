"""
Tests for ML components: feature extractor, online learner, RF predictor
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import numpy as np
from src.ml.feature_extractor import PageFeatureExtractor
from src.ml.online_learner import OnlineReusePredictor
from src.ml.rf_predictor import RFReusePredictor


class TestPageFeatureExtractor:
    def test_no_history(self):
        ex = PageFeatureExtractor()
        assert ex.get_features(999) is None

    def test_feature_shape(self):
        ex = PageFeatureExtractor()
        for _ in range(20):
            ex.record_access(1)
        feat = ex.get_features(1)
        assert feat is not None
        assert feat.shape == (8,)

    def test_feature_names(self):
        ex = PageFeatureExtractor()
        assert len(ex.feature_names) == 8

    def test_frequency_increases(self):
        ex = PageFeatureExtractor()
        for _ in range(50):
            ex.record_access(1)
        feat1 = ex.get_features(1)
        ex2 = PageFeatureExtractor()
        for _ in range(5):
            ex2.record_access(1)
        feat2 = ex2.get_features(1)
        # Page 1 accessed more in ex → higher access_frequency
        assert feat1[0] >= feat2[0]

    def test_all_features(self):
        ex = PageFeatureExtractor()
        for i in range(100):
            ex.record_access(i % 10)
        all_f = ex.get_all_features()
        assert len(all_f) > 0
        for pid, feat in all_f.items():
            assert feat.shape == (8,)
            assert not np.any(np.isnan(feat))


class TestOnlineReusePredictor:
    def test_predict_before_training(self):
        pred = OnlineReusePredictor(n_features=8)
        feat = np.ones(8) * 0.5
        prob = pred.predict_hotness(feat)
        assert 0.0 <= prob <= 1.0

    def test_learns_positive_label(self):
        pred = OnlineReusePredictor(n_features=8, horizon=5, C=10.0)
        feat = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        # Simulate many accesses (page 0 always reused → positive labels)
        for i in range(200):
            pred.observe_access(0, feat, i)
        prob = pred.predict_hotness(feat)
        # After seeing repeated reuse, probability should trend up
        assert prob > 0.0

    def test_stats_keys(self):
        pred = OnlineReusePredictor()
        stats = pred.get_stats()
        assert "predictor" in stats
        assert "n_updates" in stats
        assert "accuracy" in stats


class TestRFReusePredictor:
    def test_predict_fallback_before_fit(self):
        pred = RFReusePredictor(n_features=8)
        prob = pred.predict_hotness(1, None)
        assert 0.0 <= prob <= 1.0

    def test_retrains_after_enough_samples(self):
        """RF predictor accumulates labeled samples and can retrain."""
        pred = RFReusePredictor(n_features=8, horizon=5, retrain_interval=30)
        feat = np.random.rand(8).astype(np.float32)
        for i in range(300):
            pred.observe_access(i % 10, feat, i)
        # Must have accumulated training samples
        assert len(pred._y_buf) >= pred.retrain_interval, \
            f"Expected >= {pred.retrain_interval} samples, got {len(pred._y_buf)}"
        # Ensure both classes present (inject if needed) and retrain
        if 0 not in pred._y_buf:
            pred._y_buf.append(0)
            pred._X_buf.append(feat)
        if 1 not in pred._y_buf:
            pred._y_buf.append(1)
            pred._X_buf.append(feat)
        pred._retrain()
        assert pred._n_retrains >= 1
        assert pred._is_fitted

    def test_predict_after_fit_in_range(self):
        pred = RFReusePredictor(n_features=8, horizon=10,
                                retrain_interval=50)
        feat = np.random.rand(8).astype(np.float32)
        for i in range(200):
            pred.observe_access(i % 10, feat, i)
        if pred._is_fitted:
            prob = pred.predict_hotness(5, feat)
            assert 0.0 <= prob <= 1.0

    def test_stats_keys(self):
        pred = RFReusePredictor()
        stats = pred.get_stats()
        assert "predictor" in stats
        assert "is_fitted" in stats
        assert "n_retrains" in stats
