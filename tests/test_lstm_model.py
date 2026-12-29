import pytest
import numpy as np
from src.forecasting.lstm_model import SimpleLSTMAnomalyDetector, LSTMConfig, AnomalyResult


def make_normal_window(seq_len=32, n_features=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0, scale=1.0, size=(seq_len, n_features)).astype(np.float32)


def make_anomaly_window(seq_len=32, n_features=5, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(loc=0, scale=1.0, size=(seq_len, n_features)).astype(np.float32)
    base[20:] += 15.0
    return base


def test_fit_and_predict_normal():
    config = LSTMConfig(seq_len=32, threshold_k=3.0)
    model = SimpleLSTMAnomalyDetector(config)
    normals = [make_normal_window(seed=i) for i in range(50)]
    model.fit(normals)
    result = model.predict(make_normal_window(seed=99))
    assert isinstance(result, AnomalyResult)
    assert result.is_anomaly is False
    assert 0 <= result.confidence <= 1


def test_fit_and_predict_anomaly():
    config = LSTMConfig(seq_len=32, threshold_k=2.0)
    model = SimpleLSTMAnomalyDetector(config)
    normals = [make_normal_window(seed=i) for i in range(50)]
    model.fit(normals)
    anomaly = make_anomaly_window(seed=0)
    result = model.predict(anomaly)
    assert isinstance(result, AnomalyResult)
    assert result.reconstruction_error > 0


def test_reconstruction_error_higher_for_anomaly():
    config = LSTMConfig(seq_len=32)
    model = SimpleLSTMAnomalyDetector(config)
    normals = [make_normal_window(seed=i) for i in range(30)]
    model.fit(normals)
    normal_error = model.predict(make_normal_window(seed=50)).reconstruction_error
    anomaly_error = model.predict(make_anomaly_window(seed=50)).reconstruction_error
    assert anomaly_error > normal_error


def test_sliding_windows_count():
    data = np.zeros((100, 5), dtype=np.float32)
    windows = SimpleLSTMAnomalyDetector.sliding_windows(data, seq_len=32, stride=1)
    assert len(windows) == 100 - 32 + 1


def test_sliding_windows_stride():
    data = np.zeros((100, 5), dtype=np.float32)
    windows = SimpleLSTMAnomalyDetector.sliding_windows(data, seq_len=32, stride=4)
    assert len(windows) == len(range(0, 100 - 32 + 1, 4))


def test_evaluate_metrics():
    config = LSTMConfig(seq_len=32, threshold_k=2.0)
    model = SimpleLSTMAnomalyDetector(config)
    normals = [make_normal_window(seed=i) for i in range(50)]
    model.fit(normals)

    test_normals = [make_normal_window(seed=i + 100) for i in range(10)]
    test_anomalies = [make_anomaly_window(seed=i + 200) for i in range(10)]
    seqs = test_normals + test_anomalies
    labels = [False] * 10 + [True] * 10

    metrics = model.evaluate(seqs, labels)
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["f1"] <= 1


def test_confidence_range():
    config = LSTMConfig(seq_len=32)
    model = SimpleLSTMAnomalyDetector(config)
    normals = [make_normal_window(seed=i) for i in range(30)]
    model.fit(normals)
    for seed in range(10):
        result = model.predict(make_normal_window(seed=seed + 100))
        assert 0.0 <= result.confidence <= 1.0
