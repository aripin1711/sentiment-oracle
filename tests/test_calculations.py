"""Tests for mathematical and statistical calculation utilities."""

import math
from datetime import datetime, timedelta, timezone

import pytest

from src.utils.calculations import (
    calculate_bollinger_bands,
    calculate_composite_score,
    calculate_entropy,
    calculate_momentum,
    calculate_rsi,
    calculate_volatility,
    clamp,
    detect_anomalies,
    exponential_moving_average,
    exponential_smoothing,
    normalize_score,
    percentile_rank,
    rolling_correlation,
    sigmoid,
    simple_moving_average,
    tanh_normalize,
    time_decay_weight,
    weighted_average,
    zscore,
)


class TestWeightedAverage:
    def test_basic(self):
        assert weighted_average([1.0, 2.0], [0.5, 0.5]) == pytest.approx(1.5)

    def test_single_value(self):
        assert weighted_average([3.0], [1.0]) == pytest.approx(3.0)

    def test_empty(self):
        assert weighted_average([], []) == 0.0

    def test_mismatched_lengths(self):
        with pytest.raises(ValueError):
            weighted_average([1.0], [1.0, 2.0])

    def test_zero_weights(self):
        assert weighted_average([1.0, 2.0], [0.0, 0.0]) == 0.0


class TestMovingAverages:
    def test_ema_basic(self):
        data = [10.0, 11.0, 12.0, 11.0, 13.0]
        ema = exponential_moving_average(data, span=3)
        assert len(ema) == len(data)
        assert ema[0] == 10.0  # First value unchanged

    def test_ema_empty(self):
        assert exponential_moving_average([]) == []

    def test_sma_basic(self):
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        sma = simple_moving_average(data, window=3)
        assert len(sma) == len(data)
        assert sma[2] == pytest.approx(2.0)  # avg of 1,2,3

    def test_sma_empty(self):
        assert simple_moving_average([]) == []

    def test_sma_single_element(self):
        sma = simple_moving_average([5.0], window=3)
        assert sma == [5.0]


class TestMomentum:
    def test_basic_momentum(self):
        data = [10.0, 12.0, 14.0, 11.0, 15.0, 18.0, 20.0]
        mom = calculate_momentum(data, period=3)
        assert len(mom) == len(data)
        assert mom[0] == 0.0  # First `period` values are 0

    def test_insufficient_data(self):
        data = [1.0, 2.0]
        mom = calculate_momentum(data, period=5)
        assert all(m == 0.0 for m in mom)


class TestVolatility:
    def test_basic_volatility(self):
        data = [10.0, 12.0, 11.0, 13.0, 12.0, 14.0, 13.0]
        vol = calculate_volatility(data, window=5)
        assert len(vol) == len(data)
        assert vol[0] == 0.0  # Single element window

    def test_empty_data(self):
        assert calculate_volatility([]) == []


class TestTimeDecayWeight:
    def test_recent_timestamp(self):
        now = datetime.now(timezone.utc)
        weight = time_decay_weight(now, half_life_hours=12.0, reference_time=now)
        assert weight == pytest.approx(1.0)

    def test_old_timestamp(self):
        now = datetime.now(timezone.utc)
        old = now - timedelta(hours=12)
        weight = time_decay_weight(old, half_life_hours=12.0, reference_time=now)
        assert weight == pytest.approx(0.5, abs=0.01)

    def test_very_old_timestamp(self):
        now = datetime.now(timezone.utc)
        very_old = now - timedelta(hours=48)
        weight = time_decay_weight(very_old, half_life_hours=12.0, reference_time=now)
        assert weight < 0.1


class TestNormalizeScore:
    def test_basic_normalization(self):
        result = normalize_score(50, 0, 100, -1, 1)
        assert result == pytest.approx(0.0)

    def test_min_value(self):
        result = normalize_score(0, 0, 100, -1, 1)
        assert result == pytest.approx(-1.0)

    def test_max_value(self):
        result = normalize_score(100, 0, 100, -1, 1)
        assert result == pytest.approx(1.0)

    def test_equal_range(self):
        result = normalize_score(5, 5, 5, -1, 1)
        assert result == pytest.approx(0.0)


class TestSigmoid:
    def test_basic(self):
        assert sigmoid(0.0) == pytest.approx(0.5)

    def test_large_positive(self):
        assert sigmoid(10.0) > 0.99

    def test_large_negative(self):
        assert sigmoid(-10.0) < 0.01


class TestClamp:
    def test_within_range(self):
        assert clamp(0.5) == 0.5

    def test_above_max(self):
        assert clamp(2.0) == 1.0

    def test_below_min(self):
        assert clamp(-2.0) == -1.0


class TestCompositeScore:
    def test_basic(self):
        scores = {"a": 0.8, "b": 0.6}
        weights = {"a": 0.6, "b": 0.4}
        result = calculate_composite_score(scores, weights)
        assert -1.0 <= result <= 1.0

    def test_empty(self):
        assert calculate_composite_score({}, {}) == 0.0


class TestExponentialSmoothing:
    def test_basic(self):
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = exponential_smoothing(data, alpha=0.3)
        assert len(result) == len(data)
        assert result[0] == 1.0

    def test_empty(self):
        assert exponential_smoothing([]) == []


class TestRSI:
    def test_basic(self):
        data = [44, 44.34, 44.09, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64]
        rsi = calculate_rsi([float(x) for x in data], period=14)
        assert len(rsi) == len(data)
        assert all(0 <= v <= 100 for v in rsi)

    def test_insufficient_data(self):
        rsi = calculate_rsi([50.0])
        assert rsi == [50.0]


class TestBollingerBands:
    def test_basic(self):
        data = [float(i) for i in range(20)]
        bands = calculate_bollinger_bands(data, window=5)
        assert "middle" in bands
        assert "upper" in bands
        assert "lower" in bands
        assert len(bands["upper"]) == len(data)


class TestZscore:
    def test_basic(self):
        assert zscore(5.0, 5.0, 2.0) == 0.0
        assert zscore(7.0, 5.0, 2.0) == 1.0

    def test_zero_std(self):
        assert zscore(5.0, 5.0, 0.0) == 0.0


class TestPercentileRank:
    def test_basic(self):
        rank = percentile_rank([1, 2, 3, 4, 5], 3)
        assert rank == pytest.approx(40.0)

    def test_empty(self):
        assert percentile_rank([], 5) == 50.0


class TestEntropy:
    def test_uniform(self):
        ent = calculate_entropy([0.5, 0.5])
        assert ent == pytest.approx(1.0)

    def test_certain(self):
        ent = calculate_entropy([1.0, 0.0])
        assert ent == pytest.approx(0.0)


class TestRollingCorrelation:
    def test_perfect_correlation(self):
        series = [1.0, 2.0, 3.0, 4.0, 5.0]
        corr = rolling_correlation(series, series, window=5)
        assert corr[-1] == pytest.approx(1.0)

    def test_mismatched_lengths(self):
        with pytest.raises(ValueError):
            rolling_correlation([1.0, 2.0], [1.0], window=3)


class TestDetectAnomalies:
    def test_no_anomalies(self):
        data = [1.0, 1.1, 0.9, 1.05, 0.95]
        anomalies = detect_anomalies(data, threshold=3.0)
        assert not any(anomalies)

    def test_with_anomaly(self):
        data = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 500.0]
        anomalies = detect_anomalies(data, threshold=2.0)
        assert anomalies[-1] is True
