"""
Mathematical and statistical calculation utilities.

Provides functions for weighted averaging, exponential smoothing,
moving averages, volatility calculations, and signal normalization.
"""

from __future__ import annotations

import math
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple


def weighted_average(
    values: List[float],
    weights: List[float],
) -> float:
    """Calculate weighted average of values."""
    if not values or not weights:
        return 0.0
    if len(values) != len(weights):
        raise ValueError("Values and weights must have the same length")

    total_weight = sum(weights)
    if total_weight == 0:
        return 0.0
    return sum(v * w for v, w in zip(values, weights)) / total_weight


def exponential_moving_average(
    data: List[float],
    span: int = 20,
) -> List[float]:
    """Calculate exponential moving average."""
    if not data:
        return []
    alpha = 2.0 / (span + 1)
    ema = [data[0]]
    for i in range(1, len(data)):
        ema.append(alpha * data[i] + (1 - alpha) * ema[-1])
    return ema


def simple_moving_average(
    data: List[float],
    window: int = 10,
) -> List[float]:
    """Calculate simple moving average."""
    if not data or window <= 0:
        return []
    result: List[float] = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        window_data = data[start:i + 1]
        result.append(sum(window_data) / len(window_data))
    return result


def calculate_momentum(
    data: List[float],
    period: int = 5,
) -> List[float]:
    """Calculate momentum (rate of change) over a period."""
    if len(data) <= period:
        return [0.0] * len(data)
    momentum = [0.0] * period
    for i in range(period, len(data)):
        if data[i - period] != 0:
            momentum.append((data[i] - data[i - period]) / abs(data[i - period]))
        else:
            momentum.append(0.0)
    return momentum


def calculate_volatility(
    data: List[float],
    window: int = 10,
) -> List[float]:
    """Calculate rolling volatility (standard deviation)."""
    if not data:
        return []
    result: List[float] = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        window_data = data[start:i + 1]
        if len(window_data) < 2:
            result.append(0.0)
            continue
        mean = sum(window_data) / len(window_data)
        variance = sum((x - mean) ** 2 for x in window_data) / (len(window_data) - 1)
        result.append(math.sqrt(variance))
    return result


def time_decay_weight(
    timestamp: datetime,
    half_life_hours: float = 12.0,
    reference_time: Optional[datetime] = None,
) -> float:
    """Calculate time-decay weight using exponential decay function."""
    if reference_time is None:
        reference_time = datetime.now(timezone.utc)

    # Ensure both are timezone-aware
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    if reference_time.tzinfo is None:
        reference_time = reference_time.replace(tzinfo=timezone.utc)

    age_hours = (reference_time - timestamp).total_seconds() / 3600.0
    if age_hours < 0:
        age_hours = 0

    decay_constant = math.log(2) / half_life_hours
    return math.exp(-decay_constant * age_hours)


def normalize_score(
    value: float,
    min_val: float = 0.0,
    max_val: float = 100.0,
    target_min: float = -1.0,
    target_max: float = 1.0,
) -> float:
    """Normalize a value from one range to another."""
    if max_val == min_val:
        return (target_min + target_max) / 2.0
    # Clamp to input range
    clamped = max(min_val, min(max_val, value))
    # Linear interpolation
    normalized = (clamped - min_val) / (max_val - min_val)
    # Map to target range
    return target_min + normalized * (target_max - target_min)


def sigmoid(x: float, k: float = 1.0, x0: float = 0.0) -> float:
    """Sigmoid function for smooth normalization."""
    try:
        return 1.0 / (1.0 + math.exp(-k * (x - x0)))
    except OverflowError:
        return 0.0 if x < x0 else 1.0


def tanh_normalize(value: float, scale: float = 1.0) -> float:
    """Normalize using hyperbolic tangent to [-1, 1]."""
    return math.tanh(value * scale)


def clamp(value: float, min_val: float = -1.0, max_val: float = 1.0) -> float:
    """Clamp a value to the given range."""
    return max(min_val, min(max_val, value))


def calculate_composite_score(
    scores: Dict[str, float],
    weights: Dict[str, float],
    normalize: bool = True,
) -> float:
    """Calculate composite score from multiple weighted components."""
    if not scores or not weights:
        return 0.0

    total_weight = 0.0
    weighted_sum = 0.0

    for key, score in scores.items():
        weight = weights.get(key, 0.0)
        weighted_sum += score * weight
        total_weight += weight

    if total_weight == 0:
        return 0.0

    composite = weighted_sum / total_weight
    if normalize:
        composite = clamp(composite)
    return composite


def exponential_smoothing(
    data: List[float],
    alpha: float = 0.3,
) -> List[float]:
    """Apply exponential smoothing to a time series."""
    if not data:
        return []
    result = [data[0]]
    for i in range(1, len(data)):
        smoothed = alpha * data[i] + (1 - alpha) * result[-1]
        result.append(smoothed)
    return result


def calculate_rsi(
    data: List[float],
    period: int = 14,
) -> List[float]:
    """Calculate Relative Strength Index adapted for sentiment."""
    if len(data) < 2:
        return [50.0] * len(data)

    rsi_values: List[float] = [50.0]  # First value is neutral

    for i in range(1, len(data)):
        changes = []
        start = max(0, i - period)
        for j in range(start + 1, i + 1):
            changes.append(data[j] - data[j - 1])

        if not changes:
            rsi_values.append(50.0)
            continue

        gains = [c for c in changes if c > 0]
        losses = [-c for c in changes if c < 0]

        avg_gain = sum(gains) / period if gains else 0
        avg_loss = sum(losses) / period if losses else 0.001

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        rsi_values.append(rsi)

    return rsi_values


def calculate_bollinger_bands(
    data: List[float],
    window: int = 20,
    num_std: float = 2.0,
) -> Dict[str, List[float]]:
    """Calculate Bollinger Bands for sentiment data."""
    sma = simple_moving_average(data, window)
    upper: List[float] = []
    lower: List[float] = []
    bandwidth: List[float] = []

    for i in range(len(data)):
        start = max(0, i - window + 1)
        window_data = data[start:i + 1]
        if len(window_data) < 2:
            upper.append(sma[i])
            lower.append(sma[i])
            bandwidth.append(0.0)
        else:
            mean = sma[i]
            std = math.sqrt(sum((x - mean) ** 2 for x in window_data) / (len(window_data) - 1))
            upper.append(mean + num_std * std)
            lower.append(mean - num_std * std)
            bandwidth.append(2 * num_std * std)

    return {
        "middle": sma,
        "upper": upper,
        "lower": lower,
        "bandwidth": bandwidth,
    }


def zscore(value: float, mean: float, std: float) -> float:
    """Calculate z-score for a value."""
    if std == 0:
        return 0.0
    return (value - mean) / std


def percentile_rank(values: List[float], target: float) -> float:
    """Calculate percentile rank of a target value in a list."""
    if not values:
        return 50.0
    below = sum(1 for v in values if v < target)
    return (below / len(values)) * 100.0


def calculate_entropy(probabilities: List[float]) -> float:
    """Calculate Shannon entropy of a probability distribution."""
    entropy = 0.0
    for p in probabilities:
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


def rolling_correlation(
    series_a: List[float],
    series_b: List[float],
    window: int = 10,
) -> List[float]:
    """Calculate rolling correlation between two series."""
    if len(series_a) != len(series_b):
        raise ValueError("Series must have the same length")

    result: List[float] = []
    for i in range(len(series_a)):
        start = max(0, i - window + 1)
        a_window = series_a[start:i + 1]
        b_window = series_b[start:i + 1]
        n = len(a_window)

        if n < 2:
            result.append(0.0)
            continue

        mean_a = sum(a_window) / n
        mean_b = sum(b_window) / n

        cov = sum((a - mean_a) * (b - mean_b) for a, b in zip(a_window, b_window)) / (n - 1)
        std_a = math.sqrt(sum((a - mean_a) ** 2 for a in a_window) / (n - 1))
        std_b = math.sqrt(sum((b - mean_b) ** 2 for b in b_window) / (n - 1))

        if std_a == 0 or std_b == 0:
            result.append(0.0)
        else:
            result.append(cov / (std_a * std_b))

    return result


def detect_anomalies(
    data: List[float],
    threshold: float = 2.0,
) -> List[bool]:
    """Detect anomalies using z-score method."""
    if len(data) < 3:
        return [False] * len(data)

    mean = sum(data) / len(data)
    std = math.sqrt(sum((x - mean) ** 2 for x in data) / (len(data) - 1))

    if std == 0:
        return [False] * len(data)

    return [abs(zscore(v, mean, std)) > threshold for v in data]
