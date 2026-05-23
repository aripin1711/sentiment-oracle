"""Tests for sentiment and signal data models."""

import math
from datetime import datetime, timedelta, timezone

import pytest

from src.models.sentiment import (
    DataSource,
    SentimentBatch,
    SentimentData,
    SentimentLabel,
    SentimentScore,
)
from src.models.signal import (
    RiskAssessment,
    RiskLevel,
    SignalMetrics,
    SignalStrength,
    SignalType,
    TradeSignal,
)


# ── SentimentLabel Tests ────────────────────────────────────────────

class TestSentimentLabel:
    def test_from_score_very_bullish(self):
        assert SentimentLabel.from_score(0.8) == SentimentLabel.VERY_BULLISH

    def test_from_score_bullish(self):
        assert SentimentLabel.from_score(0.3) == SentimentLabel.BULLISH

    def test_from_score_neutral(self):
        assert SentimentLabel.from_score(0.0) == SentimentLabel.NEUTRAL

    def test_from_score_bearish(self):
        assert SentimentLabel.from_score(-0.4) == SentimentLabel.BEARISH

    def test_from_score_very_bearish(self):
        assert SentimentLabel.from_score(-0.8) == SentimentLabel.VERY_BEARISH


# ── SentimentScore Tests ────────────────────────────────────────────

class TestSentimentScore:
    def test_creation_default(self):
        score = SentimentScore(score=0.5)
        assert score.score == 0.5
        assert score.confidence == 0.5
        assert score.label == SentimentLabel.BULLISH

    def test_auto_label_assignment(self, bullish_score):
        assert bullish_score.label == SentimentLabel.BULLISH

    def test_weighted_score(self, bullish_score):
        assert bullish_score.weighted_score == pytest.approx(bullish_score.score * bullish_score.confidence)

    def test_is_significant_true(self, bullish_score):
        assert bullish_score.is_significant is True

    def test_is_significant_false_low_confidence(self):
        score = SentimentScore(score=0.5, confidence=0.1)
        assert score.is_significant is False

    def test_is_significant_false_neutral(self):
        score = SentimentScore(score=0.05, confidence=0.9)
        assert score.is_significant is False

    def test_blend(self, bullish_score, bearish_score):
        blended = bullish_score.blend(bearish_score, weight=0.6)
        expected_score = bullish_score.score * 0.6 + bearish_score.score * 0.4
        assert blended.score == pytest.approx(expected_score, abs=0.01)

    def test_to_dict(self, bullish_score):
        d = bullish_score.to_dict()
        assert "score" in d
        assert "confidence" in d
        assert "label" in d
        assert d["label"] == "bullish"

    def test_score_bounds_validation(self):
        with pytest.raises(Exception):
            SentimentScore(score=1.5)

    def test_confidence_bounds_validation(self):
        with pytest.raises(Exception):
            SentimentScore(score=0.5, confidence=2.0)


# ── SentimentData Tests ─────────────────────────────────────────────

class TestSentimentData:
    def test_creation(self, sentiment_data_bullish):
        assert sentiment_data_bullish.asset == "BTC"
        assert sentiment_data_bullish.source == DataSource.RSS

    def test_asset_normalization(self):
        data = SentimentData(
            source=DataSource.RSS,
            asset="btc",
            score=SentimentScore(score=0.5),
        )
        assert data.asset == "BTC"

    def test_engagement_score_empty(self):
        data = SentimentData(source=DataSource.RSS, score=SentimentScore(score=0.0))
        assert data.engagement_score == 0.0

    def test_engagement_score_with_data(self, sentiment_data_bullish):
        score = sentiment_data_bullish.engagement_score
        assert 0.0 <= score <= 1.0
        assert score > 0

    def test_is_high_impact(self):
        data = SentimentData(
            source=DataSource.TWITTER,
            score=SentimentScore(score=0.6, confidence=0.8),
            engagement={"likes": 5000},
        )
        assert data.is_high_impact is True

    def test_to_storage_dict(self, sentiment_data_bullish):
        d = sentiment_data_bullish.to_storage_dict()
        assert d["source"] == "rss"
        assert d["asset"] == "BTC"
        assert "timestamp" in d


# ── SentimentBatch Tests ────────────────────────────────────────────

class TestSentimentBatch:
    def test_empty_batch(self):
        batch = SentimentBatch()
        assert len(batch) == 0
        assert batch.average_score == 0.0

    def test_add_and_len(self, sentiment_batch):
        assert len(sentiment_batch) == 3

    def test_average_score(self, sentiment_batch):
        avg = sentiment_batch.average_score
        assert -1.0 <= avg <= 1.0

    def test_average_confidence(self, sentiment_batch):
        avg_conf = sentiment_batch.average_confidence
        assert 0.0 <= avg_conf <= 1.0

    def test_weighted_average(self, sentiment_batch):
        wa = sentiment_batch.weighted_average
        assert -1.0 <= wa <= 1.0

    def test_standard_deviation(self, sentiment_batch):
        sd = sentiment_batch.standard_deviation
        assert sd >= 0.0

    def test_standard_deviation_single_item(self):
        batch = SentimentBatch()
        batch.add(SentimentData(source=DataSource.RSS, score=SentimentScore(score=0.5)))
        assert batch.standard_deviation == 0.0

    def test_bullish_ratio(self, sentiment_batch):
        ratio = sentiment_batch.bullish_ratio
        assert 0.0 <= ratio <= 1.0

    def test_filter_by_source(self, sentiment_batch):
        filtered = sentiment_batch.filter_by_source(DataSource.RSS)
        assert all(item.source == DataSource.RSS for item in filtered)

    def test_filter_by_asset(self, sentiment_batch):
        filtered = sentiment_batch.filter_by_asset("BTC")
        assert all(item.asset == "BTC" for item in filtered)

    def test_filter_significant(self, sentiment_batch):
        filtered = sentiment_batch.filter_significant()
        assert all(item.score.is_significant for item in filtered)

    def test_get_summary(self, sentiment_batch):
        summary = sentiment_batch.get_summary()
        assert "count" in summary
        assert summary["count"] == 3
        assert "sources" in summary

    def test_iteration(self, sentiment_batch):
        items = list(sentiment_batch)
        assert len(items) == 3


# ── SignalType Tests ────────────────────────────────────────────────

class TestSignalType:
    def test_is_buy(self):
        assert SignalType.STRONG_BUY.is_buy
        assert SignalType.BUY.is_buy
        assert SignalType.WEAK_BUY.is_buy
        assert not SignalType.HOLD.is_buy
        assert not SignalType.SELL.is_buy

    def test_is_sell(self):
        assert SignalType.STRONG_SELL.is_sell
        assert SignalType.SELL.is_sell
        assert SignalType.WEAK_SELL.is_sell
        assert not SignalType.BUY.is_sell

    def test_is_hold(self):
        assert SignalType.HOLD.is_hold
        assert not SignalType.BUY.is_hold

    def test_numeric_value(self):
        assert SignalType.STRONG_BUY.numeric_value == 3
        assert SignalType.HOLD.numeric_value == 0
        assert SignalType.STRONG_SELL.numeric_value == -3


# ── SignalStrength Tests ────────────────────────────────────────────

class TestSignalStrength:
    def test_from_confidence_levels(self):
        assert SignalStrength.from_confidence(0.95) == SignalStrength.VERY_STRONG
        assert SignalStrength.from_confidence(0.8) == SignalStrength.STRONG
        assert SignalStrength.from_confidence(0.6) == SignalStrength.MODERATE
        assert SignalStrength.from_confidence(0.4) == SignalStrength.WEAK
        assert SignalStrength.from_confidence(0.1) == SignalStrength.VERY_WEAK


# ── RiskAssessment Tests ────────────────────────────────────────────

class TestRiskAssessment:
    def test_composite_risk_score(self, risk_assessment):
        score = risk_assessment.composite_risk_score
        assert 0.0 <= score <= 1.0

    def test_composite_risk_no_factors(self):
        risk = RiskAssessment(level=RiskLevel.LOW, data_quality_score=0.9)
        score = risk.composite_risk_score
        assert score < 0.5

    def test_composite_risk_many_factors(self):
        risk = RiskAssessment(
            level=RiskLevel.HIGH,
            volatility_score=0.8,
            data_quality_score=0.2,
            factors=["f1", "f2", "f3", "f4", "f5"],
        )
        score = risk.composite_risk_score
        assert score > 0.3


# ── TradeSignal Tests ───────────────────────────────────────────────

class TestTradeSignal:
    def test_creation(self, buy_signal):
        assert buy_signal.asset == "BTC"
        assert buy_signal.signal_type == SignalType.BUY
        assert buy_signal.confidence == 0.75

    def test_is_actionable(self, buy_signal):
        assert buy_signal.is_actionable is True

    def test_is_actionable_hold(self, hold_signal):
        assert hold_signal.is_actionable is False

    def test_is_expired_no_expiry(self, buy_signal):
        assert buy_signal.is_expired is False

    def test_is_expired_with_past_expiry(self, signal_metrics, risk_assessment):
        signal = TradeSignal(
            signal_type=SignalType.BUY,
            strength=SignalStrength.STRONG,
            confidence=0.7,
            metrics=signal_metrics,
            risk=risk_assessment,
            expires_at=datetime.now(timezone.utc) - timedelta(hours=1),
        )
        assert signal.is_expired is True

    def test_urgency_score(self, buy_signal):
        urgency = buy_signal.urgency_score
        assert 0.0 <= urgency <= 1.0

    def test_to_alert_message(self, buy_signal):
        msg = buy_signal.to_alert_message()
        assert "BUY" in msg
        assert "BTC" in msg

    def test_to_dict(self, buy_signal):
        d = buy_signal.to_dict()
        assert d["signal_type"] == "buy"
        assert d["asset"] == "BTC"
        assert "metrics" in d
        assert "risk" in d

    def test_create_hold_factory(self):
        signal = TradeSignal.create_hold("SOL", sentiment_score=0.0)
        assert signal.signal_type == SignalType.HOLD
        assert signal.asset == "SOL"

    def test_asset_normalization_signal(self, signal_metrics, risk_assessment):
        signal = TradeSignal(
            asset="eth",
            signal_type=SignalType.BUY,
            strength=SignalStrength.MODERATE,
            confidence=0.6,
            metrics=signal_metrics,
            risk=risk_assessment,
        )
        assert signal.asset == "ETH"
