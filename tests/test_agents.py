"""Tests for all agents: base, news scraper, social media, fear/greed, aggregator, signal generator, alert engine."""

import math
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.agents.base import AgentResult, AgentState, BaseAgent
from src.agents.news_scraper import NewsScraper
from src.agents.social_media_analyzer import SocialMediaAnalyzer
from src.agents.fear_greed_tracker import FearGreedTracker
from src.agents.sentiment_aggregator import SentimentAggregator
from src.agents.trade_signal_generator import TradeSignalGenerator
from src.agents.alert_engine import AlertEngine


# ── BaseAgent Tests ─────────────────────────────────────────────────

class TestBaseAgent:
    def test_initial_state(self, concrete_agent):
        assert concrete_agent.state == AgentState.IDLE
        assert concrete_agent.run_count == 0

    def test_run_success(self, concrete_agent):
        result = concrete_agent.run()
        assert result.success
        assert concrete_agent.state == AgentState.COMPLETED
        assert concrete_agent.run_count == 1

    def test_run_with_error(self, concrete_agent):
        result = concrete_agent.run({"fail": True})
        assert not result.success
        assert concrete_agent.state == AgentState.ERROR
        metrics = concrete_agent.get_metrics()
        assert metrics["error_count"] == 1

    def test_error_rate(self, concrete_agent):
        concrete_agent.run()  # success
        concrete_agent.run({"fail": True})  # error
        assert concrete_agent.error_rate == pytest.approx(0.5)

    def test_stop(self, concrete_agent):
        concrete_agent.stop()
        assert concrete_agent.state == AgentState.STOPPED

    def test_reset(self, concrete_agent):
        concrete_agent.run({"fail": True})
        concrete_agent.reset()
        assert concrete_agent.state == AgentState.IDLE

    def test_get_metrics(self, concrete_agent):
        concrete_agent.run()
        metrics = concrete_agent.get_metrics()
        assert metrics["run_count"] == 1
        assert metrics["state"] == "completed"

    def test_get_state_dict(self, concrete_agent):
        concrete_agent.run()
        state = concrete_agent.get_state_dict()
        assert "name" in state
        assert "metrics" in state
        assert "last_result" in state

    def test_repr(self, concrete_agent):
        r = repr(concrete_agent)
        assert "TestAgent" in r
        assert "idle" in r

    def test_is_running_false_idle(self, concrete_agent):
        assert concrete_agent.is_running is False

    def test_average_execution_time(self, concrete_agent):
        concrete_agent.run()
        assert concrete_agent.average_execution_time_ms >= 0


class TestAgentResult:
    def test_success_true(self):
        result = AgentResult(agent_name="test", state=AgentState.COMPLETED)
        assert result.success is True

    def test_success_false_with_errors(self):
        result = AgentResult(agent_name="test", state=AgentState.ERROR, errors=["err"])
        assert result.success is False

    def test_has_warnings(self):
        result = AgentResult(agent_name="test", state=AgentState.COMPLETED, warnings=["w"])
        assert result.has_warnings is True

    def test_to_dict(self):
        result = AgentResult(agent_name="test", state=AgentState.COMPLETED, data={"key": "val"})
        d = result.to_dict()
        assert d["agent_name"] == "test"
        assert d["success"] is True


# ── NewsScraper Tests ───────────────────────────────────────────────

class TestNewsScraper:
    def test_initialization(self):
        agent = NewsScraper()
        assert agent.name == "news_scraper"
        assert agent.state == AgentState.IDLE

    def test_custom_config(self):
        agent = NewsScraper(config={"max_articles_per_feed": 20})
        assert agent.config["max_articles_per_feed"] == 20
        # Other defaults should be preserved
        assert "source_weights" in agent.config

    def test_validate_config_valid(self):
        agent = NewsScraper()
        issues = agent.validate_config()
        assert len(issues) == 0

    def test_validate_config_bad_max(self):
        agent = NewsScraper(config={"max_articles_per_feed": 0})
        issues = agent.validate_config()
        assert any("max_articles_per_feed" in i for i in issues)

    def test_execute_returns_result(self):
        agent = NewsScraper()
        result = agent.run()
        assert isinstance(result, AgentResult)
        assert result.agent_name == "news_scraper"

    def test_get_source_stats(self):
        agent = NewsScraper()
        stats = agent.get_source_stats()
        assert isinstance(stats, dict)


# ── SocialMediaAnalyzer Tests ───────────────────────────────────────

class TestSocialMediaAnalyzer:
    def test_initialization(self):
        agent = SocialMediaAnalyzer()
        assert agent.name == "social_media_analyzer"

    def test_custom_config(self):
        agent = SocialMediaAnalyzer(config={"viral_threshold": 0.9})
        assert agent.config["viral_threshold"] == 0.9

    def test_validate_config_valid(self):
        agent = SocialMediaAnalyzer()
        issues = agent.validate_config()
        assert len(issues) == 0

    def test_validate_config_bad_weights(self):
        agent = SocialMediaAnalyzer(config={"platform_weights": {"twitter": 0.5, "reddit": 0.3}})
        issues = agent.validate_config()
        assert any("weight" in i.lower() for i in issues)

    def test_execute_returns_result(self):
        agent = SocialMediaAnalyzer()
        result = agent.run({"asset": "BTC", "platforms": ["twitter", "reddit"]})
        assert isinstance(result, AgentResult)
        assert result.agent_name == "social_media_analyzer"

    def test_composite_sentiment_empty(self):
        agent = SocialMediaAnalyzer()
        result = agent._calculate_composite_sentiment({})
        assert result == 0.0

    def test_composite_sentiment_single_platform(self):
        agent = SocialMediaAnalyzer()
        result = agent._calculate_composite_sentiment({"twitter": 0.5})
        assert isinstance(result, float)

    def test_volume_trend_stable_initially(self):
        agent = SocialMediaAnalyzer()
        assert agent._calculate_volume_trend() == "stable"


# ── FearGreedTracker Tests ──────────────────────────────────────────

class TestFearGreedTracker:
    def test_initialization(self):
        agent = FearGreedTracker()
        assert agent.name == "fear_greed_tracker"

    def test_classify_fear_greed_extreme_fear(self):
        agent = FearGreedTracker()
        assert agent._classify_fear_greed(10) == "Extreme Fear"

    def test_classify_fear_greed_fear(self):
        agent = FearGreedTracker()
        assert agent._classify_fear_greed(30) == "Fear"

    def test_classify_fear_greed_neutral(self):
        agent = FearGreedTracker()
        assert agent._classify_fear_greed(50) == "Neutral"

    def test_classify_fear_greed_greed(self):
        agent = FearGreedTracker()
        assert agent._classify_fear_greed(65) == "Greed"

    def test_classify_fear_greed_extreme_greed(self):
        agent = FearGreedTracker()
        assert agent._classify_fear_greed(95) == "Extreme Greed"

    def test_validate_config_valid(self):
        agent = FearGreedTracker()
        issues = agent.validate_config()
        assert len(issues) == 0

    def test_validate_config_bad_weights(self):
        agent = FearGreedTracker(config={"fear_greed_weight": 0.5})
        issues = agent.validate_config()
        assert any("weight" in i.lower() for i in issues)

    def test_simulate_fear_greed(self):
        agent = FearGreedTracker()
        data = agent._simulate_fear_greed()
        assert "current_value" in data
        assert data["data_source"] == "simulated"
        assert "classification" in data

    def test_classify_market_regime(self):
        agent = FearGreedTracker()
        fg_data = {"current_value": 80}
        composite = {"normalized_score": 0.6}
        regime = agent._classify_market_regime(fg_data, composite)
        assert regime == "euphoria"

    def test_classify_market_regime_neutral(self):
        agent = FearGreedTracker()
        fg_data = {"current_value": 50}
        composite = {"normalized_score": 0.0}
        regime = agent._classify_market_regime(fg_data, composite)
        assert regime == "neutral"

    def test_execute_returns_result(self):
        agent = FearGreedTracker()
        result = agent.run({"asset": "BTC"})
        assert isinstance(result, AgentResult)
        assert result.agent_name == "fear_greed_tracker"

    def test_onchain_signals_with_history(self):
        agent = FearGreedTracker()
        agent._historical_fg = [20, 25, 30]
        signals = agent._estimate_onchain_signals("BTC")
        assert "signal" in signals

    def test_social_volume_signal(self):
        agent = FearGreedTracker()
        agent._historical_fg = [80]
        signal = agent._calculate_social_volume_signal()
        assert "signal" in signal


# ── SentimentAggregator Tests ───────────────────────────────────────

class TestSentimentAggregator:
    def test_initialization(self):
        agent = SentimentAggregator()
        assert agent.name == "sentiment_aggregator"

    def test_execute_all_sources(self):
        agent = SentimentAggregator()
        result = agent.run({
            "news_sentiment": 0.5,
            "social_sentiment": 0.3,
            "fear_greed_sentiment": 0.2,
            "asset": "BTC",
        })
        assert result.success
        assert "composite_sentiment" in result.data

    def test_execute_partial_sources(self):
        agent = SentimentAggregator()
        result = agent.run({"news_sentiment": 0.5, "asset": "BTC"})
        assert result.success
        assert result.data["sources_active"] == 1

    def test_validate_config_valid(self):
        agent = SentimentAggregator()
        issues = agent.validate_config()
        assert len(issues) == 0

    def test_validate_config_bad_weights(self):
        agent = SentimentAggregator(config={"news_weight": 0.5, "social_weight": 0.5, "fear_greed_weight": 0.5})
        issues = agent.validate_config()
        assert any("weight" in i.lower() for i in issues)


# ── TradeSignalGenerator Tests ──────────────────────────────────────

class TestTradeSignalGenerator:
    def test_initialization(self):
        agent = TradeSignalGenerator()
        assert agent.name == "trade_signal_generator"

    def test_execute_strong_buy(self):
        agent = TradeSignalGenerator()
        result = agent.run({
            "sentiment_score": 0.8,
            "confidence": 0.9,
            "asset": "BTC",
        })
        assert result.success
        assert result.data["signal_type"] in ("strong_buy", "buy")

    def test_execute_strong_sell(self):
        agent = TradeSignalGenerator()
        result = agent.run({
            "sentiment_score": -0.8,
            "confidence": 0.8,
            "asset": "BTC",
        })
        assert result.success
        assert result.data["signal_type"] in ("strong_sell", "sell")

    def test_execute_hold_low_confidence(self):
        agent = TradeSignalGenerator()
        result = agent.run({
            "sentiment_score": 0.5,
            "confidence": 0.2,
            "asset": "BTC",
        })
        assert result.success
        assert result.data["signal_type"] == "hold"

    def test_determine_signal_type_bullish(self):
        agent = TradeSignalGenerator()
        assert agent._determine_signal_type(0.7, 0.8) in (
            __import__("src.models.signal", fromlist=["SignalType"]).SignalType.STRONG_BUY,
            __import__("src.models.signal", fromlist=["SignalType"]).SignalType.BUY,
        )

    def test_determine_signal_type_bearish(self):
        agent = TradeSignalGenerator()
        assert agent._determine_signal_type(-0.7, 0.8) in (
            __import__("src.models.signal", fromlist=["SignalType"]).SignalType.STRONG_SELL,
            __import__("src.models.signal", fromlist=["SignalType"]).SignalType.SELL,
        )

    def test_determine_signal_type_hold(self):
        agent = TradeSignalGenerator()
        assert agent._determine_signal_type(0.1, 0.8) == __import__("src.models.signal", fromlist=["SignalType"]).SignalType.HOLD

    def test_validate_config_valid(self):
        agent = TradeSignalGenerator()
        issues = agent.validate_config()
        assert len(issues) == 0

    def test_validate_config_bad_thresholds(self):
        agent = TradeSignalGenerator(config={"strong_threshold": 0.2, "moderate_threshold": 0.5})
        issues = agent.validate_config()
        assert any("threshold" in i.lower() for i in issues)

    def test_build_reasoning(self):
        agent = TradeSignalGenerator()
        reasons = agent._build_reasoning(0.5, 0.8, "buy", 20)
        assert len(reasons) > 0


# ── AlertEngine Tests ───────────────────────────────────────────────

class TestAlertEngine:
    def test_initialization(self):
        agent = AlertEngine()
        assert agent.name == "alert_engine"

    def test_execute_no_signal(self):
        agent = AlertEngine()
        result = agent.run({})
        assert result.success
        assert result.data["alerts_sent"] == 0

    def test_execute_buy_signal(self):
        agent = AlertEngine()
        result = agent.run({
            "signal": {
                "id": "sig_001",
                "signal_type": "buy",
                "confidence": 0.8,
                "asset": "BTC",
            }
        })
        assert result.success
        assert result.data["alerts_sent"] > 0

    def test_execute_hold_suppressed(self):
        agent = AlertEngine()
        result = agent.run({
            "signal": {
                "signal_type": "hold",
                "confidence": 0.8,
                "asset": "BTC",
            }
        })
        assert result.data["alerts_sent"] == 0

    def test_execute_low_confidence(self):
        agent = AlertEngine()
        result = agent.run({
            "signal": {
                "signal_type": "buy",
                "confidence": 0.1,
                "asset": "BTC",
            }
        })
        assert result.data["alerts_sent"] == 0

    def test_alert_history(self):
        agent = AlertEngine()
        agent.run({"signal": {"signal_type": "buy", "confidence": 0.8, "asset": "BTC"}})
        history = agent.get_alert_history()
        assert len(history) > 0

    def test_validate_config_valid(self):
        agent = AlertEngine()
        issues = agent.validate_config()
        assert len(issues) == 0

    def test_validate_config_no_channels(self):
        agent = AlertEngine(config={"channels": []})
        issues = agent.validate_config()
        assert any("channel" in i.lower() for i in issues)
