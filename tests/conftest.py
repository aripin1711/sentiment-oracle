"""Shared fixtures for the SentimentOracle test suite."""

from __future__ import annotations

import math
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

# Ensure project root is on path
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agents.base import AgentState, AgentResult, BaseAgent
from src.models.sentiment import DataSource, SentimentBatch, SentimentData, SentimentScore, SentimentLabel
from src.models.signal import (
    SignalType, SignalStrength, RiskLevel, RiskAssessment,
    SignalMetrics, TradeSignal,
)
from src.connectors.rss_connector import FeedArticle, FeedConfig, RSSConnector
from src.connectors.twitter_connector import Tweet, TwitterConnector, TwitterSearchResult
from src.connectors.reddit_connector import RedditPost, RedditConnector, RedditSearchResult
from src.utils.config import AppConfig, DatabaseConfig, APIConfig, AlertConfig, AgentConfig


# ── Model Fixtures ──────────────────────────────────────────────────

@pytest.fixture
def bullish_score():
    """A bullish sentiment score."""
    return SentimentScore(score=0.4, confidence=0.8)


@pytest.fixture
def bearish_score():
    """A bearish sentiment score."""
    return SentimentScore(score=-0.6, confidence=0.7)


@pytest.fixture
def neutral_score():
    """A neutral sentiment score."""
    return SentimentScore(score=0.05, confidence=0.5)


@pytest.fixture
def sentiment_data_bullish(bullish_score):
    """A bullish SentimentData item."""
    return SentimentData(
        source=DataSource.RSS,
        asset="BTC",
        score=bullish_score,
        title="Bitcoin rallies to new highs",
        content="Bitcoin surged today as institutional adoption grows",
        url="https://example.com/btc-rally",
        author="CryptoWriter",
        engagement={"likes": 150, "shares": 40},
        tags=["bitcoin", "bullish"],
        metadata={"source_name": "CoinDesk"},
    )


@pytest.fixture
def sentiment_data_bearish(bearish_score):
    """A bearish SentimentData item."""
    return SentimentData(
        source=DataSource.TWITTER,
        asset="BTC",
        score=bearish_score,
        title="Market crash fears grow",
        content="Concerns about regulation spook investors",
        engagement={"likes": 50, "retweets": 20},
    )


@pytest.fixture
def sentiment_batch(sentiment_data_bullish, sentiment_data_bearish):
    """A batch with mixed sentiment data."""
    batch = SentimentBatch(asset_filter="BTC")
    batch.add(sentiment_data_bullish)
    batch.add(sentiment_data_bearish)
    # Add a third item for more diverse stats
    batch.add(SentimentData(
        source=DataSource.REDDIT,
        asset="BTC",
        score=SentimentScore(score=0.3, confidence=0.6),
        title="BTC discussion thread",
        engagement={"score": 100, "comments": 30},
    ))
    return batch


# ── Signal Fixtures ─────────────────────────────────────────────────

@pytest.fixture
def signal_metrics():
    """Sample signal metrics."""
    return SignalMetrics(
        sentiment_score=0.5,
        sentiment_momentum=0.1,
        fear_greed_index=65,
        social_volume=1500,
        data_points_count=42,
    )


@pytest.fixture
def risk_assessment():
    """Sample risk assessment."""
    return RiskAssessment(
        level=RiskLevel.MEDIUM,
        volatility_score=0.4,
        data_quality_score=0.7,
        factors=["high_volatility"],
    )


@pytest.fixture
def buy_signal(signal_metrics, risk_assessment):
    """A BUY trade signal."""
    return TradeSignal(
        asset="BTC",
        signal_type=SignalType.BUY,
        strength=SignalStrength.STRONG,
        confidence=0.75,
        metrics=signal_metrics,
        risk=risk_assessment,
        reasoning=["Strong positive sentiment", "Fear & Greed improving"],
        stop_loss_pct=5.0,
        take_profit_pct=10.0,
    )


@pytest.fixture
def hold_signal():
    """A HOLD trade signal."""
    return TradeSignal.create_hold("ETH", sentiment_score=0.05)


# ── Connector Fixtures ──────────────────────────────────────────────

@pytest.fixture
def sample_articles():
    """Sample RSS feed articles."""
    now = datetime.now(timezone.utc)
    return [
        FeedArticle(
            title="Bitcoin reaches new all-time high",
            link="https://example.com/btc-ath",
            description="Bitcoin has surpassed its previous record price",
            published=now - timedelta(hours=1),
            source_name="CoinDesk",
            category="news",
            author="Reporter",
            tags=["bitcoin", "price"],
            assets_mentioned=["BTC"],
        ),
        FeedArticle(
            title="Ethereum merge boosts network performance",
            link="https://example.com/eth-merge",
            description="The Ethereum network sees improved throughput",
            published=now - timedelta(hours=3),
            source_name="CoinTelegraph",
            category="news",
            tags=["ethereum", "merge"],
            assets_mentioned=["ETH"],
        ),
        FeedArticle(
            title="Crypto market fears grow over regulation",
            link="https://example.com/crypto-regulation",
            description="New SEC actions create uncertainty in crypto markets",
            published=now - timedelta(hours=5),
            source_name="The Block",
            category="news",
            tags=["regulation", "sec"],
            assets_mentioned=["BTC", "ETH"],
        ),
    ]


@pytest.fixture
def sample_tweets():
    """Sample tweet objects."""
    now = datetime.now(timezone.utc)
    return [
        Tweet(
            tweet_id="tw_001",
            text="BTC looking super bullish! Price target $100K 🚀 #Bitcoin",
            author_username="CryptoFan",
            author_name="Crypto Fan",
            created_at=now,
            retweet_count=200,
            like_count=1500,
            reply_count=50,
            assets_mentioned=["BTC"],
            influence_score=0.7,
        ),
        Tweet(
            tweet_id="tw_002",
            text="Market is getting nervous. Bearish signals everywhere.",
            author_username="MarketBear",
            author_name="Bear Market",
            created_at=now - timedelta(hours=2),
            retweet_count=10,
            like_count=30,
            reply_count=5,
            assets_mentioned=[],
            influence_score=0.4,
        ),
        Tweet(
            tweet_id="tw_003",
            text="RT @CryptoFan: BTC to the moon!",
            author_username="Reposter",
            author_name="Reposter",
            created_at=now,
            retweet_count=5,
            like_count=10,
            is_retweet=True,
            assets_mentioned=["BTC"],
        ),
    ]


@pytest.fixture
def sample_reddit_posts():
    """Sample RedditPost objects."""
    now = datetime.now(timezone.utc)
    return [
        RedditPost(
            post_id="reddit_001",
            title="Why Bitcoin is going to 100K - Analysis",
            selftext="Here is my detailed analysis of BTC...",
            subreddit="Bitcoin",
            author="btc_analyst",
            score=500,
            upvote_ratio=0.85,
            num_comments=120,
            created_utc=now,
            url="https://reddit.com/r/Bitcoin/post1",
            permalink="https://reddit.com/r/Bitcoin/post1",
            assets_mentioned=["BTC"],
        ),
        RedditPost(
            post_id="reddit_002",
            title="Bear market survival guide",
            selftext="Tips for surviving the crypto winter",
            subreddit="CryptoCurrency",
            author="crypto_vet",
            score=300,
            upvote_ratio=0.9,
            num_comments=80,
            created_utc=now - timedelta(hours=4),
            url="https://reddit.com/r/CryptoCurrency/post2",
            permalink="https://reddit.com/r/CryptoCurrency/post2",
            assets_mentioned=[],
        ),
    ]


@pytest.fixture
def rss_connector():
    """An RSS connector with default feeds."""
    return RSSConnector(max_articles_per_feed=10)


@pytest.fixture
def twitter_connector():
    """An unconfigured Twitter connector (will use mock data)."""
    return TwitterConnector()


@pytest.fixture
def reddit_connector():
    """An unconfigured Reddit connector (will use mock data)."""
    return RedditConnector()


# ── Config Fixtures ─────────────────────────────────────────────────

@pytest.fixture
def default_config():
    """Default AppConfig."""
    return AppConfig()


@pytest.fixture
def full_config():
    """Config with all values set."""
    return AppConfig(
        database=DatabaseConfig(url="sqlite:///test.db", echo=True),
        api=APIConfig(
            news_api_key="test_key",
            twitter_bearer_token="test_token",
            reddit_client_id="test_id",
            reddit_client_secret="test_secret",
        ),
        alerts=AlertConfig(
            telegram_bot_token="test_bot_token",
            telegram_chat_id="test_chat",
            alert_recipients=["user@example.com"],
        ),
        agents=AgentConfig(
            signal_threshold=0.7,
            news_weight=0.3,
            social_weight=0.4,
            fear_greed_weight=0.3,
        ),
        log_level="DEBUG",
    )


# ── Agent Fixtures ──────────────────────────────────────────────────

@pytest.fixture
def concrete_agent():
    """A concrete BaseAgent for testing (since BaseAgent is abstract)."""
    class TestAgent(BaseAgent):
        def execute(self, input_data):
            if input_data.get("fail"):
                raise ValueError("Intentional failure")
            return self._create_result(data={"output": "ok"})

    return TestAgent(name="test_agent")


# ── Database Fixtures ───────────────────────────────────────────────

@pytest.fixture
def in_memory_db():
    """An in-memory SQLite database."""
    from src.storage.database import Database
    db = Database(url="sqlite:///:memory:", echo=False)
    db.create_tables()
    yield db
    db.drop_tables()


@pytest.fixture
def sample_sentiment_storage_data():
    """Sample data for database sentiment storage."""
    now = datetime.now(timezone.utc)
    return {
        "id": "sent_test_001",
        "source": "rss",
        "asset": "BTC",
        "score": 0.5,
        "confidence": 0.8,
        "label": "bullish",
        "title": "Bitcoin surges",
        "content": "Bitcoin price increases significantly",
        "url": "https://example.com",
        "author": "Reporter",
        "engagement": {"likes": 100},
        "tags": ["bitcoin"],
        "metadata": {"source_name": "CoinDesk"},
        "timestamp": now.isoformat(),
    }


@pytest.fixture
def sample_signal_storage_data():
    """Sample data for database signal storage."""
    now = datetime.now(timezone.utc)
    return {
        "id": "sig_test_001",
        "asset": "BTC",
        "signal_type": "buy",
        "strength": "strong",
        "confidence": 0.75,
        "metrics": {"sentiment_score": 0.5},
        "risk": {"level": "medium", "composite_score": 0.3},
        "reasoning": ["Positive sentiment"],
        "is_actionable": True,
        "generated_at": now.isoformat(),
    }
