"""Tests for the database storage layer."""

import json
from datetime import datetime, timezone

import pytest

from src.storage.database import (
    AlertRecord,
    AgentStateRecord,
    Database,
    SentimentRecord,
    SignalRecord,
)


class TestSentimentRecord:
    def test_to_dict(self):
        now = datetime.now(timezone.utc)
        record = SentimentRecord(
            id="test_001",
            source="rss",
            asset="BTC",
            score=0.5,
            confidence=0.8,
            label="bullish",
            title="Test article",
            content="Content",
            url="https://example.com",
            author="Author",
            engagement_json='{"likes": 100}',
            tags_json='["bitcoin"]',
            metadata_json='{"key": "value"}',
            timestamp=now,
        )
        d = record.to_dict()
        assert d["id"] == "test_001"
        assert d["source"] == "rss"
        assert d["engagement"]["likes"] == 100
        assert d["tags"] == ["bitcoin"]


class TestSignalRecord:
    def test_to_dict(self):
        now = datetime.now(timezone.utc)
        record = SignalRecord(
            id="sig_001",
            asset="BTC",
            signal_type="buy",
            strength="strong",
            confidence=0.75,
            sentiment_score=0.5,
            risk_level="medium",
            risk_score=0.3,
            reasoning_json='["reason1"]',
            metrics_json='{"sentiment_score": 0.5}',
            is_actionable=True,
            generated_at=now,
        )
        d = record.to_dict()
        assert d["signal_type"] == "buy"
        assert d["is_actionable"] is True


class TestAlertRecord:
    def test_to_dict(self):
        record = AlertRecord(
            signal_id="sig_001",
            channel="telegram",
            message="Test alert",
            success=True,
        )
        d = record.to_dict()
        assert d["channel"] == "telegram"
        assert d["success"] is True


class TestAgentStateRecord:
    def test_to_dict(self):
        now = datetime.now(timezone.utc)
        record = AgentStateRecord(
            agent_name="test_agent",
            state_json='{"key": "value"}',
            last_run=now,
            run_count=5,
            error_count=1,
        )
        d = record.to_dict()
        assert d["agent_name"] == "test_agent"
        assert d["run_count"] == 5
        assert d["state"]["key"] == "value"


class TestDatabase:
    def test_create_tables(self, in_memory_db):
        # Tables should already be created by fixture
        assert in_memory_db.engine is not None

    def test_save_and_get_sentiment(self, in_memory_db, sample_sentiment_storage_data):
        sent_id = in_memory_db.save_sentiment(sample_sentiment_storage_data)
        assert sent_id == sample_sentiment_storage_data["id"]

        records = in_memory_db.get_sentiment(asset="BTC", hours=1)
        assert len(records) >= 1
        assert records[0]["asset"] == "BTC"

    def test_save_and_get_signal(self, in_memory_db, sample_signal_storage_data):
        sig_id = in_memory_db.save_signal(sample_signal_storage_data)
        assert sig_id == sample_signal_storage_data["id"]

        signals = in_memory_db.get_signals(asset="BTC")
        assert len(signals) >= 1

    def test_save_and_get_alert(self, in_memory_db):
        alert_id = in_memory_db.save_alert({
            "signal_id": "sig_001",
            "channel": "telegram",
            "message": "Test alert",
            "success": True,
        })
        assert alert_id is not None

        history = in_memory_db.get_alert_history()
        assert len(history) >= 1

    def test_save_and_get_agent_state(self, in_memory_db):
        in_memory_db.save_agent_state("test_agent", {"key": "value"})
        state = in_memory_db.get_agent_state("test_agent")
        assert state is not None
        assert state["agent_name"] == "test_agent"
        assert state["run_count"] == 1

    def test_update_agent_state(self, in_memory_db):
        in_memory_db.save_agent_state("agent2", {"k": "v"})
        in_memory_db.save_agent_state("agent2", {"k": "v2"})
        state = in_memory_db.get_agent_state("agent2")
        assert state["run_count"] == 2

    def test_get_all_agent_states(self, in_memory_db):
        in_memory_db.save_agent_state("a1", {})
        in_memory_db.save_agent_state("a2", {})
        states = in_memory_db.get_all_agent_states()
        assert len(states) >= 2

    def test_get_agent_state_nonexistent(self, in_memory_db):
        assert in_memory_db.get_agent_state("no_such_agent") is None

    def test_get_average_sentiment(self, in_memory_db, sample_sentiment_storage_data):
        in_memory_db.save_sentiment(sample_sentiment_storage_data)
        avg = in_memory_db.get_average_sentiment("BTC", hours=1)
        assert avg is not None

    def test_get_sentiment_trend(self, in_memory_db, sample_sentiment_storage_data):
        in_memory_db.save_sentiment(sample_sentiment_storage_data)
        trend = in_memory_db.get_sentiment_trend("BTC", hours=1)
        assert isinstance(trend, list)

    def test_get_source_breakdown(self, in_memory_db, sample_sentiment_storage_data):
        in_memory_db.save_sentiment(sample_sentiment_storage_data)
        breakdown = in_memory_db.get_source_breakdown("BTC", hours=1)
        assert isinstance(breakdown, dict)

    def test_drop_tables(self):
        db = Database(url="sqlite:///:memory:")
        db.create_tables()
        db.drop_tables()
        # Should not error
