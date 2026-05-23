"""
Database storage layer for sentiment data and signals.

Provides SQLAlchemy-based persistence for sentiment data,
trade signals, and agent state with query helpers.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Generator, List, Optional

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    Boolean,
    create_engine,
    desc,
    func,
)
from sqlalchemy.orm import Session, declarative_base, sessionmaker

logger = logging.getLogger(__name__)

Base = declarative_base()


class SentimentRecord(Base):
    """Database model for sentiment data points."""

    __tablename__ = "sentiment_records"

    id = Column(String(64), primary_key=True)
    source = Column(String(32), nullable=False, index=True)
    asset = Column(String(16), nullable=False, index=True)
    score = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False, default=0.5)
    label = Column(String(32))
    title = Column(String(512))
    content = Column(Text)
    url = Column(String(1024))
    author = Column(String(128))
    engagement_json = Column(Text, default="{}")
    tags_json = Column(Text, default="[]")
    metadata_json = Column(Text, default="{}")
    timestamp = Column(DateTime, nullable=False, index=True)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to dictionary."""
        return {
            "id": self.id,
            "source": self.source,
            "asset": self.asset,
            "score": self.score,
            "confidence": self.confidence,
            "label": self.label,
            "title": self.title,
            "content": self.content,
            "url": self.url,
            "author": self.author,
            "engagement": json.loads(self.engagement_json or "{}"),
            "tags": json.loads(self.tags_json or "[]"),
            "metadata": json.loads(self.metadata_json or "{}"),
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }


class SignalRecord(Base):
    """Database model for trade signals."""

    __tablename__ = "signal_records"

    id = Column(String(64), primary_key=True)
    asset = Column(String(16), nullable=False, index=True)
    signal_type = Column(String(32), nullable=False)
    strength = Column(String(32), nullable=False)
    confidence = Column(Float, nullable=False)
    sentiment_score = Column(Float, nullable=False)
    risk_level = Column(String(32))
    risk_score = Column(Float)
    reasoning_json = Column(Text, default="[]")
    metrics_json = Column(Text, default="{}")
    is_actionable = Column(Boolean, default=False)
    generated_at = Column(DateTime, nullable=False, index=True)
    expires_at = Column(DateTime)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to dictionary."""
        return {
            "id": self.id,
            "asset": self.asset,
            "signal_type": self.signal_type,
            "strength": self.strength,
            "confidence": self.confidence,
            "sentiment_score": self.sentiment_score,
            "risk_level": self.risk_level,
            "risk_score": self.risk_score,
            "reasoning": json.loads(self.reasoning_json or "[]"),
            "metrics": json.loads(self.metrics_json or "{}"),
            "is_actionable": self.is_actionable,
            "generated_at": self.generated_at.isoformat() if self.generated_at else None,
        }


class AlertRecord(Base):
    """Database model for alert history."""

    __tablename__ = "alert_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    signal_id = Column(String(64), index=True)
    channel = Column(String(32), nullable=False)
    message = Column(Text)
    success = Column(Boolean, default=True)
    error_message = Column(Text)
    sent_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to dictionary."""
        return {
            "id": self.id,
            "signal_id": self.signal_id,
            "channel": self.channel,
            "message": self.message,
            "success": self.success,
            "error_message": self.error_message,
            "sent_at": self.sent_at.isoformat() if self.sent_at else None,
        }


class AgentStateRecord(Base):
    """Database model for agent state persistence."""

    __tablename__ = "agent_states"

    agent_name = Column(String(64), primary_key=True)
    state_json = Column(Text, default="{}")
    last_run = Column(DateTime)
    run_count = Column(Integer, default=0)
    error_count = Column(Integer, default=0)
    updated_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to dictionary."""
        return {
            "agent_name": self.agent_name,
            "state": json.loads(self.state_json or "{}"),
            "last_run": self.last_run.isoformat() if self.last_run else None,
            "run_count": self.run_count,
            "error_count": self.error_count,
        }


class Database:
    """Database manager for SentimentOracle."""

    def __init__(self, url: str = "sqlite:///sentiment_oracle.db", echo: bool = False):
        self.url = url
        self.engine = create_engine(url, echo=echo)
        self.SessionLocal = sessionmaker(bind=self.engine)

    def create_tables(self) -> None:
        """Create all database tables."""
        Base.metadata.create_all(self.engine)
        logger.info("Database tables created successfully")

    def drop_tables(self) -> None:
        """Drop all database tables."""
        Base.metadata.drop_all(self.engine)
        logger.info("Database tables dropped")

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        """Provide a transactional database session."""
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    # Sentiment Record Operations

    def save_sentiment(self, data: Dict[str, Any]) -> str:
        """Save a sentiment record to the database."""
        record = SentimentRecord(
            id=data["id"],
            source=data["source"],
            asset=data["asset"],
            score=data["score"],
            confidence=data["confidence"],
            label=data.get("label"),
            title=data.get("title"),
            content=data.get("content"),
            url=data.get("url"),
            author=data.get("author"),
            engagement_json=json.dumps(data.get("engagement", {})),
            tags_json=json.dumps(data.get("tags", [])),
            metadata_json=json.dumps(data.get("metadata", {})),
            timestamp=datetime.fromisoformat(data["timestamp"])
            if isinstance(data.get("timestamp"), str)
            else data.get("timestamp", datetime.now(timezone.utc)),
        )
        with self.session() as session:
            session.merge(record)
        return data["id"]

    def get_sentiment(
        self,
        asset: str = "BTC",
        source: Optional[str] = None,
        hours: int = 24,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Get recent sentiment records."""
        cutoff = datetime.now(timezone.utc) - __import__("datetime").timedelta(hours=hours)
        with self.session() as session:
            query = (
                session.query(SentimentRecord)
                .filter(SentimentRecord.asset == asset.upper())
                .filter(SentimentRecord.timestamp >= cutoff)
            )
            if source:
                query = query.filter(SentimentRecord.source == source)
            records = (
                query.order_by(desc(SentimentRecord.timestamp))
                .limit(limit)
                .all()
            )
            return [r.to_dict() for r in records]

    def get_average_sentiment(
        self, asset: str = "BTC", hours: int = 24
    ) -> Optional[float]:
        """Get average sentiment score for an asset over a time window."""
        cutoff = datetime.now(timezone.utc) - __import__("datetime").timedelta(hours=hours)
        with self.session() as session:
            result = (
                session.query(func.avg(SentimentRecord.score))
                .filter(SentimentRecord.asset == asset.upper())
                .filter(SentimentRecord.timestamp >= cutoff)
                .scalar()
            )
            return float(result) if result is not None else None

    # Signal Record Operations

    def save_signal(self, data: Dict[str, Any]) -> str:
        """Save a trade signal record."""
        record = SignalRecord(
            id=data["id"],
            asset=data["asset"],
            signal_type=data["signal_type"],
            strength=data["strength"],
            confidence=data["confidence"],
            sentiment_score=data["metrics"]["sentiment_score"],
            risk_level=data["risk"]["level"],
            risk_score=data["risk"].get("composite_score"),
            reasoning_json=json.dumps(data.get("reasoning", [])),
            metrics_json=json.dumps(data.get("metrics", {})),
            is_actionable=data.get("is_actionable", False),
            generated_at=datetime.fromisoformat(data["generated_at"])
            if isinstance(data.get("generated_at"), str)
            else data.get("generated_at", datetime.now(timezone.utc)),
        )
        with self.session() as session:
            session.merge(record)
        return data["id"]

    def get_signals(
        self, asset: Optional[str] = None, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Get recent trade signals."""
        with self.session() as session:
            query = session.query(SignalRecord)
            if asset:
                query = query.filter(SignalRecord.asset == asset.upper())
            records = (
                query.order_by(desc(SignalRecord.generated_at))
                .limit(limit)
                .all()
            )
            return [r.to_dict() for r in records]

    # Alert Record Operations

    def save_alert(self, data: Dict[str, Any]) -> int:
        """Save an alert record."""
        record = AlertRecord(
            signal_id=data.get("signal_id"),
            channel=data["channel"],
            message=data.get("message"),
            success=data.get("success", True),
            error_message=data.get("error_message"),
        )
        with self.session() as session:
            session.add(record)
            session.flush()
            return record.id

    def get_alert_history(
        self, limit: int = 50, channel: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Get alert history."""
        with self.session() as session:
            query = session.query(AlertRecord)
            if channel:
                query = query.filter(AlertRecord.channel == channel)
            records = (
                query.order_by(desc(AlertRecord.sent_at))
                .limit(limit)
                .all()
            )
            return [r.to_dict() for r in records]

    # Agent State Operations

    def save_agent_state(self, agent_name: str, state: Dict[str, Any]) -> None:
        """Save agent state."""
        now = datetime.now(timezone.utc)
        with self.session() as session:
            existing = session.get(AgentStateRecord, agent_name)
            if existing:
                existing.state_json = json.dumps(state)
                existing.last_run = now
                existing.run_count += 1
                existing.updated_at = now
            else:
                record = AgentStateRecord(
                    agent_name=agent_name,
                    state_json=json.dumps(state),
                    last_run=now,
                    run_count=1,
                )
                session.add(record)

    def get_agent_state(self, agent_name: str) -> Optional[Dict[str, Any]]:
        """Get agent state."""
        with self.session() as session:
            record = session.get(AgentStateRecord, agent_name)
            if record:
                return record.to_dict()
            return None

    def get_all_agent_states(self) -> List[Dict[str, Any]]:
        """Get all agent states."""
        with self.session() as session:
            records = session.query(AgentStateRecord).all()
            return [r.to_dict() for r in records]

    # Analytics Queries

    def get_sentiment_trend(
        self, asset: str = "BTC", hours: int = 24, bucket_hours: int = 1
    ) -> List[Dict[str, Any]]:
        """Get sentiment trend over time bucketed by interval."""
        from datetime import timedelta
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        with self.session() as session:
            records = (
                session.query(SentimentRecord)
                .filter(SentimentRecord.asset == asset.upper())
                .filter(SentimentRecord.timestamp >= cutoff)
                .order_by(SentimentRecord.timestamp)
                .all()
            )
            # Manual bucketing
            if not records:
                return []
            buckets: Dict[str, List[float]] = {}
            for r in records:
                bucket_key = r.timestamp.strftime("%Y-%m-%d %H:00")
                if bucket_key not in buckets:
                    buckets[bucket_key] = []
                buckets[bucket_key].append(r.score)
            trend = []
            for bucket, scores in sorted(buckets.items()):
                trend.append({
                    "time_bucket": bucket,
                    "avg_score": sum(scores) / len(scores),
                    "count": len(scores),
                    "min_score": min(scores),
                    "max_score": max(scores),
                })
            return trend

    def get_source_breakdown(
        self, asset: str = "BTC", hours: int = 24
    ) -> Dict[str, Dict[str, Any]]:
        """Get sentiment breakdown by source."""
        from datetime import timedelta
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        with self.session() as session:
            records = (
                session.query(
                    SentimentRecord.source,
                    func.avg(SentimentRecord.score).label("avg_score"),
                    func.count().label("count"),
                    func.avg(SentimentRecord.confidence).label("avg_confidence"),
                )
                .filter(SentimentRecord.asset == asset.upper())
                .filter(SentimentRecord.timestamp >= cutoff)
                .group_by(SentimentRecord.source)
                .all()
            )
            return {
                r.source: {
                    "avg_score": float(r.avg_score),
                    "count": int(r.count),
                    "avg_confidence": float(r.avg_confidence),
                }
                for r in records
            }
