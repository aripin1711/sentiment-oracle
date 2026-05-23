"""
Sentiment data models for representing sentiment scores and metadata.

Provides Pydantic models for structured sentiment data representation
with validation, serialization, and computation methods.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class SentimentLabel(str, Enum):
    """Categorical sentiment labels."""

    VERY_BULLISH = "very_bullish"
    BULLISH = "bullish"
    NEUTRAL = "neutral"
    BEARISH = "bearish"
    VERY_BEARISH = "very_bearish"

    @classmethod
    def from_score(cls, score: float) -> SentimentLabel:
        """Convert a numeric score [-1, 1] to a categorical label."""
        if score >= 0.6:
            return cls.VERY_BULLISH
        elif score >= 0.2:
            return cls.BULLISH
        elif score >= -0.2:
            return cls.NEUTRAL
        elif score >= -0.6:
            return cls.BEARISH
        else:
            return cls.VERY_BEARISH


class DataSource(str, Enum):
    """Supported data source types."""

    RSS = "rss"
    TWITTER = "twitter"
    REDDIT = "reddit"
    TELEGRAM = "telegram"
    NEWS_API = "news_api"
    FEAR_GREED = "fear_greed"
    ON_CHAIN = "on_chain"
    AGGREGATED = "aggregated"


class SentimentScore(BaseModel):
    """A single sentiment score with confidence and metadata."""

    score: float = Field(
        ..., ge=-1.0, le=1.0,
        description="Sentiment score from -1 (bearish) to 1 (bullish)"
    )
    confidence: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="Confidence in the score from 0 to 1"
    )
    label: Optional[SentimentLabel] = Field(default=None)
    raw_scores: Optional[Dict[str, float]] = Field(
        default=None,
        description="Raw component scores before normalization"
    )

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        if self.label is None:
            object.__setattr__(self, 'label', SentimentLabel.from_score(self.score))

    @property
    def weighted_score(self) -> float:
        """Return the score weighted by confidence."""
        return self.score * self.confidence

    @property
    def is_significant(self) -> bool:
        """Check if the sentiment is significant (high confidence, non-neutral)."""
        return self.confidence >= 0.5 and abs(self.score) >= 0.2

    def blend(self, other: SentimentScore, weight: float = 0.5) -> SentimentScore:
        """Blend this score with another using the given weight for self."""
        weight = max(0.0, min(1.0, weight))
        combined_score = self.score * weight + other.score * (1 - weight)
        combined_confidence = self.confidence * weight + other.confidence * (1 - weight)
        return SentimentScore(
            score=combined_score,
            confidence=combined_confidence,
            raw_scores={"source_a": self.score, "source_b": other.score},
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "score": round(self.score, 4),
            "confidence": round(self.confidence, 4),
            "label": self.label.value if self.label else None,
            "weighted_score": round(self.weighted_score, 4),
        }


class SentimentData(BaseModel):
    """A complete sentiment data point with source and context."""

    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier"
    )
    source: DataSource = Field(..., description="Origin data source")
    asset: str = Field(
        default="BTC",
        description="Cryptocurrency asset ticker symbol"
    )
    score: SentimentScore = Field(..., description="Sentiment analysis result")
    title: Optional[str] = Field(default=None, description="Content title/headline")
    content: Optional[str] = Field(default=None, description="Full content text")
    url: Optional[str] = Field(default=None, description="Source URL")
    author: Optional[str] = Field(default=None, description="Content author")
    language: str = Field(default="en", description="Content language code")
    engagement: Dict[str, int] = Field(
        default_factory=dict,
        description="Engagement metrics (likes, retweets, etc.)"
    )
    tags: List[str] = Field(default_factory=list, description="Associated tags")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata"
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Data collection timestamp"
    )

    @field_validator("asset")
    @classmethod
    def normalize_asset(cls, v: str) -> str:
        """Normalize asset ticker to uppercase."""
        return v.upper().strip()

    @property
    def engagement_score(self) -> float:
        """Calculate normalized engagement score."""
        if not self.engagement:
            return 0.0
        total = sum(self.engagement.values())
        # Log-scale normalization to handle viral content
        import math
        return min(1.0, math.log1p(total) / 10.0)

    @property
    def is_high_impact(self) -> bool:
        """Determine if this is a high-impact data point."""
        return (
            self.score.is_significant
            and self.engagement_score >= 0.3
        )

    def to_storage_dict(self) -> Dict[str, Any]:
        """Convert to storage-compatible dictionary."""
        return {
            "id": self.id,
            "source": self.source.value,
            "asset": self.asset,
            "score": self.score.score,
            "confidence": self.score.confidence,
            "label": self.score.label.value if self.score.label else None,
            "title": self.title,
            "content": self.content[:500] if self.content else None,
            "url": self.url,
            "author": self.author,
            "engagement": self.engagement,
            "tags": self.tags,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat(),
        }


class SentimentBatch(BaseModel):
    """A batch of sentiment data points with aggregation methods."""

    items: List[SentimentData] = Field(default_factory=list)
    batch_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Batch identifier"
    )
    source_filter: Optional[DataSource] = None
    asset_filter: Optional[str] = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def add(self, data: SentimentData) -> None:
        """Add a sentiment data point to the batch."""
        self.items.append(data)

    @property
    def scores(self) -> List[float]:
        """Get all sentiment scores in the batch."""
        return [item.score.score for item in self.items]

    @property
    def average_score(self) -> float:
        """Calculate the average sentiment score."""
        if not self.items:
            return 0.0
        return sum(self.scores) / len(self.items)

    @property
    def average_confidence(self) -> float:
        """Calculate the average confidence."""
        if not self.items:
            return 0.0
        return sum(item.score.confidence for item in self.items) / len(self.items)

    @property
    def weighted_average(self) -> float:
        """Calculate confidence-weighted average sentiment score."""
        if not self.items:
            return 0.0
        total_weight = sum(item.score.confidence for item in self.items)
        if total_weight == 0:
            return 0.0
        return (
            sum(item.score.weighted_score for item in self.items) / total_weight
        )

    @property
    def standard_deviation(self) -> float:
        """Calculate standard deviation of scores."""
        if len(self.items) < 2:
            return 0.0
        mean = self.average_score
        variance = sum((s - mean) ** 2 for s in self.scores) / (len(self.items) - 1)
        return variance ** 0.5

    @property
    def bullish_ratio(self) -> float:
        """Calculate the ratio of bullish items."""
        if not self.items:
            return 0.0
        bullish = sum(1 for s in self.scores if s > 0.1)
        return bullish / len(self.items)

    def filter_by_source(self, source: DataSource) -> SentimentBatch:
        """Return a new batch with items filtered by source."""
        filtered = [item for item in self.items if item.source == source]
        return SentimentBatch(items=filtered, source_filter=source)

    def filter_by_asset(self, asset: str) -> SentimentBatch:
        """Return a new batch with items filtered by asset."""
        asset = asset.upper()
        filtered = [item for item in self.items if item.asset == asset]
        return SentimentBatch(items=filtered, asset_filter=asset)

    def filter_significant(self) -> SentimentBatch:
        """Return only significant sentiment items."""
        filtered = [item for item in self.items if item.score.is_significant]
        return SentimentBatch(items=filtered)

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the batch."""
        return {
            "batch_id": self.batch_id,
            "count": len(self.items),
            "average_score": round(self.average_score, 4),
            "weighted_average": round(self.weighted_average, 4),
            "average_confidence": round(self.average_confidence, 4),
            "standard_deviation": round(self.standard_deviation, 4),
            "bullish_ratio": round(self.bullish_ratio, 4),
            "sources": list(set(item.source.value for item in self.items)),
            "assets": list(set(item.asset for item in self.items)),
        }
