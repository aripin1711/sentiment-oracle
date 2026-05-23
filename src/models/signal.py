"""
Trade signal models for representing buy/sell/hold decisions.

Provides structured representations of trade signals with type,
strength, confidence, risk assessment, and metadata.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class SignalType(str, Enum):
    """Types of trade signals."""

    STRONG_BUY = "strong_buy"
    BUY = "buy"
    WEAK_BUY = "weak_buy"
    HOLD = "hold"
    WEAK_SELL = "weak_sell"
    SELL = "sell"
    STRONG_SELL = "strong_sell"

    @property
    def is_buy(self) -> bool:
        """Check if the signal is a buy signal."""
        return self in (self.STRONG_BUY, self.BUY, self.WEAK_BUY)

    @property
    def is_sell(self) -> bool:
        """Check if the signal is a sell signal."""
        return self in (self.STRONG_SELL, self.SELL, self.WEAK_SELL)

    @property
    def is_hold(self) -> bool:
        """Check if the signal is a hold signal."""
        return self == self.HOLD

    @property
    def numeric_value(self) -> int:
        """Get numeric representation for calculations."""
        values = {
            self.STRONG_BUY: 3,
            self.BUY: 2,
            self.WEAK_BUY: 1,
            self.HOLD: 0,
            self.WEAK_SELL: -1,
            self.SELL: -2,
            self.STRONG_SELL: -3,
        }
        return values[self]


class SignalStrength(str, Enum):
    """Strength levels for trade signals."""

    VERY_STRONG = "very_strong"
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    VERY_WEAK = "very_weak"

    @classmethod
    def from_confidence(cls, confidence: float) -> SignalStrength:
        """Derive signal strength from confidence value."""
        if confidence >= 0.9:
            return cls.VERY_STRONG
        elif confidence >= 0.7:
            return cls.STRONG
        elif confidence >= 0.5:
            return cls.MODERATE
        elif confidence >= 0.3:
            return cls.WEAK
        else:
            return cls.VERY_WEAK


class RiskLevel(str, Enum):
    """Risk assessment levels."""

    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class RiskAssessment(BaseModel):
    """Risk assessment for a trade signal."""

    level: RiskLevel = Field(..., description="Overall risk level")
    volatility_score: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="Market volatility score"
    )
    sentiment_dispersion: float = Field(
        default=0.0, ge=0.0,
        description="Standard deviation of sentiment scores"
    )
    data_quality_score: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="Quality/reliability of input data"
    )
    factors: List[str] = Field(
        default_factory=list,
        description="Risk factors identified"
    )

    @property
    def composite_risk_score(self) -> float:
        """Calculate composite risk score from 0 (low) to 1 (high)."""
        weights = {
            "volatility": 0.35,
            "dispersion": 0.25,
            "data_quality": 0.20,
            "factor_count": 0.20,
        }
        factor_penalty = min(1.0, len(self.factors) * 0.15)
        quality_risk = 1.0 - self.data_quality_score
        return (
            self.volatility_score * weights["volatility"]
            + min(1.0, self.sentiment_dispersion) * weights["dispersion"]
            + quality_risk * weights["data_quality"]
            + factor_penalty * weights["factor_count"]
        )


class SignalMetrics(BaseModel):
    """Metrics and indicators supporting a trade signal."""

    sentiment_score: float = Field(
        ..., ge=-1.0, le=1.0,
        description="Aggregated sentiment score"
    )
    sentiment_momentum: float = Field(
        default=0.0,
        description="Rate of change in sentiment"
    )
    fear_greed_index: Optional[int] = Field(
        default=None, ge=0, le=100,
        description="Fear & Greed Index value"
    )
    social_volume: Optional[int] = Field(
        default=None, ge=0,
        description="Social media mention volume"
    )
    news_sentiment: Optional[float] = Field(
        default=None, ge=-1.0, le=1.0,
        description="News sentiment sub-score"
    )
    social_sentiment: Optional[float] = Field(
        default=None, ge=-1.0, le=1.0,
        description="Social media sentiment sub-score"
    )
    data_points_count: int = Field(
        default=0, ge=0,
        description="Number of data points in analysis"
    )
    time_window_hours: int = Field(
        default=24, gt=0,
        description="Analysis time window in hours"
    )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        data: Dict[str, Any] = {
            "sentiment_score": round(self.sentiment_score, 4),
            "sentiment_momentum": round(self.sentiment_momentum, 4),
            "data_points_count": self.data_points_count,
            "time_window_hours": self.time_window_hours,
        }
        if self.fear_greed_index is not None:
            data["fear_greed_index"] = self.fear_greed_index
        if self.social_volume is not None:
            data["social_volume"] = self.social_volume
        if self.news_sentiment is not None:
            data["news_sentiment"] = round(self.news_sentiment, 4)
        if self.social_sentiment is not None:
            data["social_sentiment"] = round(self.social_sentiment, 4)
        return data


class TradeSignal(BaseModel):
    """A complete trade signal with type, metrics, and risk assessment."""

    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique signal identifier"
    )
    asset: str = Field(
        default="BTC",
        description="Target cryptocurrency asset"
    )
    signal_type: SignalType = Field(
        ..., description="Type of trade signal"
    )
    strength: SignalStrength = Field(
        ..., description="Signal strength"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0,
        description="Confidence in the signal"
    )
    metrics: SignalMetrics = Field(
        ..., description="Supporting metrics"
    )
    risk: RiskAssessment = Field(
        ..., description="Risk assessment"
    )
    entry_price_suggestion: Optional[float] = Field(
        default=None,
        description="Suggested entry price if applicable"
    )
    stop_loss_pct: Optional[float] = Field(
        default=None,
        description="Stop loss percentage"
    )
    take_profit_pct: Optional[float] = Field(
        default=None,
        description="Take profit percentage"
    )
    reasoning: List[str] = Field(
        default_factory=list,
        description="Reasoning behind the signal"
    )
    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Signal generation timestamp"
    )
    expires_at: Optional[datetime] = Field(
        default=None,
        description="Signal expiration timestamp"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional signal metadata"
    )

    @field_validator("asset")
    @classmethod
    def normalize_asset(cls, v: str) -> str:
        """Normalize asset ticker to uppercase."""
        return v.upper().strip()

    @property
    def is_actionable(self) -> bool:
        """Check if the signal is actionable (not HOLD, high confidence)."""
        return (
            not self.signal_type.is_hold
            and self.confidence >= 0.5
            and self.risk.level not in (RiskLevel.VERY_HIGH,)
        )

    @property
    def is_expired(self) -> bool:
        """Check if the signal has expired."""
        if self.expires_at is None:
            return False
        return datetime.now(timezone.utc) > self.expires_at

    @property
    def urgency_score(self) -> float:
        """Calculate signal urgency from 0 to 1."""
        type_urgency = abs(self.signal_type.numeric_value) / 3.0
        return type_urgency * self.confidence

    def to_alert_message(self) -> str:
        """Generate an alert message from this signal."""
        emoji_map = {
            SignalType.STRONG_BUY: "🟢🟢",
            SignalType.BUY: "🟢",
            SignalType.WEAK_BUY: "🟡🟢",
            SignalType.HOLD: "🟡",
            SignalType.WEAK_SELL: "🟡🔴",
            SignalType.SELL: "🔴",
            SignalType.STRONG_SELL: "🔴🔴",
        }
        emoji = emoji_map.get(self.signal_type, "⚪")
        lines = [
            f"{emoji} {self.signal_type.value.upper()} Signal for {self.asset}",
            f"Confidence: {self.confidence:.1%}",
            f"Strength: {self.strength.value}",
            f"Risk: {self.risk.level.value}",
            f"Sentiment: {self.metrics.sentiment_score:+.3f}",
        ]
        if self.reasoning:
            lines.append("Reasoning:")
            for reason in self.reasoning:
                lines.append(f"  • {reason}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "id": self.id,
            "asset": self.asset,
            "signal_type": self.signal_type.value,
            "strength": self.strength.value,
            "confidence": round(self.confidence, 4),
            "metrics": self.metrics.to_dict(),
            "risk": {
                "level": self.risk.level.value,
                "composite_score": round(self.risk.composite_risk_score, 4),
                "factors": self.risk.factors,
            },
            "reasoning": self.reasoning,
            "is_actionable": self.is_actionable,
            "generated_at": self.generated_at.isoformat(),
        }

    @classmethod
    def create_hold(
        cls, asset: str, sentiment_score: float, reasoning: Optional[List[str]] = None
    ) -> TradeSignal:
        """Factory method to create a HOLD signal."""
        metrics = SignalMetrics(sentiment_score=sentiment_score)
        risk = RiskAssessment(level=RiskLevel.LOW, data_quality_score=0.8)
        return cls(
            asset=asset,
            signal_type=SignalType.HOLD,
            strength=SignalStrength.WEAK,
            confidence=0.5,
            metrics=metrics,
            risk=risk,
            reasoning=reasoning or ["Insufficient signal strength for action"],
        )
