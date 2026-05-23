"""Trade Signal Generator Agent — generates buy/sell/hold signals."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from src.agents.base import BaseAgent, AgentResult
from src.models.signal import (
    SignalType, SignalStrength, RiskLevel, RiskAssessment,
    SignalMetrics, TradeSignal,
)

logger = logging.getLogger(__name__)


class TradeSignalGenerator(BaseAgent):
    """Agent that generates trade signals from aggregated sentiment."""

    DEFAULT_CONFIG = {
        "strong_threshold": 0.6,
        "moderate_threshold": 0.3,
        "confidence_threshold": 0.4,
        "signal_expiry_hours": 4,
        "stop_loss_pct": 5.0,
        "take_profit_pct": 10.0,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None, log_level: str = "INFO"):
        merged_config = {**self.DEFAULT_CONFIG, **(config or {})}
        super().__init__(name="trade_signal_generator", config=merged_config, log_level=log_level)

    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """Generate a trade signal from aggregated sentiment data."""
        sentiment_score = input_data.get("sentiment_score", 0.0)
        confidence = input_data.get("confidence", 0.5)
        asset = input_data.get("asset", "BTC")
        fear_greed = input_data.get("fear_greed_index")

        signal_type = self._determine_signal_type(sentiment_score, confidence)
        strength = SignalStrength.from_confidence(confidence)

        volatility = abs(sentiment_score) * 0.5
        risk_level = self._assess_risk(volatility, confidence)
        risk = RiskAssessment(
            level=risk_level,
            volatility_score=volatility,
            data_quality_score=confidence,
        )

        metrics = SignalMetrics(
            sentiment_score=sentiment_score,
            fear_greed_index=fear_greed,
            data_points_count=input_data.get("data_points", 0),
        )

        reasoning = self._build_reasoning(sentiment_score, confidence, signal_type, fear_greed)
        expires_at = datetime.now(timezone.utc) + timedelta(hours=self.config["signal_expiry_hours"])

        signal = TradeSignal(
            asset=asset,
            signal_type=signal_type,
            strength=strength,
            confidence=confidence,
            metrics=metrics,
            risk=risk,
            stop_loss_pct=self.config["stop_loss_pct"] if not signal_type.is_hold else None,
            take_profit_pct=self.config["take_profit_pct"] if not signal_type.is_hold else None,
            reasoning=reasoning,
            expires_at=expires_at,
        )

        return self._create_result(
            data=signal.to_dict(),
            warnings=["Low confidence signal"] if confidence < self.config["confidence_threshold"] else [],
        )

    def _determine_signal_type(self, score: float, confidence: float) -> SignalType:
        strong = self.config["strong_threshold"]
        moderate = self.config["moderate_threshold"]

        if confidence < self.config["confidence_threshold"]:
            return SignalType.HOLD

        if score >= strong:
            return SignalType.STRONG_BUY if score >= strong * 1.3 else SignalType.BUY
        elif score >= moderate:
            return SignalType.WEAK_BUY
        elif score <= -strong:
            return SignalType.STRONG_SELL if score <= -strong * 1.3 else SignalType.SELL
        elif score <= -moderate:
            return SignalType.WEAK_SELL
        return SignalType.HOLD

    def _assess_risk(self, volatility: float, confidence: float) -> RiskLevel:
        risk_score = volatility * 0.6 + (1 - confidence) * 0.4
        if risk_score >= 0.8:
            return RiskLevel.VERY_HIGH
        elif risk_score >= 0.6:
            return RiskLevel.HIGH
        elif risk_score >= 0.4:
            return RiskLevel.MEDIUM
        elif risk_score >= 0.2:
            return RiskLevel.LOW
        return RiskLevel.VERY_LOW

    def _build_reasoning(self, score, confidence, signal_type, fg) -> List[str]:
        reasons = []
        if score > 0.3:
            reasons.append(f"Positive sentiment ({score:.3f})")
        elif score < -0.3:
            reasons.append(f"Negative sentiment ({score:.3f})")
        else:
            reasons.append("Neutral sentiment")
        if confidence < 0.4:
            reasons.append("Low confidence in data")
        if fg is not None:
            if fg < 25:
                reasons.append("Extreme fear - contrarian opportunity")
            elif fg > 75:
                reasons.append("Extreme greed - caution advised")
        return reasons

    def validate_config(self) -> List[str]:
        issues = super().validate_config()
        if self.config.get("strong_threshold", 0) <= self.config.get("moderate_threshold", 0):
            issues.append("strong_threshold must be > moderate_threshold")
        return issues
