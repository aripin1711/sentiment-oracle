"""
Fear & Greed Tracker Agent — monitors market psychology indicators.

Tracks the Crypto Fear & Greed Index, on-chain metrics, market
momentum, volatility, and other market psychology signals.
"""

from __future__ import annotations

import logging
import math
import random
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

from src.agents.base import AgentState, AgentResult, BaseAgent
from src.models.sentiment import DataSource, SentimentBatch, SentimentData, SentimentScore
from src.utils.calculations import (
    calculate_momentum,
    calculate_volatility,
    exponential_moving_average,
    normalize_score,
)


class FearGreedTracker(BaseAgent):
    """
    Agent that tracks market fear and greed indicators.

    Capabilities:
    - Fetches the Crypto Fear & Greed Index
    - Analyzes market momentum indicators
    - Tracks volatility patterns
    - Monitors on-chain metrics (exchange flows, whale activity)
    - Generates composite fear/greed sentiment
    """

    DEFAULT_CONFIG = {
        "fear_greed_api_url": "https://api.alternative.me/fng/",
        "fear_greed_weight": 0.35,
        "momentum_weight": 0.20,
        "volatility_weight": 0.15,
        "onchain_weight": 0.15,
        "social_volume_weight": 0.15,
        "request_timeout": 15,
        "historical_days": 30,
        "momentum_period": 7,
        "volatility_window": 14,
        "extreme_fear_threshold": 25,
        "extreme_greed_threshold": 75,
    }

    # Fear & Greed Index classification
    FEAR_GREED_LABELS = {
        (0, 10): "Extreme Fear",
        (10, 25): "Extreme Fear",
        (25, 45): "Fear",
        (45, 55): "Neutral",
        (55, 75): "Greed",
        (75, 90): "High Greed",
        (90, 101): "Extreme Greed",
    }

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        log_level: str = "INFO",
    ):
        merged_config = {**self.DEFAULT_CONFIG, **(config or {})}
        super().__init__(
            name="fear_greed_tracker",
            config=merged_config,
            log_level=log_level,
        )
        self._historical_fg: List[int] = []
        self._session: Optional[requests.Session] = None

    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Execute fear and greed tracking.

        Args:
            input_data: Optional input with keys:
                - asset: Target asset (default: BTC)
                - include_history: Whether to include historical data

        Returns:
            AgentResult with fear/greed data and derived sentiment.
        """
        asset = input_data.get("asset", "BTC").upper()
        include_history = input_data.get("include_history", True)

        self.logger.info(f"Tracking fear/greed indicators for {asset}")

        # Step 1: Fetch Fear & Greed Index
        fg_data = self._fetch_fear_greed_index(include_history)

        # Step 2: Calculate momentum from historical data
        momentum_data = self._calculate_market_momentum()

        # Step 3: Calculate volatility indicators
        volatility_data = self._calculate_volatility_indicators()

        # Step 4: Estimate on-chain signals
        onchain_data = self._estimate_onchain_signals(asset)

        # Step 5: Calculate social volume signal
        social_signal = self._calculate_social_volume_signal()

        # Step 6: Generate composite sentiment
        composite = self._calculate_composite_fear_greed(
            fg_data, momentum_data, volatility_data, onchain_data, social_signal
        )

        # Create sentiment data point
        sentiment = SentimentData(
            source=DataSource.FEAR_GREED,
            asset=asset,
            score=SentimentScore(
                score=composite["normalized_score"],
                confidence=composite["confidence"],
                raw_scores={
                    "fear_greed_raw": fg_data.get("current_value", 50),
                    "momentum": momentum_data.get("momentum_score", 0),
                    "volatility": volatility_data.get("volatility_score", 0),
                    "onchain": onchain_data.get("signal", 0),
                    "social": social_signal.get("signal", 0),
                },
            ),
            title=f"Fear & Greed Index: {fg_data.get('current_value', 'N/A')}",
            metadata={
                "fear_greed_value": fg_data.get("current_value"),
                "fear_greed_label": fg_data.get("current_label"),
                "components": composite["components"],
            },
        )

        result_data = {
            "asset": asset,
            "fear_greed": fg_data,
            "momentum": momentum_data,
            "volatility": volatility_data,
            "onchain_signals": onchain_data,
            "social_volume_signal": social_signal,
            "composite": composite,
            "sentiment_score": round(composite["normalized_score"], 4),
            "sentiment_confidence": round(composite["confidence"], 4),
            "market_regime": self._classify_market_regime(fg_data, composite),
        }

        warnings = []
        if fg_data.get("data_source") == "simulated":
            warnings.append("Fear & Greed data is simulated (API unavailable)")

        return self._create_result(
            data=result_data,
            warnings=warnings,
        )

    def _fetch_fear_greed_index(
        self, include_history: bool = True
    ) -> Dict[str, Any]:
        """Fetch the Crypto Fear & Greed Index from API."""
        api_url = self.config["fear_greed_api_url"]
        params = {"limit": self.config["historical_days"] if include_history else 1}

        try:
            if self._session is None:
                self._session = requests.Session()

            response = self._session.get(
                api_url,
                params=params,
                timeout=self.config["request_timeout"],
            )
            response.raise_for_status()
            data = response.json()

            fg_entries = data.get("data", [])
            if not fg_entries:
                return self._simulate_fear_greed()

            current = fg_entries[0]
            current_value = int(current.get("value", 50))
            current_label = current.get("value_classification", "Neutral")

            # Store historical values
            self._historical_fg = [
                int(entry.get("value", 50)) for entry in fg_entries
            ]

            history = []
            for entry in fg_entries:
                history.append({
                    "value": int(entry.get("value", 50)),
                    "label": entry.get("value_classification", ""),
                    "timestamp": entry.get("timestamp"),
                })

            return {
                "current_value": current_value,
                "current_label": current_label,
                "classification": self._classify_fear_greed(current_value),
                "history": history,
                "data_source": "api",
                "trend": self._calculate_fg_trend(),
            }

        except Exception as e:
            self.logger.warning(f"Failed to fetch Fear & Greed Index: {e}")
            return self._simulate_fear_greed()

    def _simulate_fear_greed(self) -> Dict[str, Any]:
        """Generate simulated Fear & Greed data for demo/fallback."""
        # Use recent history or generate plausible values
        if not self._historical_fg:
            self._historical_fg = [
                random.randint(20, 80) for _ in range(30)
            ]

        current_value = self._historical_fg[-1] if self._historical_fg else 50

        history = []
        for i, val in enumerate(self._historical_fg):
            history.append({
                "value": val,
                "label": self._classify_fear_greed(val),
                "timestamp": str(int(time.time()) - (len(self._historical_fg) - i) * 86400),
            })

        return {
            "current_value": current_value,
            "current_label": self._classify_fear_greed(current_value),
            "classification": self._classify_fear_greed(current_value),
            "history": history,
            "data_source": "simulated",
            "trend": self._calculate_fg_trend(),
        }

    def _classify_fear_greed(self, value: int) -> str:
        """Classify Fear & Greed Index value into a label."""
        value = max(0, min(100, value))
        for (low, high), label in self.FEAR_GREED_LABELS.items():
            if low <= value < high:
                return label
        return "Neutral"

    def _calculate_fg_trend(self) -> str:
        """Calculate trend direction of Fear & Greed Index."""
        if len(self._historical_fg) < 7:
            return "insufficient_data"

        recent_7 = self._historical_fg[-7:]
        recent_3 = self._historical_fg[-3:]

        avg_7 = sum(recent_7) / len(recent_7)
        avg_3 = sum(recent_3) / len(recent_3)

        if avg_3 > avg_7 + 5:
            return "increasing_greed"
        elif avg_3 < avg_7 - 5:
            return "increasing_fear"
        return "stable"

    def _calculate_market_momentum(self) -> Dict[str, Any]:
        """Calculate market momentum from Fear & Greed history."""
        if len(self._historical_fg) < 2:
            return {"momentum_score": 0.0, "trend": "neutral", "data_points": 0}

        fg_floats = [float(v) for v in self._historical_fg]
        momentum = calculate_momentum(fg_floats, period=self.config["momentum_period"])

        # EMA of fear/greed for trend
        ema = exponential_moving_average(fg_floats, span=7)

        current_momentum = momentum[-1] if momentum else 0.0
        # Normalize momentum to [-1, 1]
        normalized_momentum = math.tanh(current_momentum * 2)

        trend = "neutral"
        if len(ema) >= 2:
            ema_change = ema[-1] - ema[-2]
            if ema_change > 3:
                trend = "bullish"
            elif ema_change < -3:
                trend = "bearish"

        return {
            "momentum_score": round(normalized_momentum, 4),
            "trend": trend,
            "ema_current": round(ema[-1], 2) if ema else 50.0,
            "data_points": len(momentum),
        }

    def _calculate_volatility_indicators(self) -> Dict[str, Any]:
        """Calculate volatility-based indicators."""
        if len(self._historical_fg) < 3:
            return {"volatility_score": 0.5, "is_volatile": False}

        fg_floats = [float(v) for v in self._historical_fg]
        vol = calculate_volatility(fg_floats, window=self.config["volatility_window"])

        current_vol = vol[-1] if vol else 0.0
        # Normalize: high volatility is bearish, low is neutral-bullish
        # Typical FG volatility ranges from 0-20
        normalized_vol = min(1.0, current_vol / 15.0)

        is_volatile = current_vol > 10
        vol_score = -normalized_vol * 0.5  # Negative because high vol = bearish

        return {
            "volatility_score": round(vol_score, 4),
            "raw_volatility": round(current_vol, 4),
            "is_volatile": is_volatile,
            "volatility_trend": "increasing" if len(vol) >= 2 and vol[-1] > vol[-2] else "decreasing",
        }

    def _estimate_onchain_signals(self, asset: str) -> Dict[str, Any]:
        """
        Estimate on-chain signals.

        In production, this would fetch real on-chain data.
        Currently generates estimated signals based on Fear & Greed.
        """
        # On-chain metrics estimation based on available data
        base_signal = 0.0
        if self._historical_fg:
            current_fg = self._historical_fg[-1]
            # Extreme fear historically signals accumulation opportunity
            if current_fg < 20:
                base_signal = 0.3  # Bullish signal (contrarian)
            elif current_fg > 80:
                base_signal = -0.3  # Bearish signal (contrarian)
            else:
                base_signal = (50 - current_fg) / 150.0

        return {
            "signal": round(base_signal, 4),
            "exchange_flow": "neutral",
            "whale_activity": "normal",
            "network_health": "healthy",
            "data_source": "estimated",
        }

    def _calculate_social_volume_signal(self) -> Dict[str, Any]:
        """Calculate social volume-based signal."""
        # Placeholder - would integrate with SocialMediaAnalyzer data
        signal = 0.0
        if self._historical_fg:
            fg = self._historical_fg[-1]
            # High social volume during extreme sentiment
            if fg > 70 or fg < 30:
                signal = 0.1  # Mild signal that there's high social activity

        return {
            "signal": round(signal, 4),
            "volume": "normal",
            "trend": "stable",
        }

    def _calculate_composite_fear_greed(
        self,
        fg_data: Dict[str, Any],
        momentum: Dict[str, Any],
        volatility: Dict[str, Any],
        onchain: Dict[str, Any],
        social: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Calculate composite fear/greed sentiment score."""
        # Normalize Fear & Greed value to [-1, 1]
        fg_value = fg_data.get("current_value", 50)
        fg_normalized = normalize_score(fg_value, 0, 100, -1.0, 1.0)

        components = {
            "fear_greed": fg_normalized,
            "momentum": momentum.get("momentum_score", 0.0),
            "volatility": volatility.get("volatility_score", 0.0),
            "onchain": onchain.get("signal", 0.0),
            "social_volume": social.get("signal", 0.0),
        }

        weights = {
            "fear_greed": self.config["fear_greed_weight"],
            "momentum": self.config["momentum_weight"],
            "volatility": self.config["volatility_weight"],
            "onchain": self.config["onchain_weight"],
            "social_volume": self.config["social_volume_weight"],
        }

        composite = sum(
            components[k] * weights[k] for k in components
        )
        composite = math.tanh(composite)  # Ensure [-1, 1]

        # Confidence based on data availability and consistency
        data_quality = 1.0 if fg_data.get("data_source") == "api" else 0.6
        consistency = 1.0 - abs(fg_normalized - momentum.get("momentum_score", 0)) / 2
        confidence = min(1.0, data_quality * 0.5 + consistency * 0.5)

        return {
            "normalized_score": round(composite, 4),
            "confidence": round(confidence, 4),
            "components": {k: round(v, 4) for k, v in components.items()},
            "weights": weights,
        }

    def _classify_market_regime(
        self, fg_data: Dict[str, Any], composite: Dict[str, Any]
    ) -> str:
        """Classify the current market regime."""
        score = composite.get("normalized_score", 0)
        fg_value = fg_data.get("current_value", 50)

        if score > 0.5 and fg_value > 70:
            return "euphoria"
        elif score > 0.2:
            return "bullish"
        elif score > -0.2:
            return "neutral"
        elif score > -0.5:
            return "bearish"
        else:
            return "capitulation"

    def validate_config(self) -> List[str]:
        """Validate tracker configuration."""
        issues = super().validate_config()
        total_weight = (
            self.config.get("fear_greed_weight", 0)
            + self.config.get("momentum_weight", 0)
            + self.config.get("volatility_weight", 0)
            + self.config.get("onchain_weight", 0)
            + self.config.get("social_volume_weight", 0)
        )
        if abs(total_weight - 1.0) > 0.01:
            issues.append(f"Component weights sum to {total_weight}, expected 1.0")
        return issues
