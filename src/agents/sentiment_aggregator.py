"""Sentiment Aggregator Agent — combines sentiment from multiple sources."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from src.agents.base import BaseAgent, AgentResult
from src.models.sentiment import DataSource, SentimentBatch, SentimentData, SentimentScore
from src.utils.calculations import weighted_average, normalize_score

logger = logging.getLogger(__name__)


class SentimentAggregator(BaseAgent):
    """Agent that aggregates sentiment data from all pipeline stages."""

    DEFAULT_CONFIG = {
        "news_weight": 0.35,
        "social_weight": 0.40,
        "fear_greed_weight": 0.25,
        "min_data_sources": 2,
        "confidence_threshold": 0.3,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None, log_level: str = "INFO"):
        merged_config = {**self.DEFAULT_CONFIG, **(config or {})}
        super().__init__(name="sentiment_aggregator", config=merged_config, log_level=log_level)

    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """Aggregate sentiment from news, social, and fear/greed sources."""
        news_score = input_data.get("news_sentiment", 0.0)
        social_score = input_data.get("social_sentiment", 0.0)
        fg_score = input_data.get("fear_greed_sentiment", 0.0)
        asset = input_data.get("asset", "BTC")

        values = [news_score, social_score, fg_score]
        weights = [
            self.config["news_weight"],
            self.config["social_weight"],
            self.config["fear_greed_weight"],
        ]
        composite = weighted_average(values, weights)
        composite = max(-1.0, min(1.0, composite))

        sources_active = sum(1 for v in [news_score, social_score, fg_score] if v != 0)
        confidence = min(1.0, sources_active / 3.0 + 0.1)

        return self._create_result(
            data={
                "asset": asset,
                "composite_sentiment": round(composite, 4),
                "confidence": round(confidence, 4),
                "source_scores": {
                    "news": round(news_score, 4),
                    "social": round(social_score, 4),
                    "fear_greed": round(fg_score, 4),
                },
                "sources_active": sources_active,
            },
            warnings=["Low data sources"] if sources_active < self.config["min_data_sources"] else [],
        )

    def validate_config(self) -> List[str]:
        issues = super().validate_config()
        total = (
            self.config.get("news_weight", 0)
            + self.config.get("social_weight", 0)
            + self.config.get("fear_greed_weight", 0)
        )
        if abs(total - 1.0) > 0.01:
            issues.append(f"Weights sum to {total}, expected 1.0")
        return issues
