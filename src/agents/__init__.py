"""SentimentOracle agents — autonomous processing units for the analysis pipeline."""

from src.agents.base import BaseAgent, AgentState, AgentResult
from src.agents.news_scraper import NewsScraper
from src.agents.social_media_analyzer import SocialMediaAnalyzer
from src.agents.fear_greed_tracker import FearGreedTracker
from src.agents.sentiment_aggregator import SentimentAggregator
from src.agents.trade_signal_generator import TradeSignalGenerator
from src.agents.alert_engine import AlertEngine

__all__ = [
    "BaseAgent",
    "AgentState",
    "AgentResult",
    "NewsScraper",
    "SocialMediaAnalyzer",
    "FearGreedTracker",
    "SentimentAggregator",
    "TradeSignalGenerator",
    "AlertEngine",
]
