"""
News Scraper Agent — fetches and analyzes crypto news articles.

Scrapes RSS feeds and news APIs for cryptocurrency news, extracts
article metadata, and performs NLP-based sentiment analysis on content.
"""

from __future__ import annotations

import logging
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from src.agents.base import AgentState, AgentResult, BaseAgent
from src.connectors.rss_connector import RSSConnector, FeedArticle
from src.models.sentiment import DataSource, SentimentBatch, SentimentData, SentimentScore
from src.utils.nlp_utils import (
    calculate_text_sentiment,
    clean_text,
    extract_entities,
    extract_keywords,
    preprocess_for_analysis,
    tokenize,
)

logger = logging.getLogger(__name__)


class NewsScraper(BaseAgent):
    """
    Agent that scrapes crypto news from RSS feeds and news APIs.

    Capabilities:
    - Fetches articles from multiple RSS feed sources
    - Performs NLP sentiment analysis on each article
    - Extracts cryptocurrency entity mentions
    - Tracks source reliability and freshness
    - Deduplicates articles across sources
    """

    DEFAULT_CONFIG = {
        "max_articles_per_feed": 50,
        "min_article_length": 20,
        "source_weights": {
            "CoinDesk": 1.0,
            "CoinTelegraph": 0.9,
            "Bitcoin Magazine": 0.85,
            "CryptoSlate": 0.8,
            "Decrypt": 0.75,
            "The Block": 0.9,
        },
        "title_weight": 0.6,   # Weight of title in combined sentiment
        "description_weight": 0.4,  # Weight of description
        "recency_decay_hours": 24,
        "enable_entity_extraction": True,
    }

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        rss_connector: Optional[RSSConnector] = None,
        log_level: str = "INFO",
    ):
        merged_config = {**self.DEFAULT_CONFIG, **(config or {})}
        super().__init__(name="news_scraper", config=merged_config, log_level=log_level)
        self.rss_connector = rss_connector or RSSConnector(
            max_articles_per_feed=self.config["max_articles_per_feed"]
        )
        self._article_cache: Dict[str, FeedArticle] = {}
        self._source_stats: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"fetches": 0, "articles": 0, "errors": 0}
        )

    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Execute news scraping and sentiment analysis.

        Args:
            input_data: Optional input with keys:
                - asset: Filter for specific asset (e.g., "BTC")
                - max_articles: Override max articles per feed
                - sources: List of source names to use

        Returns:
            AgentResult with sentiment data and metadata.
        """
        asset_filter = input_data.get("asset", "").upper()
        max_articles = input_data.get("max_articles", self.config["max_articles_per_feed"])
        source_filter = set(input_data.get("sources", []))

        self.logger.info(f"Starting news scraping (asset_filter={asset_filter or 'all'})")

        # Step 1: Fetch articles from RSS feeds
        articles = self._fetch_articles(source_filter, max_articles)
        if not articles:
            return self._create_result(
                data={"articles": [], "sentiment_batch": SentimentBatch().get_summary()},
                warnings=["No articles fetched from any source"],
            )

        # Step 2: Filter by asset if specified
        if asset_filter:
            articles = [a for a in articles if asset_filter in a.assets_mentioned or not a.assets_mentioned]
            self.logger.info(f"Filtered to {len(articles)} articles mentioning {asset_filter}")

        # Step 3: Deduplicate articles
        articles = self.rss_connector.deduplicate(articles)
        self.logger.info(f"After deduplication: {len(articles)} articles")

        # Step 4: Analyze sentiment for each article
        sentiment_batch = self._analyze_articles(articles, asset_filter or "BTC")

        # Step 5: Extract trending entities and topics
        trending_assets = self._extract_trending_assets(articles)
        trending_keywords = self._extract_trending_keywords(articles)

        # Step 6: Calculate source-level aggregations
        source_sentiments = self._aggregate_by_source(sentiment_batch)

        # Build result
        result_data = {
            "article_count": len(articles),
            "sentiment_batch": sentiment_batch.get_summary(),
            "average_sentiment": sentiment_batch.average_score,
            "weighted_average_sentiment": sentiment_batch.weighted_average,
            "source_sentiments": source_sentiments,
            "trending_assets": trending_assets,
            "trending_keywords": trending_keywords[:20],
            "articles": [a.to_dict() for a in articles[:50]],  # Limit output
        }

        warnings = []
        if len(articles) < 5:
            warnings.append(f"Low article count ({len(articles)}), results may be unreliable")
        if sentiment_batch.average_confidence < 0.3:
            warnings.append("Low average confidence in sentiment scores")

        return self._create_result(
            data=result_data,
            warnings=warnings,
            metadata={"source_stats": dict(self._source_stats)},
        )

    def _fetch_articles(
        self, source_filter: Set[str], max_articles: int
    ) -> List[FeedArticle]:
        """Fetch articles from all configured RSS feeds."""
        all_articles: List[FeedArticle] = []

        for feed_config in self.rss_connector.feeds:
            if source_filter and feed_config.name not in source_filter:
                continue

            self._source_stats[feed_config.name]["fetches"] += 1

            try:
                articles = self.rss_connector.fetch_feed(feed_config)
                self._source_stats[feed_config.name]["articles"] += len(articles)
                all_articles.extend(articles)
            except Exception as e:
                self._source_stats[feed_config.name]["errors"] += 1
                self.logger.error(f"Error fetching {feed_config.name}: {e}")

        return all_articles

    def _analyze_articles(
        self, articles: List[FeedArticle], asset: str
    ) -> SentimentBatch:
        """Perform sentiment analysis on a list of articles."""
        batch = SentimentBatch(asset_filter=asset)
        source_weights = self.config["source_weights"]
        title_weight = self.config["title_weight"]
        desc_weight = self.config["description_weight"]

        for article in articles:
            # Analyze title sentiment
            title_score, title_conf = calculate_text_sentiment(article.title)

            # Analyze description sentiment
            desc_score, desc_conf = 0.0, 0.0
            if article.description:
                desc_score, desc_conf = calculate_text_sentiment(article.description)

            # Combine scores
            if title_conf + desc_conf > 0:
                combined_score = (
                    title_score * title_weight * title_conf
                    + desc_score * desc_weight * desc_conf
                ) / (title_weight * title_conf + desc_weight * desc_conf + 0.001)
                combined_conf = min(1.0, (title_conf + desc_conf) / 2 * 1.1)
            else:
                combined_score = 0.0
                combined_conf = 0.0

            # Apply source reliability weight
            source_weight = source_weights.get(article.source_name, 0.5)
            adjusted_confidence = combined_conf * source_weight

            # Build engagement data
            engagement = {}
            if hasattr(article, 'content') and article.content:
                engagement["has_content"] = 1

            # Create SentimentData
            sentiment = SentimentData(
                source=DataSource.RSS,
                asset=asset,
                score=SentimentScore(
                    score=combined_score,
                    confidence=adjusted_confidence,
                    raw_scores={
                        "title_score": title_score,
                        "title_confidence": title_conf,
                        "description_score": desc_score,
                        "description_confidence": desc_conf,
                        "source_weight": source_weight,
                    },
                ),
                title=article.title,
                content=article.description,
                url=article.link,
                author=article.author,
                engagement=engagement,
                tags=article.tags,
                metadata={
                    "source_name": article.source_name,
                    "category": article.category,
                    "assets_mentioned": article.assets_mentioned,
                    "article_id": article.article_id,
                },
            )
            batch.add(sentiment)

        return batch

    def _extract_trending_assets(
        self, articles: List[FeedArticle]
    ) -> List[Dict[str, Any]]:
        """Extract trending cryptocurrency assets from articles."""
        asset_mentions: Counter = Counter()
        for article in articles:
            for asset in article.assets_mentioned:
                asset_mentions[asset] += 1

        total = sum(asset_mentions.values())
        trending = []
        for asset, count in asset_mentions.most_common(10):
            trending.append({
                "asset": asset,
                "mention_count": count,
                "mention_ratio": round(count / max(total, 1), 4),
            })
        return trending

    def _extract_trending_keywords(
        self, articles: List[FeedArticle], top_n: int = 30
    ) -> List[Dict[str, Any]]:
        """Extract trending keywords from article titles and descriptions."""
        all_text = " ".join(
            f"{a.title} {a.description}" for a in articles
        )
        keywords = extract_keywords(all_text, top_n=top_n)
        return [
            {"keyword": kw, "count": count}
            for kw, count in keywords
        ]

    def _aggregate_by_source(
        self, batch: SentimentBatch
    ) -> Dict[str, Dict[str, Any]]:
        """Aggregate sentiment scores by source."""
        source_data: Dict[str, List[float]] = defaultdict(list)
        for item in batch.items:
            source = item.metadata.get("source_name", "unknown")
            source_data[source].append(item.score.score)

        result = {}
        for source, scores in source_data.items():
            result[source] = {
                "article_count": len(scores),
                "average_score": round(sum(scores) / len(scores), 4),
                "min_score": round(min(scores), 4),
                "max_score": round(max(scores), 4),
                "std_dev": round(
                    (sum((s - sum(scores)/len(scores))**2 for s in scores) / max(len(scores)-1, 1))**0.5,
                    4
                ) if len(scores) > 1 else 0.0,
            }
        return result

    def validate_config(self) -> List[str]:
        """Validate news scraper configuration."""
        issues = super().validate_config()
        if self.config.get("max_articles_per_feed", 0) <= 0:
            issues.append("max_articles_per_feed must be positive")
        if not (0 < self.config.get("title_weight", 0.6) < 1):
            issues.append("title_weight should be between 0 and 1")
        return issues

    def get_source_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics about source fetching."""
        return dict(self._source_stats)
