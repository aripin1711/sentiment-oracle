"""
Social Media Analyzer Agent — analyzes Twitter/Reddit/Telegram sentiment.

Aggregates social media data from multiple platforms, performs sentiment
analysis, and tracks social volume, engagement, and community mood.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.agents.base import AgentState, AgentResult, BaseAgent
from src.connectors.twitter_connector import TwitterConnector, Tweet
from src.connectors.reddit_connector import RedditConnector, RedditPost
from src.models.sentiment import DataSource, SentimentBatch, SentimentData, SentimentScore
from src.utils.nlp_utils import calculate_text_sentiment, tokenize
from src.utils.calculations import (
    exponential_smoothing,
    normalize_score,
    weighted_average,
)


class SocialMediaAnalyzer(BaseAgent):
    """
    Agent that analyzes sentiment across social media platforms.

    Capabilities:
    - Fetches and analyzes tweets from Twitter/X
    - Fetches and analyzes Reddit posts from crypto subreddits
    - Calculates platform-weighted composite social sentiment
    - Tracks social volume and engagement metrics
    - Detects viral content and sentiment shifts
    """

    DEFAULT_CONFIG = {
        "platform_weights": {
            "twitter": 0.40,
            "reddit": 0.45,
            "telegram": 0.15,
        },
        "engagement_weight": 0.3,
        "influence_weight": 0.25,
        "recency_weight": 0.2,
        "min_posts_threshold": 3,
        "viral_threshold": 0.7,
        "max_posts_per_platform": 100,
        "enable_viral_detection": True,
    }

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        twitter_connector: Optional[TwitterConnector] = None,
        reddit_connector: Optional[RedditConnector] = None,
        log_level: str = "INFO",
    ):
        merged_config = {**self.DEFAULT_CONFIG, **(config or {})}
        super().__init__(
            name="social_media_analyzer",
            config=merged_config,
            log_level=log_level,
        )
        self.twitter = twitter_connector or TwitterConnector()
        self.reddit = reddit_connector or RedditConnector()
        self._historical_volume: List[int] = []

    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Execute social media sentiment analysis.

        Args:
            input_data: Optional input with keys:
                - asset: Filter for specific asset
                - platforms: List of platforms to analyze

        Returns:
            AgentResult with social sentiment data.
        """
        asset = input_data.get("asset", "BTC").upper()
        platforms = input_data.get("platforms", ["twitter", "reddit"])

        self.logger.info(f"Analyzing social sentiment for {asset} on {platforms}")

        # Collect data from each platform
        twitter_data = {"tweets": [], "sentiment": None}
        reddit_data = {"posts": [], "sentiment": None}
        all_items: List[Dict[str, Any]] = []

        # Twitter analysis
        if "twitter" in platforms:
            twitter_data = self._analyze_twitter(asset)

        # Reddit analysis
        if "reddit" in platforms:
            reddit_data = self._analyze_reddit(asset)

        # Combine all sentiment items
        sentiment_batch = SentimentBatch(asset_filter=asset)

        if twitter_data["sentiment"]:
            for item in twitter_data["sentiment"].items:
                sentiment_batch.add(item)

        if reddit_data["sentiment"]:
            for item in reddit_data["sentiment"].items:
                sentiment_batch.add(item)

        # Calculate composite social sentiment
        platform_scores = {}
        if twitter_data["sentiment"] and len(twitter_data["sentiment"]) > 0:
            platform_scores["twitter"] = twitter_data["sentiment"].weighted_average
        if reddit_data["sentiment"] and len(reddit_data["sentiment"]) > 0:
            platform_scores["reddit"] = reddit_data["sentiment"].weighted_average

        composite_sentiment = self._calculate_composite_sentiment(platform_scores)
        social_volume = self._calculate_social_volume(twitter_data, reddit_data)
        engagement_metrics = self._calculate_engagement_metrics(twitter_data, reddit_data)

        # Detect viral content
        viral_content = []
        if self.config["enable_viral_detection"]:
            viral_content = self._detect_viral_content(
                twitter_data.get("tweets", []),
                reddit_data.get("posts", []),
            )

        # Social momentum (rate of change)
        momentum = self._calculate_social_momentum(social_volume)

        result_data = {
            "asset": asset,
            "composite_sentiment": round(composite_sentiment, 4),
            "platform_sentiments": {
                k: round(v, 4) for k, v in platform_scores.items()
            },
            "social_volume": social_volume,
            "engagement_metrics": engagement_metrics,
            "viral_content": viral_content[:10],
            "social_momentum": round(momentum, 4),
            "total_data_points": len(sentiment_batch),
            "twitter_summary": {
                "tweet_count": len(twitter_data.get("tweets", [])),
                "sentiment": round(
                    twitter_data["sentiment"].weighted_average, 4
                ) if twitter_data["sentiment"] else 0.0,
            },
            "reddit_summary": {
                "post_count": len(reddit_data.get("posts", [])),
                "sentiment": round(
                    reddit_data["sentiment"].weighted_average, 4
                ) if reddit_data["sentiment"] else 0.0,
            },
        }

        warnings = []
        if len(sentiment_batch) < self.config["min_posts_threshold"]:
            warnings.append(
                f"Low data points ({len(sentiment_batch)}), sentiment may be unreliable"
            )

        return self._create_result(
            data=result_data,
            warnings=warnings,
        )

    def _analyze_twitter(self, asset: str) -> Dict[str, Any]:
        """Analyze Twitter sentiment for an asset."""
        tweets: List[Tweet] = []
        batch = SentimentBatch(asset_filter=asset, source_filter=DataSource.TWITTER)

        try:
            # Search for asset-related tweets
            search_query = asset.lower()
            results = self.twitter.search_tweets(search_query)

            for result in results:
                for tweet in result.tweets:
                    if asset in tweet.assets_mentioned or asset.lower() in tweet.text.lower():
                        tweets.append(tweet)

            # Also check influencers
            influencer_tweets = self.twitter.get_influencer_tweets(max_per_influencer=5)
            for tweet in influencer_tweets:
                if asset in tweet.assets_mentioned:
                    tweets.append(tweet)

            # Analyze each tweet
            for tweet in tweets:
                score, confidence = calculate_text_sentiment(tweet.text)

                # Adjust by engagement and influence
                engagement_boost = tweet.engagement_score * self.config["engagement_weight"]
                influence_boost = tweet.influence_score * self.config["influence_weight"]

                adjusted_confidence = min(1.0, confidence + engagement_boost + influence_boost)

                sentiment = SentimentData(
                    source=DataSource.TWITTER,
                    asset=asset,
                    score=SentimentScore(
                        score=score,
                        confidence=adjusted_confidence,
                        raw_scores={
                            "raw_score": score,
                            "raw_confidence": confidence,
                            "engagement": tweet.engagement_score,
                            "influence": tweet.influence_score,
                        },
                    ),
                    title=tweet.text[:200],
                    content=tweet.text,
                    author=tweet.author_username,
                    engagement={
                        "likes": tweet.like_count,
                        "retweets": tweet.retweet_count,
                        "replies": tweet.reply_count,
                    },
                    metadata={
                        "tweet_id": tweet.tweet_id,
                        "is_retweet": tweet.is_retweet,
                        "influence_score": tweet.influence_score,
                    },
                )
                batch.add(sentiment)

        except Exception as e:
            self.logger.error(f"Twitter analysis error: {e}")

        return {"tweets": tweets, "sentiment": batch}

    def _analyze_reddit(self, asset: str) -> Dict[str, Any]:
        """Analyze Reddit sentiment for an asset."""
        posts: List[RedditPost] = []
        batch = SentimentBatch(asset_filter=asset, source_filter=DataSource.REDDIT)

        try:
            # Fetch from relevant subreddits
            subreddits_to_check = ["cryptocurrency", "Bitcoin", "ethereum"]
            if asset in ("BTC",):
                subreddits_to_check.append("Bitcoin")
            elif asset in ("ETH",):
                subreddits_to_check.append("ethereum")

            for sub_name in subreddits_to_check:
                result = self.reddit.fetch_subreddit(sub_name, sort="hot", limit=25)
                for post in result.posts:
                    if asset in post.assets_mentioned or not post.assets_mentioned:
                        posts.append(post)

            # Analyze each post
            for post in posts:
                title_score, title_conf = calculate_text_sentiment(post.title)
                body_score, body_conf = 0.0, 0.0
                if post.selftext:
                    body_score, body_conf = calculate_text_sentiment(post.selftext)

                # Weighted combination
                if title_conf + body_conf > 0:
                    combined = (
                        title_score * 0.6 * title_conf + body_score * 0.4 * body_conf
                    ) / (0.6 * title_conf + 0.4 * body_conf + 0.001)
                    combined_conf = min(1.0, (title_conf + body_conf) / 2)
                else:
                    combined = 0.0
                    combined_conf = 0.0

                # Reddit-specific: upvote ratio as sentiment proxy
                upvote_signal = (post.upvote_ratio - 0.5) * 2  # Map to [-1, 1]
                blended_score = combined * 0.7 + upvote_signal * 0.3

                # Engagement boost
                engagement_boost = post.engagement_score * self.config["engagement_weight"]
                final_confidence = min(1.0, combined_conf + engagement_boost)

                sentiment = SentimentData(
                    source=DataSource.REDDIT,
                    asset=asset,
                    score=SentimentScore(
                        score=blended_score,
                        confidence=final_confidence,
                        raw_scores={
                            "title_score": title_score,
                            "body_score": body_score,
                            "upvote_signal": upvote_signal,
                            "engagement": post.engagement_score,
                        },
                    ),
                    title=post.title,
                    content=post.selftext[:500],
                    url=post.permalink,
                    author=post.author,
                    engagement={
                        "score": post.score,
                        "comments": post.num_comments,
                        "upvote_ratio": int(post.upvote_ratio * 100),
                    },
                    metadata={
                        "subreddit": post.subreddit,
                        "post_id": post.post_id,
                        "is_popular": post.is_popular,
                    },
                )
                batch.add(sentiment)

        except Exception as e:
            self.logger.error(f"Reddit analysis error: {e}")

        return {"posts": posts, "sentiment": batch}

    def _calculate_composite_sentiment(
        self, platform_scores: Dict[str, float]
    ) -> float:
        """Calculate weighted composite sentiment across platforms."""
        if not platform_scores:
            return 0.0

        weights = self.config["platform_weights"]
        values = []
        weight_list = []
        for platform, score in platform_scores.items():
            values.append(score)
            weight_list.append(weights.get(platform, 0.33))

        return weighted_average(values, weight_list)

    def _calculate_social_volume(
        self, twitter_data: Dict, reddit_data: Dict
    ) -> Dict[str, Any]:
        """Calculate social volume metrics."""
        tweet_count = len(twitter_data.get("tweets", []))
        post_count = len(reddit_data.get("posts", []))
        total = tweet_count + post_count

        self._historical_volume.append(total)

        return {
            "total_mentions": total,
            "twitter_mentions": tweet_count,
            "reddit_mentions": post_count,
            "volume_trend": self._calculate_volume_trend(),
        }

    def _calculate_volume_trend(self) -> str:
        """Calculate volume trend direction."""
        if len(self._historical_volume) < 2:
            return "stable"
        recent = self._historical_volume[-3:]
        if len(recent) < 2:
            return "stable"
        avg_recent = sum(recent) / len(recent)
        avg_older = sum(self._historical_volume[:-3] or [0]) / max(len(self._historical_volume[:-3] or [1]), 1)
        if avg_recent > avg_older * 1.2:
            return "increasing"
        elif avg_recent < avg_older * 0.8:
            return "decreasing"
        return "stable"

    def _calculate_engagement_metrics(
        self, twitter_data: Dict, reddit_data: Dict
    ) -> Dict[str, Any]:
        """Calculate engagement metrics across platforms."""
        tweets = twitter_data.get("tweets", [])
        posts = reddit_data.get("posts", [])

        avg_tweet_engagement = (
            sum(t.engagement_score for t in tweets) / len(tweets)
            if tweets else 0.0
        )
        avg_post_engagement = (
            sum(p.engagement_score for p in posts) / len(posts)
            if posts else 0.0
        )

        total_likes = sum(t.like_count for t in tweets)
        total_retweets = sum(t.retweet_count for t in tweets)
        total_reddit_score = sum(p.score for p in posts)
        total_comments = sum(p.num_comments for p in posts)

        return {
            "avg_tweet_engagement": round(avg_tweet_engagement, 4),
            "avg_post_engagement": round(avg_post_engagement, 4),
            "total_likes": total_likes,
            "total_retweets": total_retweets,
            "total_reddit_score": total_reddit_score,
            "total_comments": total_comments,
        }

    def _detect_viral_content(
        self, tweets: List[Tweet], posts: List[RedditPost]
    ) -> List[Dict[str, Any]]:
        """Detect viral or high-impact content."""
        viral = []
        threshold = self.config["viral_threshold"]

        for tweet in tweets:
            if tweet.engagement_score >= threshold:
                viral.append({
                    "platform": "twitter",
                    "text": tweet.text[:200],
                    "author": tweet.author_username,
                    "engagement_score": round(tweet.engagement_score, 4),
                    "likes": tweet.like_count,
                    "retweets": tweet.retweet_count,
                })

        for post in posts:
            if post.engagement_score >= threshold:
                viral.append({
                    "platform": "reddit",
                    "text": post.title,
                    "author": post.author,
                    "subreddit": post.subreddit,
                    "engagement_score": round(post.engagement_score, 4),
                    "score": post.score,
                    "comments": post.num_comments,
                })

        # Sort by engagement
        viral.sort(key=lambda x: x["engagement_score"], reverse=True)
        return viral

    def _calculate_social_momentum(self, current_volume: Dict[str, Any]) -> float:
        """Calculate social momentum based on volume change."""
        total = current_volume.get("total_mentions", 0)
        if len(self._historical_volume) < 2:
            return 0.0

        avg_volume = sum(self._historical_volume[:-1]) / max(len(self._historical_volume) - 1, 1)
        if avg_volume == 0:
            return 0.0

        momentum = (total - avg_volume) / avg_volume
        return normalize_score(momentum, -2.0, 2.0, -1.0, 1.0)

    def validate_config(self) -> List[str]:
        """Validate social media analyzer configuration."""
        issues = super().validate_config()
        weights = self.config.get("platform_weights", {})
        total = sum(weights.values())
        if abs(total - 1.0) > 0.01:
            issues.append(f"Platform weights sum to {total}, expected 1.0")
        return issues
