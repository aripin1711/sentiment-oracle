"""
Twitter/X API Connector for social media sentiment analysis.

Provides functionality to search tweets, track crypto influencers,
and extract sentiment signals from Twitter data.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

# Crypto influencer accounts to monitor
DEFAULT_INFLUENCERS: List[Dict[str, str]] = [
    {"username": "CryptoHayes", "name": "Arthur Hayes", "influence_score": 0.9},
    {"username": "VitalikButerin", "name": "Vitalik Buterin", "influence_score": 1.0},
    {"username": "elaborativocom", "name": "Elaborativo", "influence_score": 0.6},
    {"username": "CryptoKaleo", "name": "Kaleo", "influence_score": 0.8},
    {"username": "inversebrah", "name": "InverseBrah", "influence_score": 0.7},
    {"username": "TheBlock__", "name": "The Block", "influence_score": 0.85},
    {"username": "whale_alert", "name": "Whale Alert", "influence_score": 0.8},
    {"username": "CoinDesk", "name": "CoinDesk", "influence_score": 0.9},
    {"username": "Cointelegraph", "name": "Cointelegraph", "influence_score": 0.85},
]

# Crypto-related search queries
DEFAULT_SEARCH_QUERIES: List[str] = [
    "bitcoin",
    "ethereum",
    "crypto",
    "#BTC",
    "#ETH",
    "#crypto",
    "defi",
    "web3",
    "altcoin",
    "NFT",
]

# Sentiment-related keywords for tweet analysis
CRYPTO_HASHTAGS: List[str] = [
    "#Bitcoin", "#Ethereum", "#BTC", "#ETH", "#Crypto",
    "#DeFi", "#Web3", "#NFT", "#Blockchain", "#Altcoins",
    "#Solana", "#Cardano", "#Polkadot", "#Polygon",
]


@dataclass
class Tweet:
    """Represents a processed tweet."""

    tweet_id: str
    text: str
    author_username: str
    author_name: str
    created_at: Optional[datetime]
    retweet_count: int = 0
    like_count: int = 0
    reply_count: int = 0
    quote_count: int = 0
    impression_count: int = 0
    is_retweet: bool = False
    is_reply: bool = False
    language: str = "en"
    hashtags: List[str] = field(default_factory=list)
    mentions: List[str] = field(default_factory=list)
    urls: List[str] = field(default_factory=list)
    assets_mentioned: List[str] = field(default_factory=list)
    influence_score: float = 0.5

    @property
    def engagement_score(self) -> float:
        """Calculate normalized engagement score."""
        import math
        total = (
            self.retweet_count * 3
            + self.like_count * 1
            + self.reply_count * 2
            + self.quote_count * 2
        )
        return min(1.0, math.log1p(total) / 12.0)

    @property
    def is_high_engagement(self) -> bool:
        """Check if tweet has high engagement."""
        return self.engagement_score >= 0.5

    @property
    def is_original_content(self) -> bool:
        """Check if this is original content (not retweet or reply)."""
        return not self.is_retweet and not self.is_reply

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "tweet_id": self.tweet_id,
            "text": self.text,
            "author_username": self.author_username,
            "author_name": self.author_name,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "retweet_count": self.retweet_count,
            "like_count": self.like_count,
            "reply_count": self.reply_count,
            "quote_count": self.quote_count,
            "engagement_score": round(self.engagement_score, 4),
            "is_retweet": self.is_retweet,
            "is_reply": self.is_reply,
            "hashtags": self.hashtags,
            "assets_mentioned": self.assets_mentioned,
            "influence_score": self.influence_score,
        }


@dataclass
class TwitterSearchResult:
    """Result container for a Twitter search query."""

    query: str
    tweets: List[Tweet]
    total_results: int
    fetched_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def average_engagement(self) -> float:
        """Average engagement score across all tweets."""
        if not self.tweets:
            return 0.0
        return sum(t.engagement_score for t in self.tweets) / len(self.tweets)

    @property
    def unique_authors(self) -> int:
        """Count of unique tweet authors."""
        return len(set(t.author_username for t in self.tweets))


class TwitterConnector:
    """
    Twitter/X API connector for crypto sentiment analysis.

    Handles authentication, tweet searching, influencer tracking,
    and data extraction for sentiment pipeline processing.
    """

    API_BASE = "https://api.twitter.com/2"

    def __init__(
        self,
        bearer_token: str = "",
        api_key: str = "",
        api_secret: str = "",
        max_results: int = 100,
        request_timeout: int = 30,
    ):
        self.bearer_token = bearer_token
        self.api_key = api_key
        self.api_secret = api_secret
        self.max_results = min(max_results, 100)  # Twitter API limit
        self.request_timeout = request_timeout
        self._session: Optional[requests.Session] = None
        self._rate_limit_remaining = 300
        self._rate_limit_reset: float = 0
        self.influencers = DEFAULT_INFLUENCERS.copy()

    @property
    def is_configured(self) -> bool:
        """Check if the connector has valid credentials."""
        return bool(self.bearer_token)

    @property
    def session(self) -> requests.Session:
        """Get or create authenticated HTTP session."""
        if self._session is None:
            self._session = requests.Session()
            if self.bearer_token:
                self._session.headers.update({
                    "Authorization": f"Bearer {self.bearer_token}",
                    "Content-Type": "application/json",
                })
        return self._session

    def close(self) -> None:
        """Close the HTTP session."""
        if self._session:
            self._session.close()
            self._session = None

    def _check_rate_limit(self) -> bool:
        """Check if we're within rate limits."""
        if time.time() < self._rate_limit_reset:
            if self._rate_limit_remaining <= 0:
                logger.warning("Twitter API rate limit reached")
                return False
        return True

    def search_tweets(
        self,
        query: str,
        max_results: Optional[int] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> TwitterSearchResult:
        """
        Search for tweets matching a query.

        Args:
            query: Search query string.
            max_results: Maximum results to return.
            start_time: Search start time filter.
            end_time: Search end time filter.

        Returns:
            TwitterSearchResult with found tweets.
        """
        if not self.is_configured:
            logger.warning("Twitter connector not configured, returning mock data")
            return self._generate_mock_results(query)

        if not self._check_rate_limit():
            return TwitterSearchResult(
                query=query, tweets=[], total_results=0
            )

        max_results = max_results or self.max_results
        params = {
            "query": query,
            "max_results": min(max_results, 100),
            "tweet.fields": "created_at,public_metrics,lang,entities",
            "expansions": "author_id",
            "user.fields": "name,username,public_metrics",
        }
        if start_time:
            params["start_time"] = start_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        if end_time:
            params["end_time"] = end_time.strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            response = self.session.get(
                f"{self.API_BASE}/tweets/search/recent",
                params=params,
                timeout=self.request_timeout,
            )

            # Update rate limit info
            self._rate_limit_remaining = int(
                response.headers.get("x-rate-limit-remaining", 300)
            )
            self._rate_limit_reset = float(
                response.headers.get("x-rate-limit-reset", time.time() + 900)
            )

            response.raise_for_status()
            data = response.json()

            tweets = self._parse_tweets_response(data)
            return TwitterSearchResult(
                query=query,
                tweets=tweets,
                total_results=data.get("meta", {}).get("result_count", len(tweets)),
            )

        except requests.RequestException as e:
            logger.error(f"Twitter API error for query '{query}': {e}")
            return TwitterSearchResult(
                query=query, tweets=[], total_results=0
            )

    def _parse_tweets_response(self, data: Dict[str, Any]) -> List[Tweet]:
        """Parse Twitter API v2 response into Tweet objects."""
        tweets: List[Tweet] = []
        includes = data.get("includes", {})
        users_map: Dict[str, Dict[str, Any]] = {}
        for user in includes.get("users", []):
            users_map[user["id"]] = user

        for tweet_data in data.get("data", []):
            author_id = tweet_data.get("author_id", "")
            author_info = users_map.get(author_id, {})

            metrics = tweet_data.get("public_metrics", {})
            entities = tweet_data.get("entities", {})

            hashtags = [h["tag"] for h in entities.get("hashtags", [])]
            mentions = [m["username"] for m in entities.get("mentions", [])]
            urls = [u["expanded_url"] for u in entities.get("urls", [])]

            text = tweet_data.get("text", "")
            is_retweet = text.startswith("RT @")
            is_reply = tweet_data.get("in_reply_to_user_id") is not None

            # Detect assets
            assets = self._detect_crypto_assets(text)

            # Calculate author influence
            influence = 0.5
            followers = author_info.get("public_metrics", {}).get("followers_count", 0)
            if followers > 1000000:
                influence = 1.0
            elif followers > 100000:
                influence = 0.8
            elif followers > 10000:
                influence = 0.6

            created_at = None
            if "created_at" in tweet_data:
                try:
                    created_at = datetime.fromisoformat(
                        tweet_data["created_at"].replace("Z", "+00:00")
                    )
                except (ValueError, AttributeError):
                    pass

            tweet = Tweet(
                tweet_id=tweet_data["id"],
                text=text,
                author_username=author_info.get("username", "unknown"),
                author_name=author_info.get("name", "Unknown"),
                created_at=created_at,
                retweet_count=metrics.get("retweet_count", 0),
                like_count=metrics.get("like_count", 0),
                reply_count=metrics.get("reply_count", 0),
                quote_count=metrics.get("quote_count", 0),
                impression_count=metrics.get("impression_count", 0),
                is_retweet=is_retweet,
                is_reply=is_reply,
                language=tweet_data.get("lang", "en"),
                hashtags=hashtags,
                mentions=mentions,
                urls=urls,
                assets_mentioned=assets,
                influence_score=influence,
            )
            tweets.append(tweet)

        return tweets

    def _detect_crypto_assets(self, text: str) -> List[str]:
        """Detect cryptocurrency assets mentioned in tweet text."""
        patterns = {
            "BTC": [r'\bBTC\b', r'\bBitcoin\b', r'\#Bitcoin\b', r'\#BTC\b'],
            "ETH": [r'\bETH\b', r'\bEthereum\b', r'\#Ethereum\b', r'\#ETH\b'],
            "SOL": [r'\bSOL\b', r'\bSolana\b'],
            "ADA": [r'\bADA\b', r'\bCardano\b'],
            "DOGE": [r'\bDOGE\b', r'\bDogecoin\b'],
            "XRP": [r'\bXRP\b', r'\bRipple\b'],
            "BNB": [r'\bBNB\b'],
            "MATIC": [r'\bMATIC\b', r'\bPolygon\b'],
            "AVAX": [r'\bAVAX\b', r'\bAvalanche\b'],
            "LINK": [r'\bLINK\b', r'\bChainlink\b'],
        }
        detected = []
        for asset, asset_patterns in patterns.items():
            for pattern in asset_patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    if asset not in detected:
                        detected.append(asset)
                    break
        return detected

    def _generate_mock_results(self, query: str) -> TwitterSearchResult:
        """Generate mock tweet results for testing/demo."""
        import random
        mock_tweets: List[Tweet] = []
        sentiments = [
            ("BTC looking super bullish! Price target $100K 🚀 #Bitcoin", "CryptoFan"),
            ("Market is getting nervous about the Fed meeting. Stay cautious.", "MarketWatch"),
            ("Huge whale movement detected! 5000 BTC moved to exchange 🐋", "WhaleTracker"),
            ("Ethereum merge was a success! ETH to the moon! 🌙", "ETHMaxi"),
            ("This bear market is brutal. Remember to manage your risk.", "RiskTrader"),
        ]
        for i, (text, author) in enumerate(sentiments[:3]):
            tweet = Tweet(
                tweet_id=f"mock_{query}_{i}",
                text=text,
                author_username=author,
                author_name=author,
                created_at=datetime.now(timezone.utc),
                retweet_count=random.randint(10, 500),
                like_count=random.randint(50, 2000),
                reply_count=random.randint(5, 100),
                assets_mentioned=self._detect_crypto_assets(text),
            )
            mock_tweets.append(tweet)

        return TwitterSearchResult(
            query=query,
            tweets=mock_tweets,
            total_results=len(mock_tweets),
        )

    def search_crypto_tweets(
        self, asset: Optional[str] = None
    ) -> List[TwitterSearchResult]:
        """Search for crypto-related tweets across multiple queries."""
        results: List[TwitterSearchResult] = []
        queries = DEFAULT_SEARCH_QUERIES[:5]  # Limit to avoid rate limits
        if asset:
            queries = [asset.lower(), f"#{asset.upper()}", f"{asset.lower()} price"]

        for query in queries:
            result = self.search_tweets(query)
            results.append(result)
        return results

    def get_influencer_tweets(
        self, max_per_influencer: int = 10
    ) -> List[Tweet]:
        """Get recent tweets from crypto influencers."""
        all_tweets: List[Tweet] = []
        for influencer in self.influencers[:5]:  # Limit to avoid rate limits
            username = influencer["username"]
            result = self.search_tweets(
                f"from:{username}",
                max_results=max_per_influencer,
            )
            for tweet in result.tweets:
                tweet.influence_score = influencer.get("influence_score", 0.5)
            all_tweets.extend(result.tweets)
        return all_tweets

    def get_trending_crypto_hashtags(self) -> List[Dict[str, Any]]:
        """Get trending crypto-related hashtags."""
        # Simulate trending hashtags analysis
        trending = []
        for hashtag in CRYPTO_HASHTAGS[:10]:
            trending.append({
                "hashtag": hashtag,
                "tweet_count": 0,  # Would be populated from API
                "sentiment": 0.0,
            })
        return trending

    def add_influencer(
        self, username: str, name: str, influence_score: float = 0.7
    ) -> None:
        """Add an influencer to the tracking list."""
        self.influencers.append({
            "username": username,
            "name": name,
            "influence_score": min(1.0, max(0.0, influence_score)),
        })
