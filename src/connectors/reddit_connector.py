"""
Reddit API Connector for crypto sentiment analysis.

Fetches and analyzes posts and comments from cryptocurrency-related
subreddits for sentiment signal extraction.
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

# Default subreddits to monitor
DEFAULT_SUBREDDITS: List[Dict[str, Any]] = [
    {"name": "cryptocurrency", "weight": 1.0, "description": "Main crypto subreddit"},
    {"name": "Bitcoin", "weight": 0.9, "description": "Bitcoin-focused"},
    {"name": "ethereum", "weight": 0.9, "description": "Ethereum-focused"},
    {"name": "CryptoMarkets", "weight": 0.8, "description": "Crypto market discussion"},
    {"name": "altcoin", "weight": 0.6, "description": "Altcoin discussion"},
    {"name": "defi", "weight": 0.7, "description": "DeFi focused"},
    {"name": "solana", "weight": 0.5, "description": "Solana ecosystem"},
    {"name": "CryptoCurrency", "weight": 0.5, "description": "Alternative crypto sub"},
]

# Sort types for Reddit posts
SORT_TYPES = ["hot", "new", "top", "rising"]
TIME_FILTERS = ["hour", "day", "week", "month", "year", "all"]


@dataclass
class RedditPost:
    """Represents a Reddit post."""

    post_id: str
    title: str
    selftext: str
    subreddit: str
    author: str
    score: int  # upvotes - downvotes
    upvote_ratio: float
    num_comments: int
    created_utc: Optional[datetime]
    url: str
    permalink: str
    is_self: bool = True
    link_flair_text: Optional[str] = None
    domain: Optional[str] = None
    over_18: bool = False
    assets_mentioned: List[str] = field(default_factory=list)
    comments: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def engagement_score(self) -> float:
        """Calculate normalized engagement score."""
        import math
        # Weight score heavily, comments moderately
        raw = self.score * 1.0 + self.num_comments * 0.5
        return min(1.0, math.log1p(max(0, raw)) / 12.0)

    @property
    def full_text(self) -> str:
        """Get combined title and body text."""
        parts = [self.title]
        if self.selftext:
            parts.append(self.selftext)
        return " ".join(parts)

    @property
    def is_popular(self) -> bool:
        """Check if the post is popular (high engagement)."""
        return self.score > 100 and self.num_comments > 20

    @property
    def is_controversial(self) -> bool:
        """Check if the post is controversial."""
        return 0.4 <= self.upvote_ratio <= 0.6 and self.score > 50

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "post_id": self.post_id,
            "title": self.title,
            "selftext": self.selftext[:500],
            "subreddit": self.subreddit,
            "author": self.author,
            "score": self.score,
            "upvote_ratio": self.upvote_ratio,
            "num_comments": self.num_comments,
            "created_utc": self.created_utc.isoformat() if self.created_utc else None,
            "url": self.url,
            "permalink": self.permalink,
            "is_self": self.is_self,
            "flair": self.link_flair_text,
            "engagement_score": round(self.engagement_score, 4),
            "assets_mentioned": self.assets_mentioned,
            "is_popular": self.is_popular,
            "is_controversial": self.is_controversial,
        }


@dataclass
class RedditSearchResult:
    """Container for Reddit search results."""

    subreddit: str
    sort_type: str
    posts: List[RedditPost]
    after: Optional[str] = None  # pagination cursor
    fetched_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def total_score(self) -> int:
        """Sum of all post scores."""
        return sum(p.score for p in self.posts)

    @property
    def average_score(self) -> float:
        """Average post score."""
        if not self.posts:
            return 0.0
        return self.total_score / len(self.posts)

    @property
    def average_upvote_ratio(self) -> float:
        """Average upvote ratio."""
        if not self.posts:
            return 0.5
        return sum(p.upvote_ratio for p in self.posts) / len(self.posts)


class RedditConnector:
    """
    Reddit API connector for crypto subreddit analysis.

    Handles authentication, post fetching, comment retrieval,
    and data extraction for sentiment pipeline processing.
    """

    API_BASE = "https://www.reddit.com"
    OAUTH_BASE = "https://oauth.reddit.com"

    def __init__(
        self,
        client_id: str = "",
        client_secret: str = "",
        user_agent: str = "SentimentOracle/1.0",
        request_timeout: int = 30,
        max_posts_per_sub: int = 25,
    ):
        self.client_id = client_id
        self.client_secret = client_secret
        self.user_agent = user_agent
        self.request_timeout = request_timeout
        self.max_posts_per_sub = max_posts_per_sub
        self._session: Optional[requests.Session] = None
        self._access_token: Optional[str] = None
        self._token_expires: float = 0
        self.subreddits = DEFAULT_SUBREDDITS.copy()

    @property
    def is_configured(self) -> bool:
        """Check if the connector has valid credentials."""
        return bool(self.client_id and self.client_secret)

    @property
    def session(self) -> requests.Session:
        """Get or create HTTP session."""
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update({"User-Agent": self.user_agent})
        return self._session

    def close(self) -> None:
        """Close the HTTP session."""
        if self._session:
            self._session.close()
            self._session = None

    def _get_access_token(self) -> Optional[str]:
        """Get OAuth2 access token from Reddit."""
        if not self.is_configured:
            return None
        if self._access_token and time.time() < self._token_expires:
            return self._access_token

        try:
            auth = requests.auth.HTTPBasicAuth(
                self.client_id, self.client_secret
            )
            data = {
                "grant_type": "client_credentials",
            }
            headers = {"User-Agent": self.user_agent}
            response = requests.post(
                f"{self.API_BASE}/api/v1/access_token",
                auth=auth,
                data=data,
                headers=headers,
                timeout=self.request_timeout,
            )
            response.raise_for_status()
            token_data = response.json()
            self._access_token = token_data["access_token"]
            self._token_expires = time.time() + token_data.get("expires_in", 3600)
            return self._access_token

        except Exception as e:
            logger.error(f"Failed to get Reddit access token: {e}")
            return None

    def fetch_subreddit(
        self,
        subreddit: str,
        sort: str = "hot",
        time_filter: str = "day",
        limit: int = 25,
    ) -> RedditSearchResult:
        """
        Fetch posts from a subreddit.

        Args:
            subreddit: Subreddit name (without r/ prefix).
            sort: Sort type (hot, new, top, rising).
            time_filter: Time filter for top sort.
            limit: Maximum posts to fetch.

        Returns:
            RedditSearchResult with fetched posts.
        """
        if not self.is_configured:
            logger.warning("Reddit not configured, returning mock data")
            return self._generate_mock_results(subreddit, sort)

        limit = min(limit, self.max_posts_per_sub)
        token = self._get_access_token()

        if token:
            url = f"{self.OAUTH_BASE}/r/{subreddit}/{sort}"
            headers = {"Authorization": f"Bearer {token}"}
        else:
            url = f"{self.API_BASE}/r/{subreddit}/{sort}.json"
            headers = {}

        params = {"limit": limit, "raw_json": 1}
        if sort == "top":
            params["t"] = time_filter

        try:
            response = self.session.get(
                url,
                params=params,
                headers=headers,
                timeout=self.request_timeout,
            )
            response.raise_for_status()
            data = response.json()

            posts = self._parse_listing(data)
            after = data.get("data", {}).get("after")

            return RedditSearchResult(
                subreddit=subreddit,
                sort_type=sort,
                posts=posts,
                after=after,
            )

        except requests.RequestException as e:
            logger.error(f"Reddit API error for r/{subreddit}: {e}")
            return RedditSearchResult(
                subreddit=subreddit, sort_type=sort, posts=[]
            )

    def _parse_listing(self, data: Dict[str, Any]) -> List[RedditPost]:
        """Parse Reddit listing response into RedditPost objects."""
        posts: List[RedditPost] = []
        children = data.get("data", {}).get("children", [])

        for child in children:
            post_data = child.get("data", {})
            if post_data.get("stickied"):
                continue  # Skip stickied posts

            # Parse creation time
            created_utc = None
            if "created_utc" in post_data:
                created_utc = datetime.fromtimestamp(
                    post_data["created_utc"], tz=timezone.utc
                )

            # Detect crypto assets
            text = f"{post_data.get('title', '')} {post_data.get('selftext', '')}"
            assets = self._detect_assets(text)

            post = RedditPost(
                post_id=post_data.get("id", ""),
                title=post_data.get("title", ""),
                selftext=post_data.get("selftext", "")[:2000],
                subreddit=post_data.get("subreddit", ""),
                author=post_data.get("author", "[deleted]"),
                score=post_data.get("score", 0),
                upvote_ratio=post_data.get("upvote_ratio", 0.5),
                num_comments=post_data.get("num_comments", 0),
                created_utc=created_utc,
                url=post_data.get("url", ""),
                permalink=f"https://reddit.com{post_data.get('permalink', '')}",
                is_self=post_data.get("is_self", True),
                link_flair_text=post_data.get("link_flair_text"),
                domain=post_data.get("domain"),
                over_18=post_data.get("over_18", False),
                assets_mentioned=assets,
            )
            posts.append(post)

        return posts

    def _detect_assets(self, text: str) -> List[str]:
        """Detect cryptocurrency assets in text."""
        patterns = {
            "BTC": [r'\bBTC\b', r'\bBitcoin\b', r'\bbtc\b'],
            "ETH": [r'\bETH\b', r'\bEthereum\b', r'\beth\b'],
            "SOL": [r'\bSOL\b', r'\bSolana\b'],
            "ADA": [r'\bADA\b', r'\bCardano\b'],
            "DOGE": [r'\bDOGE\b', r'\bDogecoin\b'],
            "XRP": [r'\bXRP\b', r'\bRipple\b'],
            "DOT": [r'\bDOT\b', r'\bPolkadot\b'],
            "MATIC": [r'\bMATIC\b', r'\bPolygon\b'],
            "AVAX": [r'\bAVAX\b', r'\bAvalanche\b'],
            "LINK": [r'\bLINK\b', r'\bChainlink\b'],
            "UNI": [r'\bUNI\b', r'\bUniswap\b'],
            "AAVE": [r'\bAAVE\b'],
            "LTC": [r'\bLTC\b', r'\bLitecoin\b'],
        }
        detected = []
        for asset, asset_patterns in patterns.items():
            for pattern in asset_patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    if asset not in detected:
                        detected.append(asset)
                    break
        return detected

    def _generate_mock_results(
        self, subreddit: str, sort: str
    ) -> RedditSearchResult:
        """Generate mock results for testing."""
        import random
        mock_posts: List[RedditPost] = []
        titles_and_texts = [
            ("Bitcoin is showing incredible strength at $95K support", "Looking at the charts, BTC has bounced off the $95K level three times now. This is extremely bullish. Accumulation phase is real."),
            ("Fed announces rate decision - impact on crypto?", "The Federal Reserve is expected to announce their rate decision tomorrow. What do you think this will mean for BTC and ETH?"),
            ("My portfolio is 80% down, should I sell?", "I'm down 80% on my altcoin portfolio. Should I cut my losses and move to BTC/ETH or hold?"),
            ("DeFi TVL reaches new all-time high", "Total value locked in DeFi protocols has surpassed previous highs. Ethereum still dominates with 60% share."),
            ("WARNING: Major exchange hack reported", "Reports are coming in that a major exchange has been hacked. Users are advised to withdraw funds to cold storage immediately."),
        ]
        for i, (title, text) in enumerate(titles_and_texts[:3]):
            post = RedditPost(
                post_id=f"mock_{subreddit}_{i}",
                title=title,
                selftext=text,
                subreddit=subreddit,
                author=f"crypto_user_{i}",
                score=random.randint(-50, 2000),
                upvote_ratio=random.uniform(0.5, 0.99),
                num_comments=random.randint(5, 500),
                created_utc=datetime.now(timezone.utc),
                url=f"https://reddit.com/r/{subreddit}/comments/mock{i}",
                permalink=f"/r/{subreddit}/comments/mock{i}",
                assets_mentioned=self._detect_assets(f"{title} {text}"),
            )
            mock_posts.append(post)

        return RedditSearchResult(
            subreddit=subreddit, sort_type=sort, posts=mock_posts
        )

    def fetch_all_subreddits(
        self,
        sort: str = "hot",
        time_filter: str = "day",
    ) -> List[RedditSearchResult]:
        """Fetch posts from all configured subreddits."""
        results: List[RedditSearchResult] = []
        for sub_config in self.subreddits:
            name = sub_config["name"]
            result = self.fetch_subreddit(
                name, sort=sort, time_filter=time_filter,
                limit=self.max_posts_per_sub,
            )
            results.append(result)
        return results

    def search_subreddit(
        self, subreddit: str, query: str, sort: str = "relevance",
        limit: int = 25,
    ) -> RedditSearchResult:
        """Search for posts within a subreddit."""
        if not self.is_configured:
            return self._generate_mock_results(subreddit, sort)

        token = self._get_access_token()
        url = f"{self.OAUTH_BASE}/r/{subreddit}/search"
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        params = {
            "q": query,
            "restrict_sr": True,
            "sort": sort,
            "limit": min(limit, self.max_posts_per_sub),
            "raw_json": 1,
        }

        try:
            response = self.session.get(
                url, params=params, headers=headers,
                timeout=self.request_timeout,
            )
            response.raise_for_status()
            data = response.json()
            posts = self._parse_listing(data)
            return RedditSearchResult(
                subreddit=subreddit, sort_type=sort, posts=posts
            )
        except requests.RequestException as e:
            logger.error(f"Reddit search error: {e}")
            return RedditSearchResult(
                subreddit=subreddit, sort_type=sort, posts=[]
            )

    def add_subreddit(
        self, name: str, weight: float = 0.5, description: str = ""
    ) -> None:
        """Add a subreddit to the monitoring list."""
        self.subreddits.append({
            "name": name,
            "weight": min(1.0, max(0.0, weight)),
            "description": description,
        })

    def remove_subreddit(self, name: str) -> bool:
        """Remove a subreddit from monitoring. Returns True if found."""
        original_count = len(self.subreddits)
        self.subreddits = [
            s for s in self.subreddits if s["name"].lower() != name.lower()
        ]
        return len(self.subreddits) < original_count

    def get_subreddit_weights(self) -> Dict[str, float]:
        """Get subreddit weights for weighted analysis."""
        return {s["name"]: s["weight"] for s in self.subreddits}

    def filter_posts_by_score(
        self, posts: List[RedditPost], min_score: int = 0
    ) -> List[RedditPost]:
        """Filter posts by minimum score."""
        return [p for p in posts if p.score >= min_score]

    def filter_posts_by_engagement(
        self, posts: List[RedditPost], min_engagement: float = 0.1
    ) -> List[RedditPost]:
        """Filter posts by minimum engagement score."""
        return [p for p in posts if p.engagement_score >= min_engagement]
