"""
RSS Feed Connector for crypto news sources.

Fetches and parses RSS feeds from major cryptocurrency news outlets,
extracting articles with metadata for sentiment analysis.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

# Default crypto news RSS feeds
DEFAULT_FEEDS: List[Dict[str, str]] = [
    {
        "name": "CoinDesk",
        "url": "https://www.coindesk.com/arc/outboundfeeds/rss/",
        "category": "news",
    },
    {
        "name": "CoinTelegraph",
        "url": "https://cointelegraph.com/rss",
        "category": "news",
    },
    {
        "name": "Bitcoin Magazine",
        "url": "https://bitcoinmagazine.com/feed",
        "category": "news",
    },
    {
        "name": "CryptoSlate",
        "url": "https://cryptoslate.com/feed/",
        "category": "news",
    },
    {
        "name": "Decrypt",
        "url": "https://decrypt.co/feed",
        "category": "news",
    },
    {
        "name": "The Block",
        "url": "https://www.theblock.co/rss.xml",
        "category": "news",
    },
]

# Common cryptocurrency asset patterns for extraction
ASSET_PATTERNS: Dict[str, List[str]] = {
    "BTC": ["bitcoin", "btc", "satoshi"],
    "ETH": ["ethereum", "eth", "ether", "vitalik"],
    "SOL": ["solana", "sol"],
    "ADA": ["cardano", "ada"],
    "DOT": ["polkadot", "dot"],
    "MATIC": ["polygon", "matic"],
    "AVAX": ["avalanche", "avax"],
    "LINK": ["chainlink", "link"],
    "XRP": ["ripple", "xrp"],
    "DOGE": ["dogecoin", "doge"],
    "BNB": ["binance coin", "bnb", "binance"],
    "UNI": ["uniswap", "uni"],
    "AAVE": ["aave"],
    "LTC": ["litecoin", "ltc"],
    "ATOM": ["cosmos", "atom"],
}


@dataclass
class FeedArticle:
    """Represents a parsed RSS feed article."""

    title: str
    link: str
    description: str
    published: Optional[datetime]
    source_name: str
    category: str
    author: Optional[str] = None
    content: Optional[str] = None
    image_url: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    assets_mentioned: List[str] = field(default_factory=list)
    article_id: str = ""

    def __post_init__(self) -> None:
        if not self.article_id:
            self.article_id = hashlib.md5(
                f"{self.source_name}:{self.link}".encode()
            ).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "article_id": self.article_id,
            "title": self.title,
            "link": self.link,
            "description": self.description,
            "published": self.published.isoformat() if self.published else None,
            "source_name": self.source_name,
            "category": self.category,
            "author": self.author,
            "content": self.content,
            "image_url": self.image_url,
            "tags": self.tags,
            "assets_mentioned": self.assets_mentioned,
        }


@dataclass
class FeedConfig:
    """Configuration for a single RSS feed."""

    name: str
    url: str
    category: str = "news"
    max_articles: int = 50
    timeout: int = 30
    user_agent: str = "SentimentOracle/1.0 (RSS Reader)"

    @property
    def domain(self) -> str:
        """Extract domain from feed URL."""
        return urlparse(self.url).netloc


class RSSConnector:
    """
    RSS Feed connector for fetching crypto news articles.

    Handles feed discovery, article parsing, content extraction,
    and asset detection from RSS/Atom feed content.
    """

    def __init__(
        self,
        feeds: Optional[List[Dict[str, str]]] = None,
        max_articles_per_feed: int = 50,
        request_timeout: int = 30,
        user_agent: str = "SentimentOracle/1.0",
    ):
        self.feeds = [
            FeedConfig(
                name=f.get("name", "Unknown"),
                url=f["url"],
                category=f.get("category", "news"),
                max_articles=max_articles_per_feed,
                timeout=request_timeout,
                user_agent=user_agent,
            )
            for f in (feeds or DEFAULT_FEEDS)
        ]
        self.max_articles_per_feed = max_articles_per_feed
        self.request_timeout = request_timeout
        self.user_agent = user_agent
        self._session: Optional[requests.Session] = None
        self._last_fetch_times: Dict[str, float] = {}

    @property
    def session(self) -> requests.Session:
        """Get or create HTTP session."""
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update({
                "User-Agent": self.user_agent,
                "Accept": "application/rss+xml, application/xml, text/xml",
            })
        return self._session

    def close(self) -> None:
        """Close the HTTP session."""
        if self._session:
            self._session.close()
            self._session = None

    def fetch_feed(self, feed_config: FeedConfig) -> List[FeedArticle]:
        """
        Fetch and parse a single RSS feed.

        Args:
            feed_config: Configuration for the feed to fetch.

        Returns:
            List of parsed FeedArticle objects.
        """
        articles: List[FeedArticle] = []
        try:
            logger.info(f"Fetching RSS feed: {feed_config.name} ({feed_config.url})")
            response = self.session.get(
                feed_config.url,
                timeout=feed_config.timeout,
            )
            response.raise_for_status()

            # Parse XML using built-in xml.etree (no feedparser dependency)
            articles = self._parse_feed_content(
                response.text,
                feed_config,
            )
            self._last_fetch_times[feed_config.name] = time.time()
            logger.info(
                f"Fetched {len(articles)} articles from {feed_config.name}"
            )

        except requests.RequestException as e:
            logger.error(f"Error fetching feed {feed_config.name}: {e}")
        except Exception as e:
            logger.error(f"Unexpected error parsing feed {feed_config.name}: {e}")

        return articles[:feed_config.max_articles]

    def _parse_feed_content(
        self, content: str, feed_config: FeedConfig
    ) -> List[FeedArticle]:
        """Parse RSS/Atom XML content into articles."""
        import xml.etree.ElementTree as ET

        articles: List[FeedArticle] = []
        try:
            root = ET.fromstring(content)
        except ET.ParseError:
            logger.warning(f"Failed to parse XML for {feed_config.name}")
            return []

        # Handle RSS 2.0 format
        items = root.findall(".//item")
        if not items:
            # Handle Atom format
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            items = root.findall(".//atom:entry", ns)

        for item in items:
            article = self._parse_item(item, feed_config)
            if article:
                articles.append(article)

        return articles

    def _parse_item(
        self, item: Any, feed_config: FeedConfig
    ) -> Optional[FeedArticle]:
        """Parse a single RSS/Atom item into a FeedArticle."""
        ns = {"atom": "http://www.w3.org/2005/Atom", "dc": "http://purl.org/dc/elements/1.1/", "content": "http://purl.org/rss/1.0/modules/content/"}

        # Extract title
        title_elem = item.find("title")
        if title_elem is None:
            title_elem = item.find("atom:title", ns)
        title = title_elem.text if title_elem is not None and title_elem.text else ""
        if not title:
            return None
        title = title.strip()

        # Extract link
        link_elem = item.find("link")
        if link_elem is not None:
            link = link_elem.text or link_elem.get("href", "")
        else:
            link_atom = item.find("atom:link", ns)
            link = link_atom.get("href", "") if link_atom is not None else ""
        link = (link or "").strip()

        # Extract description
        desc_elem = item.find("description")
        if desc_elem is None:
            desc_elem = item.find("atom:summary", ns)
        description = desc_elem.text if desc_elem is not None and desc_elem.text else ""
        description = self._strip_html(description).strip()

        # Extract content (full content if available)
        content_elem = item.find("content:encoded", ns)
        if content_elem is None:
            content_elem = item.find("atom:content", ns)
        content_text = content_elem.text if content_elem is not None and content_elem.text else None
        if content_text:
            content_text = self._strip_html(content_text).strip()

        # Extract publication date
        pub_date = None
        for date_tag in ["pubDate", "dc:date", "atom:published", "atom:updated"]:
            date_elem = item.find(date_tag) or item.find(date_tag, ns)
            if date_elem is not None and date_elem.text:
                pub_date = self._parse_date(date_elem.text)
                if pub_date:
                    break

        # Extract author
        author = None
        for author_tag in ["author", "dc:creator", "atom:author/atom:name"]:
            author_elem = item.find(author_tag) or item.find(author_tag, ns)
            if author_elem is not None:
                author = author_elem.text or author_elem.find("atom:name", ns)
                if hasattr(author, 'text'):
                    author = author.text
                if author:
                    break

        # Extract tags/categories
        tags: List[str] = []
        for cat_elem in item.findall("category"):
            if cat_elem.text:
                tags.append(cat_elem.text.strip())
        for cat_elem in item.findall("atom:category", ns):
            term = cat_elem.get("term", "")
            if term:
                tags.append(term)

        # Detect mentioned assets
        full_text = f"{title} {description} {content_text or ''}"
        assets = self._detect_assets(full_text)

        return FeedArticle(
            title=title,
            link=link,
            description=description,
            published=pub_date,
            source_name=feed_config.name,
            category=feed_config.category,
            author=author,
            content=content_text,
            tags=tags,
            assets_mentioned=assets,
        )

    def _strip_html(self, html: str) -> str:
        """Remove HTML tags from text."""
        if not html:
            return ""
        clean = re.sub(r'<[^>]+>', ' ', html)
        clean = re.sub(r'&\w+;', ' ', clean)
        clean = re.sub(r'\s+', ' ', clean)
        return clean.strip()

    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Parse various date formats into datetime."""
        formats = [
            "%a, %d %b %Y %H:%M:%S %z",
            "%a, %d %b %Y %H:%M:%S GMT",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S.%f%z",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d",
        ]
        for fmt in formats:
            try:
                dt = datetime.strptime(date_str.strip(), fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
            except ValueError:
                continue
        return None

    def _detect_assets(self, text: str) -> List[str]:
        """Detect cryptocurrency assets mentioned in text."""
        text_lower = text.lower()
        detected: List[str] = []
        for asset, patterns in ASSET_PATTERNS.items():
            for pattern in patterns:
                if re.search(r'\b' + re.escape(pattern) + r'\b', text_lower):
                    if asset not in detected:
                        detected.append(asset)
                    break
        return detected

    def fetch_all_feeds(self) -> List[FeedArticle]:
        """Fetch articles from all configured feeds."""
        all_articles: List[FeedArticle] = []
        for feed_config in self.feeds:
            articles = self.fetch_feed(feed_config)
            all_articles.extend(articles)
        logger.info(f"Total articles fetched: {len(all_articles)}")
        return all_articles

    def get_feed_status(self) -> List[Dict[str, Any]]:
        """Get the status of all configured feeds."""
        return [
            {
                "name": f.name,
                "url": f.url,
                "domain": f.domain,
                "category": f.category,
                "last_fetch": self._last_fetch_times.get(f.name),
            }
            for f in self.feeds
        ]

    def add_feed(self, name: str, url: str, category: str = "news") -> None:
        """Add a new RSS feed to the connector."""
        self.feeds.append(
            FeedConfig(name=name, url=url, category=category)
        )

    def remove_feed(self, name: str) -> bool:
        """Remove a feed by name. Returns True if found and removed."""
        original_count = len(self.feeds)
        self.feeds = [f for f in self.feeds if f.name != name]
        return len(self.feeds) < original_count

    def search_articles(
        self, articles: List[FeedArticle], query: str
    ) -> List[FeedArticle]:
        """Search articles by title and description."""
        query_lower = query.lower()
        return [
            a for a in articles
            if query_lower in a.title.lower()
            or query_lower in a.description.lower()
        ]

    def filter_by_asset(
        self, articles: List[FeedArticle], asset: str
    ) -> List[FeedArticle]:
        """Filter articles that mention a specific asset."""
        asset = asset.upper()
        return [a for a in articles if asset in a.assets_mentioned]

    def deduplicate(self, articles: List[FeedArticle]) -> List[FeedArticle]:
        """Remove duplicate articles based on article_id."""
        seen: set = set()
        unique: List[FeedArticle] = []
        for article in articles:
            if article.article_id not in seen:
                seen.add(article.article_id)
                unique.append(article)
        return unique
