"""Tests for data source connectors (RSS, Twitter, Reddit)."""

import math
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.connectors.rss_connector import (
    ASSET_PATTERNS,
    DEFAULT_FEEDS,
    FeedArticle,
    FeedConfig,
    RSSConnector,
)
from src.connectors.twitter_connector import (
    CRYPTO_HASHTAGS,
    DEFAULT_INFLUENCERS,
    Tweet,
    TwitterConnector,
    TwitterSearchResult,
)
from src.connectors.reddit_connector import (
    DEFAULT_SUBREDDITS,
    RedditConnector,
    RedditPost,
    RedditSearchResult,
)


# ── RSS Connector Tests ─────────────────────────────────────────────

class TestFeedArticle:
    def test_creation(self, sample_articles):
        article = sample_articles[0]
        assert article.title == "Bitcoin reaches new all-time high"
        assert article.source_name == "CoinDesk"
        assert "BTC" in article.assets_mentioned

    def test_auto_article_id(self):
        article = FeedArticle(
            title="Test", link="https://example.com/test",
            description="Desc", published=None, source_name="Test", category="news",
        )
        assert article.article_id  # Should be auto-generated

    def test_to_dict(self, sample_articles):
        d = sample_articles[0].to_dict()
        assert "article_id" in d
        assert "title" in d
        assert "assets_mentioned" in d


class TestFeedConfig:
    def test_domain_property(self):
        cfg = FeedConfig(name="Test", url="https://www.example.com/rss")
        assert cfg.domain == "www.example.com"


class TestRSSConnector:
    def test_default_feeds(self, rss_connector):
        assert len(rss_connector.feeds) == len(DEFAULT_FEEDS)

    def test_custom_feeds(self):
        connector = RSSConnector(feeds=[{"name": "Test", "url": "https://test.com/rss"}])
        assert len(connector.feeds) == 1
        assert connector.feeds[0].name == "Test"

    def test_add_feed(self, rss_connector):
        initial_count = len(rss_connector.feeds)
        rss_connector.add_feed("NewFeed", "https://new.com/rss")
        assert len(rss_connector.feeds) == initial_count + 1

    def test_remove_feed(self, rss_connector):
        name = rss_connector.feeds[0].name
        assert rss_connector.remove_feed(name) is True
        assert rss_connector.remove_feed("nonexistent") is False

    def test_get_feed_status(self, rss_connector):
        status = rss_connector.get_feed_status()
        assert len(status) > 0
        assert "name" in status[0]

    def test_strip_html(self, rss_connector):
        result = rss_connector._strip_html("<p>Hello <b>world</b></p>")
        assert "<p>" not in result
        assert "Hello" in result

    def test_strip_html_empty(self, rss_connector):
        assert rss_connector._strip_html("") == ""

    def test_detect_assets(self, rss_connector):
        text = "Bitcoin and Ethereum are the top cryptocurrencies"
        assets = rss_connector._detect_assets(text)
        assert "BTC" in assets
        assert "ETH" in assets

    def test_detect_assets_none(self, rss_connector):
        assets = rss_connector._detect_assets("Nothing crypto related here")
        assert assets == []

    def test_parse_date_formats(self, rss_connector):
        dt = rss_connector._parse_date("Mon, 01 Jan 2024 12:00:00 +0000")
        assert dt is not None
        assert dt.year == 2024

    def test_parse_date_iso(self, rss_connector):
        dt = rss_connector._parse_date("2024-01-01T12:00:00Z")
        assert dt is not None

    def test_parse_date_invalid(self, rss_connector):
        assert rss_connector._parse_date("not a date") is None

    def test_search_articles(self, rss_connector, sample_articles):
        results = rss_connector.search_articles(sample_articles, "Bitcoin")
        assert len(results) > 0

    def test_filter_by_asset(self, rss_connector, sample_articles):
        btc_articles = rss_connector.filter_by_asset(sample_articles, "BTC")
        assert all("BTC" in a.assets_mentioned for a in btc_articles)

    def test_deduplicate(self, rss_connector, sample_articles):
        # Add a duplicate
        dup = sample_articles[0]
        articles_with_dup = sample_articles + [dup]
        unique = rss_connector.deduplicate(articles_with_dup)
        assert len(unique) == len(sample_articles)

    def test_close_session(self, rss_connector):
        rss_connector.close()
        assert rss_connector._session is None


# ── Twitter Connector Tests ─────────────────────────────────────────

class TestTweet:
    def test_creation(self, sample_tweets):
        tweet = sample_tweets[0]
        assert tweet.tweet_id == "tw_001"
        assert tweet.author_username == "CryptoFan"

    def test_engagement_score(self, sample_tweets):
        tweet = sample_tweets[0]
        score = tweet.engagement_score
        assert 0.0 <= score <= 1.0
        assert score > 0  # Has likes/retweets

    def test_is_high_engagement(self, sample_tweets):
        assert sample_tweets[0].is_high_engagement is True

    def test_is_original_content(self, sample_tweets):
        assert sample_tweets[0].is_original_content is True
        assert sample_tweets[2].is_original_content is False  # retweet

    def test_to_dict(self, sample_tweets):
        d = sample_tweets[0].to_dict()
        assert "tweet_id" in d
        assert "engagement_score" in d


class TestTwitterSearchResult:
    def test_average_engagement(self, sample_tweets):
        result = TwitterSearchResult(
            query="bitcoin", tweets=sample_tweets, total_results=3
        )
        assert result.average_engagement >= 0

    def test_unique_authors(self, sample_tweets):
        result = TwitterSearchResult(
            query="bitcoin", tweets=sample_tweets, total_results=3
        )
        assert result.unique_authors == 3

    def test_empty_result(self):
        result = TwitterSearchResult(query="test", tweets=[], total_results=0)
        assert result.average_engagement == 0.0


class TestTwitterConnector:
    def test_not_configured(self, twitter_connector):
        assert twitter_connector.is_configured is False

    def test_configured(self):
        connector = TwitterConnector(bearer_token="test_token")
        assert connector.is_configured is True

    def test_mock_search_results(self, twitter_connector):
        result = twitter_connector.search_tweets("bitcoin")
        assert isinstance(result, TwitterSearchResult)
        assert len(result.tweets) > 0

    def test_detect_crypto_assets(self, twitter_connector):
        assets = twitter_connector._detect_crypto_assets("Buying BTC and ETH today")
        assert "BTC" in assets
        assert "ETH" in assets

    def test_detect_no_assets(self, twitter_connector):
        assets = twitter_connector._detect_crypto_assets("Nice weather today")
        assert assets == []

    def test_trending_hashtags(self, twitter_connector):
        trending = twitter_connector.get_trending_crypto_hashtags()
        assert len(trending) > 0

    def test_add_influencer(self, twitter_connector):
        initial = len(twitter_connector.influencers)
        twitter_connector.add_influencer("newuser", "New User", 0.8)
        assert len(twitter_connector.influencers) == initial + 1

    def test_close(self, twitter_connector):
        twitter_connector.close()
        assert twitter_connector._session is None


# ── Reddit Connector Tests ──────────────────────────────────────────

class TestRedditPost:
    def test_creation(self, sample_reddit_posts):
        post = sample_reddit_posts[0]
        assert post.post_id == "reddit_001"
        assert post.subreddit == "Bitcoin"

    def test_engagement_score(self, sample_reddit_posts):
        score = sample_reddit_posts[0].engagement_score
        assert 0.0 <= score <= 1.0

    def test_full_text(self, sample_reddit_posts):
        text = sample_reddit_posts[0].full_text
        assert "Bitcoin" in text

    def test_is_popular(self, sample_reddit_posts):
        assert sample_reddit_posts[0].is_popular is True
        # sample_reddit_posts[1] has score=300, num_comments=80, both above thresholds
        assert sample_reddit_posts[1].is_popular is True

    def test_is_controversial(self):
        post = RedditPost(
            post_id="c1", title="Test", selftext="", subreddit="test",
            author="user", score=100, upvote_ratio=0.5, num_comments=50,
            created_utc=None, url="", permalink="",
        )
        assert post.is_controversial is True

    def test_to_dict(self, sample_reddit_posts):
        d = sample_reddit_posts[0].to_dict()
        assert "post_id" in d
        assert "engagement_score" in d


class TestRedditSearchResult:
    def test_total_score(self, sample_reddit_posts):
        result = RedditSearchResult(
            subreddit="Bitcoin", sort_type="hot", posts=sample_reddit_posts
        )
        assert result.total_score == sum(p.score for p in sample_reddit_posts)

    def test_average_score(self, sample_reddit_posts):
        result = RedditSearchResult(
            subreddit="Bitcoin", sort_type="hot", posts=sample_reddit_posts
        )
        assert result.average_score > 0

    def test_empty_result(self):
        result = RedditSearchResult(subreddit="test", sort_type="hot", posts=[])
        assert result.average_score == 0.0
        assert result.average_upvote_ratio == 0.5


class TestRedditConnector:
    def test_not_configured(self, reddit_connector):
        assert reddit_connector.is_configured is False

    def test_configured(self):
        connector = RedditConnector(client_id="id", client_secret="secret")
        assert connector.is_configured is True

    def test_mock_fetch(self, reddit_connector):
        result = reddit_connector.fetch_subreddit("Bitcoin")
        assert isinstance(result, RedditSearchResult)
        assert len(result.posts) > 0

    def test_subreddits_list(self, reddit_connector):
        assert len(reddit_connector.subreddits) == len(DEFAULT_SUBREDDITS)

    def test_close(self, reddit_connector):
        reddit_connector.close()
        assert reddit_connector._session is None
