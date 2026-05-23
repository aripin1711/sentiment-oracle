# 🧠 SentimentOracle

**Multi-Agent Crypto Sentiment Analysis Platform**

SentimentOracle is a sophisticated multi-agent system that analyzes cryptocurrency market sentiment from multiple data sources, aggregates signals, and generates actionable trade signals with real-time alerting.

## Architecture

The platform uses a 6-agent pipeline architecture:

```
┌─────────────────────────────────────────────────────────┐
│                    SentimentOracle Pipeline               │
│                                                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │ NewsScraper   │  │ SocialMedia  │  │ FearGreed    │   │
│  │ (RSS + APIs)  │  │ Analyzer     │  │ Tracker      │   │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘   │
│         │                  │                  │           │
│         └──────────┬───────┴──────────────────┘           │
│                    ▼                                      │
│           ┌──────────────┐                               │
│           │  Sentiment    │                               │
│           │  Aggregator   │                               │
│           └──────┬───────┘                               │
│                  ▼                                        │
│           ┌──────────────┐                               │
│           │  Trade Signal │                               │
│           │  Generator    │                               │
│           └──────┬───────┘                               │
│                  ▼                                        │
│           ┌──────────────┐                               │
│           │  Alert Engine │                               │
│           └──────────────┘                               │
└─────────────────────────────────────────────────────────┘
```

## Agents

### 1. NewsScraper
Scrapes cryptocurrency news from RSS feeds and news APIs. Extracts headlines, descriptions, and metadata. Performs NLP-based sentiment analysis on news content.

### 2. SocialMediaAnalyzer
Analyzes sentiment from Twitter, Reddit, and Telegram. Tracks social volume, engagement metrics, and community mood across platforms.

### 3. FearGreedTracker
Monitors the Crypto Fear & Greed Index, on-chain metrics, market momentum, and volatility indicators to assess overall market psychology.

### 4. SentimentAggregator
Combines all sentiment signals using weighted averaging, exponential smoothing, and time-decay functions to produce composite sentiment scores.

### 5. TradeSignalGenerator
Generates buy/sell/hold signals based on aggregated sentiment, trend analysis, and configurable thresholds. Includes confidence scoring and risk assessment.

### 6. AlertEngine
Distributes alerts via webhooks, email, and Telegram. Supports configurable alert rules, rate limiting, and message formatting.

## Installation

```bash
# Clone the repository
git clone https://github.com/aripin1711/sentiment-oracle.git
cd sentiment-oracle

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys

# Run the platform
python -m src.main
```

## CLI Usage

```bash
# Run full pipeline
python -m src.cli run

# Run specific agent
python -m src.cli agent news-scraper
python -m src.cli agent social-media
python -m src.cli agent fear-greed

# View dashboard
python -m src.cli dashboard --port 8050

# Show current sentiment
python -m src.cli sentiment

# Show recent signals
python -m src.cli signals --limit 10

# Configure thresholds
python -m src.cli config set signal_threshold 0.7
```

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ -v --cov=src --cov-report=term-missing

# Run specific test module
python -m pytest tests/test_agents/ -v
```

## Configuration

All configuration is managed through environment variables and the config module:

- `DATABASE_URL` — SQLite/PostgreSQL connection string
- `POLL_INTERVAL_SECONDS` — Data collection interval (default: 300)
- `SIGNAL_THRESHOLD` — Signal generation threshold (default: 0.6)
- `SENTIMENT_WINDOW_HOURS` — Analysis window (default: 24)

## Data Sources

- **News**: CoinDesk, CoinTelegraph, Bitcoin Magazine, CryptoSlate via RSS
- **Twitter/X**: Crypto influencers, project accounts, hashtag tracking
- **Reddit**: r/cryptocurrency, r/bitcoin, r/ethereum and subreddits
- **Fear & Greed**: Alternative.me API, on-chain analytics

## License

MIT License - see LICENSE file for details.

## Author

**aripin1711** — [GitHub](https://github.com/aripin1711)
