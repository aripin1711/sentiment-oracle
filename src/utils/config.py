"""
Application configuration management.

Handles loading configuration from environment variables,
.env files, and provides defaults for all settings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv
    _HAS_DOTENV = True
except ImportError:
    _HAS_DOTENV = False


@dataclass
class DatabaseConfig:
    """Database configuration."""

    url: str = "sqlite:///sentiment_oracle.db"
    echo: bool = False
    pool_size: int = 5
    max_overflow: int = 10


@dataclass
class APIConfig:
    """External API configuration."""

    news_api_key: str = ""
    news_api_base_url: str = "https://newsapi.org/v2"
    twitter_bearer_token: str = ""
    twitter_api_key: str = ""
    twitter_api_secret: str = ""
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "SentimentOracle/1.0"
    fear_greed_api_url: str = "https://api.alternative.me/fng/"


@dataclass
class AlertConfig:
    """Alert system configuration."""

    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    webhook_url: str = ""
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    alert_recipients: List[str] = field(default_factory=list)
    rate_limit_seconds: int = 60
    max_alerts_per_hour: int = 20


@dataclass
class AgentConfig:
    """Agent pipeline configuration."""

    poll_interval_seconds: int = 300
    signal_threshold: float = 0.6
    max_articles_per_feed: int = 50
    sentiment_window_hours: int = 24
    fear_greed_weight: float = 0.25
    news_weight: float = 0.35
    social_weight: float = 0.40
    min_data_points: int = 5
    confidence_threshold: float = 0.4
    signal_expiry_hours: int = 4
    ema_span: int = 12
    volatility_window: int = 10


@dataclass
class WebConfig:
    """Web dashboard configuration."""

    enable_dashboard: bool = True
    dashboard_port: int = 8050
    dashboard_host: str = "0.0.0.0"
    debug: bool = False


@dataclass
class AppConfig:
    """Main application configuration."""

    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    api: APIConfig = field(default_factory=APIConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    agents: AgentConfig = field(default_factory=AgentConfig)
    web: WebConfig = field(default_factory=WebConfig)
    log_level: str = "INFO"
    project_root: str = ""

    @classmethod
    def from_env(cls, env_file: Optional[str] = None) -> AppConfig:
        """Load configuration from environment variables."""
        if _HAS_DOTENV:
            if env_file:
                load_dotenv(env_file)
            else:
                # Try to find .env file
                for path in [".", "..", "../.."]:
                    env_path = os.path.join(path, ".env")
                    if os.path.exists(env_path):
                        load_dotenv(env_path)
                        break

        db = DatabaseConfig(
            url=os.getenv("DATABASE_URL", "sqlite:///sentiment_oracle.db"),
            echo=os.getenv("DB_ECHO", "false").lower() == "true",
        )

        api = APIConfig(
            news_api_key=os.getenv("NEWS_API_KEY", ""),
            news_api_base_url=os.getenv("NEWS_API_BASE_URL", "https://newsapi.org/v2"),
            twitter_bearer_token=os.getenv("TWITTER_BEARER_TOKEN", ""),
            twitter_api_key=os.getenv("TWITTER_API_KEY", ""),
            twitter_api_secret=os.getenv("TWITTER_API_SECRET", ""),
            reddit_client_id=os.getenv("REDDIT_CLIENT_ID", ""),
            reddit_client_secret=os.getenv("REDDIT_CLIENT_SECRET", ""),
            reddit_user_agent=os.getenv("REDDIT_USER_AGENT", "SentimentOracle/1.0"),
            fear_greed_api_url=os.getenv("FEAR_GREED_API_URL", "https://api.alternative.me/fng/"),
        )

        recipients_str = os.getenv("ALERT_RECIPIENTS", "")
        recipients = [r.strip() for r in recipients_str.split(",") if r.strip()]

        alerts = AlertConfig(
            telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
            telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", ""),
            webhook_url=os.getenv("WEBHOOK_URL", ""),
            smtp_host=os.getenv("SMTP_HOST", "smtp.gmail.com"),
            smtp_port=int(os.getenv("SMTP_PORT", "587")),
            smtp_user=os.getenv("SMTP_USER", ""),
            smtp_password=os.getenv("SMTP_PASSWORD", ""),
            alert_recipients=recipients,
        )

        agents = AgentConfig(
            poll_interval_seconds=int(os.getenv("POLL_INTERVAL_SECONDS", "300")),
            signal_threshold=float(os.getenv("SIGNAL_THRESHOLD", "0.6")),
            max_articles_per_feed=int(os.getenv("MAX_ARTICLES_PER_FEED", "50")),
            sentiment_window_hours=int(os.getenv("SENTIMENT_WINDOW_HOURS", "24")),
            fear_greed_weight=float(os.getenv("FEAR_GREED_WEIGHT", "0.25")),
            news_weight=float(os.getenv("NEWS_WEIGHT", "0.35")),
            social_weight=float(os.getenv("SOCIAL_WEIGHT", "0.40")),
        )

        web = WebConfig(
            enable_dashboard=os.getenv("ENABLE_WEB_DASHBOARD", "true").lower() == "true",
            dashboard_port=int(os.getenv("DASHBOARD_PORT", "8050")),
        )

        return cls(
            database=db,
            api=api,
            alerts=alerts,
            agents=agents,
            web=web,
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            project_root=str(Path(__file__).parent.parent.parent),
        )

    def get_agent_weights(self) -> Dict[str, float]:
        """Get the agent weights for sentiment aggregation."""
        return {
            "news": self.agents.news_weight,
            "social": self.agents.social_weight,
            "fear_greed": self.agents.fear_greed_weight,
        }

    def validate(self) -> List[str]:
        """Validate configuration and return list of warnings."""
        warnings: List[str] = []
        weights = self.get_agent_weights()
        total = sum(weights.values())
        if abs(total - 1.0) > 0.01:
            warnings.append(
                f"Agent weights sum to {total}, expected 1.0"
            )
        if self.agents.signal_threshold < 0 or self.agents.signal_threshold > 1:
            warnings.append(
                f"Signal threshold {self.agents.signal_threshold} is outside [0, 1]"
            )
        if not self.api.news_api_key:
            warnings.append("NEWS_API_KEY is not set")
        if not self.api.twitter_bearer_token:
            warnings.append("TWITTER_BEARER_TOKEN is not set")
        if not self.alerts.telegram_bot_token:
            warnings.append("TELEGRAM_BOT_TOKEN is not set")
        return warnings

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary (masking sensitive values)."""
        return {
            "database": {"url": self.database.url},
            "agents": {
                "poll_interval": self.agents.poll_interval_seconds,
                "signal_threshold": self.agents.signal_threshold,
                "weights": self.get_agent_weights(),
            },
            "web": {
                "enabled": self.web.enable_dashboard,
                "port": self.web.dashboard_port,
            },
            "log_level": self.log_level,
            "api_keys_configured": {
                "news_api": bool(self.api.news_api_key),
                "twitter": bool(self.api.twitter_bearer_token),
                "reddit": bool(self.api.reddit_client_id),
                "telegram": bool(self.alerts.telegram_bot_token),
            },
        }


# Global config singleton
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = AppConfig.from_env()
    return _config


def set_config(config: AppConfig) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config


def reset_config() -> None:
    """Reset the global configuration to default."""
    global _config
    _config = None
