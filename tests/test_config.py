"""Tests for configuration management."""

import os

import pytest

from src.utils.config import (
    AlertConfig,
    AgentConfig,
    AppConfig,
    APIConfig,
    DatabaseConfig,
    WebConfig,
    get_config,
    reset_config,
    set_config,
)


class TestDatabaseConfig:
    def test_defaults(self):
        cfg = DatabaseConfig()
        assert "sqlite" in cfg.url
        assert cfg.echo is False

    def test_custom(self):
        cfg = DatabaseConfig(url="postgresql://localhost/test", echo=True)
        assert cfg.url.startswith("postgresql")
        assert cfg.echo is True


class TestAPIConfig:
    def test_defaults(self):
        cfg = APIConfig()
        assert cfg.news_api_key == ""
        assert "newsapi.org" in cfg.news_api_base_url


class TestAlertConfig:
    def test_defaults(self):
        cfg = AlertConfig()
        assert cfg.smtp_port == 587
        assert cfg.rate_limit_seconds == 60
        assert cfg.alert_recipients == []


class TestAppConfig:
    def test_default_config(self, default_config):
        assert default_config.log_level == "INFO"
        assert default_config.agents.news_weight == 0.35
        assert default_config.web.enable_dashboard is True

    def test_get_agent_weights(self, default_config):
        weights = default_config.get_agent_weights()
        assert "news" in weights
        assert "social" in weights
        assert "fear_greed" in weights
        assert abs(sum(weights.values()) - 1.0) < 0.01

    def test_validate_returns_warnings(self, default_config):
        warnings = default_config.validate()
        # Should warn about missing API keys
        assert any("NEWS_API_KEY" in w for w in warnings)

    def test_validate_custom_weights(self):
        cfg = AppConfig(
            agents=AgentConfig(
                news_weight=0.5,
                social_weight=0.3,
                fear_greed_weight=0.3,
            )
        )
        warnings = cfg.validate()
        assert any("weights" in w.lower() or "sum" in w.lower() for w in warnings)

    def test_to_dict_masks_secrets(self, full_config):
        d = full_config.to_dict()
        assert "api_keys_configured" in d
        assert d["api_keys_configured"]["news_api"] is True

    def test_from_env(self, monkeypatch):
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")
        monkeypatch.setenv("NEWS_API_KEY", "test_key_123")
        monkeypatch.setenv("SIGNAL_THRESHOLD", "0.7")
        cfg = AppConfig.from_env()
        assert cfg.log_level == "DEBUG"
        assert cfg.api.news_api_key == "test_key_123"

    def test_from_env_with_weights(self, monkeypatch):
        monkeypatch.setenv("NEWS_WEIGHT", "0.3")
        monkeypatch.setenv("SOCIAL_WEIGHT", "0.4")
        monkeypatch.setenv("FEAR_GREED_WEIGHT", "0.3")
        cfg = AppConfig.from_env()
        assert cfg.agents.news_weight == 0.3


class TestConfigSingleton:
    def test_get_config_returns_instance(self):
        reset_config()
        cfg = get_config()
        assert isinstance(cfg, AppConfig)

    def test_set_config(self):
        custom = AppConfig(log_level="WARNING")
        set_config(custom)
        assert get_config().log_level == "WARNING"
        reset_config()

    def test_reset_config(self):
        set_config(AppConfig(log_level="ERROR"))
        reset_config()
        # After reset, get_config creates a new default
        cfg = get_config()
        assert isinstance(cfg, AppConfig)
        reset_config()
