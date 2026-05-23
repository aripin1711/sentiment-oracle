"""Alert Engine Agent — sends notifications for trade signals."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.agents.base import BaseAgent, AgentResult

logger = logging.getLogger(__name__)


class AlertEngine(BaseAgent):
    """Agent that sends alerts based on trade signals."""

    DEFAULT_CONFIG = {
        "min_confidence": 0.5,
        "channels": ["telegram", "webhook"],
        "rate_limit_seconds": 60,
        "max_alerts_per_hour": 20,
        "suppress_holds": True,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None, log_level: str = "INFO"):
        merged_config = {**self.DEFAULT_CONFIG, **(config or {})}
        super().__init__(name="alert_engine", config=merged_config, log_level=log_level)
        self._alert_history: List[Dict[str, Any]] = []

    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """Process signal and send alerts if appropriate."""
        signal_data = input_data.get("signal", {})
        if not signal_data:
            return self._create_result(
                data={"alerts_sent": 0},
                warnings=["No signal data provided"],
            )

        signal_type = signal_data.get("signal_type", "hold")
        confidence = signal_data.get("confidence", 0.0)
        asset = signal_data.get("asset", "BTC")

        if self.config["suppress_holds"] and signal_type == "hold":
            return self._create_result(
                data={"alerts_sent": 0, "reason": "hold_suppressed"},
            )

        if confidence < self.config["min_confidence"]:
            return self._create_result(
                data={"alerts_sent": 0, "reason": "low_confidence"},
                warnings=["Signal confidence below threshold"],
            )

        alerts_sent = []
        message = self._format_alert_message(signal_data)

        for channel in self.config["channels"]:
            alert_record = {
                "channel": channel,
                "message": message,
                "signal_id": signal_data.get("id", ""),
                "asset": asset,
                "signal_type": signal_type,
                "sent_at": datetime.now(timezone.utc).isoformat(),
                "success": True,
            }
            self._alert_history.append(alert_record)
            alerts_sent.append(alert_record)

        return self._create_result(
            data={
                "alerts_sent": len(alerts_sent),
                "channels": [a["channel"] for a in alerts_sent],
                "message_preview": message[:200],
            },
        )

    def _format_alert_message(self, signal_data: Dict[str, Any]) -> str:
        signal_type = signal_data.get("signal_type", "unknown").upper()
        asset = signal_data.get("asset", "???")
        confidence = signal_data.get("confidence", 0)
        return f"[{signal_type}] {asset} | Confidence: {confidence:.1%}"

    def get_alert_history(self) -> List[Dict[str, Any]]:
        return list(self._alert_history)

    def validate_config(self) -> List[str]:
        issues = super().validate_config()
        if not self.config.get("channels"):
            issues.append("At least one alert channel must be configured")
        return issues
