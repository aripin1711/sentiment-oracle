"""
Base agent class for the multi-agent sentiment analysis pipeline.

Provides the abstract base class with common functionality for all
agents in the SentimentOracle pipeline.
"""

from __future__ import annotations

import logging
import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class AgentState(str, Enum):
    """Possible states of an agent."""

    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass
class AgentResult:
    """Result container from an agent's execution."""

    agent_name: str
    state: AgentState
    data: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    execution_time_ms: float = 0.0
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        """Check if the agent completed successfully."""
        return self.state == AgentState.COMPLETED and not self.errors

    @property
    def has_warnings(self) -> bool:
        """Check if the result has any warnings."""
        return len(self.warnings) > 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize result to dictionary."""
        return {
            "agent_name": self.agent_name,
            "state": self.state.value,
            "success": self.success,
            "data_keys": list(self.data.keys()),
            "errors": self.errors,
            "warnings": self.warnings,
            "execution_time_ms": round(self.execution_time_ms, 2),
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the SentimentOracle pipeline.

    Provides lifecycle management, error handling, metrics tracking,
    and the common interface that all agents must implement.
    """

    def __init__(
        self,
        name: str,
        config: Optional[Dict[str, Any]] = None,
        log_level: str = "INFO",
    ):
        self.name = name
        self.config = config or {}
        self.state = AgentState.IDLE
        self.logger = logging.getLogger(f"agent.{name}")
        self.logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

        # Metrics
        self._run_count: int = 0
        self._error_count: int = 0
        self._total_execution_ms: float = 0.0
        self._last_run_time: Optional[datetime] = None
        self._last_result: Optional[AgentResult] = None

    @property
    def is_running(self) -> bool:
        """Check if the agent is currently running."""
        return self.state == AgentState.RUNNING

    @property
    def run_count(self) -> int:
        """Number of times the agent has been executed."""
        return self._run_count

    @property
    def error_rate(self) -> float:
        """Error rate as a fraction."""
        if self._run_count == 0:
            return 0.0
        return self._error_count / self._run_count

    @property
    def average_execution_time_ms(self) -> float:
        """Average execution time in milliseconds."""
        if self._run_count == 0:
            return 0.0
        return self._total_execution_ms / self._run_count

    def run(self, input_data: Optional[Dict[str, Any]] = None) -> AgentResult:
        """
        Execute the agent's main logic with lifecycle management.

        This method handles state transitions, timing, error handling,
        and delegates to the agent-specific execute() method.

        Args:
            input_data: Optional input data from previous pipeline stages.

        Returns:
            AgentResult with execution results.
        """
        self.state = AgentState.RUNNING
        self._run_count += 1
        self._last_run_time = datetime.now(timezone.utc)
        start_time = time.time()

        self.logger.info(f"Agent '{self.name}' starting execution (run #{self._run_count})")

        try:
            result = self.execute(input_data or {})
            result.execution_time_ms = (time.time() - start_time) * 1000
            self._total_execution_ms += result.execution_time_ms

            if result.success:
                self.state = AgentState.COMPLETED
                self.logger.info(
                    f"Agent '{self.name}' completed in {result.execution_time_ms:.1f}ms"
                )
            else:
                self.state = AgentState.ERROR
                self._error_count += 1
                self.logger.warning(
                    f"Agent '{self.name}' completed with errors: {result.errors}"
                )

            self._last_result = result
            return result

        except Exception as e:
            self.state = AgentState.ERROR
            self._error_count += 1
            execution_time = (time.time() - start_time) * 1000
            self._total_execution_ms += execution_time

            error_msg = f"Agent '{self.name}' failed: {str(e)}"
            self.logger.error(f"{error_msg}\n{traceback.format_exc()}")

            result = AgentResult(
                agent_name=self.name,
                state=AgentState.ERROR,
                errors=[error_msg],
                execution_time_ms=execution_time,
            )
            self._last_result = result
            return result

    @abstractmethod
    def execute(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Execute the agent's core logic. Must be implemented by subclasses.

        Args:
            input_data: Input data from the pipeline or configuration.

        Returns:
            AgentResult with the agent's output.
        """
        ...

    def stop(self) -> None:
        """Stop the agent gracefully."""
        self.state = AgentState.STOPPED
        self.logger.info(f"Agent '{self.name}' stopped")

    def reset(self) -> None:
        """Reset agent to idle state."""
        self.state = AgentState.IDLE
        self.logger.debug(f"Agent '{self.name}' reset to idle")

    def get_metrics(self) -> Dict[str, Any]:
        """Get agent performance metrics."""
        return {
            "name": self.name,
            "state": self.state.value,
            "run_count": self._run_count,
            "error_count": self._error_count,
            "error_rate": round(self.error_rate, 4),
            "average_execution_ms": round(self.average_execution_time_ms, 2),
            "last_run": self._last_run_time.isoformat() if self._last_run_time else None,
            "total_execution_ms": round(self._total_execution_ms, 2),
        }

    def get_state_dict(self) -> Dict[str, Any]:
        """Get serializable agent state for persistence."""
        return {
            "name": self.name,
            "config": self.config,
            "metrics": self.get_metrics(),
            "last_result": self._last_result.to_dict() if self._last_result else None,
        }

    def validate_config(self) -> List[str]:
        """Validate agent configuration. Returns list of issues."""
        issues: List[str] = []
        return issues

    def _create_result(
        self,
        data: Optional[Dict[str, Any]] = None,
        errors: Optional[List[str]] = None,
        warnings: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AgentResult:
        """Helper to create an AgentResult."""
        state = AgentState.ERROR if errors else AgentState.COMPLETED
        return AgentResult(
            agent_name=self.name,
            state=state,
            data=data or {},
            errors=errors or [],
            warnings=warnings or [],
            metadata=metadata or {},
        )

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name='{self.name}', state={self.state.value})>"
