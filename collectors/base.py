"""Abstract base for all data collectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import structlog

logger = structlog.get_logger()


class BaseCollector(ABC):
    """Base class for sport data collectors.

    Each collector fetches data from an external source and returns it as
    a list of dicts ready for database insertion or DataFrame processing.
    """

    sport: str

    @abstractmethod
    def collect(self, season: int | str, **kwargs: Any) -> Any:
        """Collect data for the given season. Returns sport-specific format."""
        ...

    def log_progress(self, msg: str, **ctx: Any) -> None:
        logger.info(msg, collector=self.__class__.__name__, sport=self.sport, **ctx)
