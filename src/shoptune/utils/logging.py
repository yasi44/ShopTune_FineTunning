"""Configure structured JSON logging for ShopTune.

This module provides a single logging setup for commands and future training
and API processes. It converts structured event fields into JSON so logs can
be searched consistently by local tools and MLflow integrations.

Inputs:
    A logger name and a logging level as a string or integer.

Outputs:
    A structlog logger bound to the requested name.
"""

import logging
from typing import Any

import structlog


def configure_logging(log_level: str | int = "INFO") -> None:
    """Configure structlog to emit JSON log records.

    Args:
        log_level: Python logging level, such as ``"INFO"`` or ``logging.DEBUG``.

    Returns:
        None.

    Raises:
        ValueError: If ``log_level`` is a string that cannot be resolved.

    Example:
        >>> configure_logging("DEBUG")
    """
    level = getattr(logging, log_level.upper()) if isinstance(log_level, str) else log_level
    if not isinstance(level, int):
        raise ValueError(f"Unknown log level: {log_level}")

    logging.basicConfig(level=level, format="%(message)s", force=True)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str, log_level: str | int = "INFO") -> Any:
    """Return a named structured logger using the configured log level.

    Args:
        name: Name to bind to the logger and emitted records.
        log_level: Python logging level used for structlog and the stdlib root.

    Returns:
        A structlog bound logger.

    Raises:
        ValueError: If ``log_level`` is not a recognized logging level.

    Example:
        >>> logger = get_logger("shoptune.data", "INFO")
        >>> logger.info("configuration_loaded")
    """
    configure_logging(log_level)
    return structlog.get_logger(name).bind(logger=name)
