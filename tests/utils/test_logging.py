"""Tests for ShopTune structured logging utilities.

Inputs:
    Event names and log fields passed to a structlog logger.

Outputs:
    Assertions verifying JSON-formatted log events.
"""

import json

from shoptune.utils.logging import get_logger


def test_get_logger_emits_json_fields(capsys):
    """Get a logger and verify it emits JSON with a bound logger name.

    Args:
        capsys: pytest capture fixture for stdout and stderr.

    Returns:
        None.

    Raises:
        AssertionError: If no valid JSON record contains the expected fields.

    Example:
        See test implementation.
    """
    logger = get_logger("test.logger", "INFO")
    logger.info("test_event", answer=42)

    output = capsys.readouterr().err
    records = [json.loads(line) for line in output.splitlines() if line.strip()]
    assert any(
        record["event"] == "test_event"
        and record["logger"] == "test.logger"
        and record["answer"] == 42
        for record in records
    )
