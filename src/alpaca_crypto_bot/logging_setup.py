from __future__ import annotations
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict
from logging.handlers import TimedRotatingFileHandler

APP = "alpaca-crypto-bot"
ENV = os.getenv("ENV", "dev")
VERSION = os.getenv("APP_VERSION", "0.0.0")


class JsonFormatter(logging.Formatter):
    """
    A logging formatter that outputs log records in JSON format.

    This formatter converts standard Python ``logging.LogRecord`` objects into
    structured JSON strings. The JSON includes metadata such as timestamp,
    log level, application name, environment, version, and any additional
    context passed via the ``extra`` argument.

    The format is compact (no extra spaces) to reduce log size, and ensures
    Unicode characters are preserved.

    Example output
    --------------
    ```json
    {
        "ts":"2025-08-31T20:15:32.123456+00:00",
        "level":"info",
        "event":"trade_executed",
        "app":"alpaca-crypto-bot",
        "env":"dev",
        "version":"0.0.0",
        "symbol":"XRP/USD",
        "qty":120.5
    }
    ```

    Methods
    -------
    format(record: logging.LogRecord) -> str
        Serializes the log record and its contextual data into a JSON string.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record as a compact JSON string.

        Args:
            record : logging.LogRecord
                The log record instance provided by the Python logging framework.

        Returns
        -------
        str
            A JSON-formatted string containing:
            
            - ``ts``: UTC ISO-8601 timestamp of when the log was formatted.  
            - ``level``: Log level name (lowercased, e.g., "info", "error").  
            - ``event``: The main log message (or ``record.msg``).  
            - ``app``: The application identifier (from module constant ``APP``).  
            - ``env``: Environment name, taken from the ``ENV`` environment variable (default: ``"dev"``).  
            - ``version``: Application version (from ``APP_VERSION`` env var or default ``"0.0.0"``).  
            - ``args``: Any structured dictionary passed via ``logger.info(..., extra=...)``.  
            - ``exc_info``: Exception details, if the log record includes exception info.

        Notes
        -----
        - If ``record.msg`` is not a string, its stringified representation will be used.  
        - If ``record.args`` is a dictionary, it will be merged into the base JSON object.  
        - Ensures UTF-8 safe JSON output using ``ensure_ascii=False``.
        """
        # Build base log record structure
        base: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname.lower(),
            "event": record.msg if isinstance(record.msg, str) else record.getMessage(),
            "app": APP,
            "env": ENV,
            "version": VERSION,
        }

        # Merge any extra fields passed via logger call
        if isinstance(record.args, dict):
            base.update(record.args)
        elif record.args:
            # If args is not a dict, store them as-is for reference
            base["args"] = record.args

        # Include exception details if present
        if record.exc_info:
            base["exc_info"] = self.formatException(record.exc_info)

        # Serialize the entire log record to compact JSON
        return json.dumps(base, separators=(",", ":"), ensure_ascii=False)


def get_logger(name: str = "bot", level: int = logging.INFO) -> logging.Logger:
    """Create and configure a JSON-based logger for the trading bot.

    This function returns a Python ``logging.Logger`` instance that emits log
    messages in structured JSON format. Each log record will include:
    timestamp, log level, event name, application identifier, environment, and
    optional contextual fields.

    Args
    ----
    name : str, optional
        The name of the logger instance. Defaults to ``"bot"``.
    level : int, optional
        The logging level (e.g., ``logging.INFO``, ``logging.DEBUG``). Defaults to INFO.

    Returns
    -------
    logging.Logger
        A configured logger instance that writes JSON logs to stdout.

    Notes
    -----
    - If the logger already has handlers, no additional handler will be added.
    - The logger does not propagate to ancestor loggers (``logger.propagate = False``),
      ensuring logs are only emitted once.
    - To include structured fields in logs, pass an ``extra`` dictionary:
      >>> LOG = get_logger()
      >>> LOG.info("trade_executed", extra={"symbol": "XRP/USD", "qty": 100})
    """
    # Retrieve (or create) a named logger
    logger = logging.getLogger(name)

    # Only add a handler once to avoid duplicate log lines
    if not logger.handlers:
        # StreamHandler outputs logs to stdout (captured by Render or console)
        h = logging.StreamHandler(sys.stdout)
        # Apply the custom JSON formatter defined above
        h.setFormatter(JsonFormatter())
        logger.addHandler(h)

    # Set the minimum log level (default = INFO)
    logger.setLevel(level)

    # Prevent log records from propagating to ancestor loggers (avoids duplicates)
    logger.propagate = False

    return logger


def add_optional_file_handler(
    logger: logging.Logger,
    path: str,
    when: str = "midnight",
    interval: int = 1,
    backup_count: int = 7,
    level: int = logging.INFO,
):
    """
    Attach a JSON file handler that rotates on a schedule.

    Args:
        logger: The logger returned by get_logger().
        path: File path to write JSON lines (e.g., './logs/app.jsonl').
        when: Rotation interval ('S','M','H','D','W0-6','midnight').
        interval: Number of 'when' units between rotations.
        backup_count: How many rotated files to keep (older are deleted).
        level: Log level for this handler.

    Notes:
        - Creates parent directory if missing.
        - Uses the same JsonFormatter as stdout.
        - Safe to call multiple times; will not duplicate handlers for the same path.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # prevent duplicate handlers for the same file
    for h in logger.handlers:
        if isinstance(h, TimedRotatingFileHandler) and getattr(h, "_apb_path", None) == path:
            return

    h = TimedRotatingFileHandler(
        filename=path,
        when=when,
        interval=interval,
        backupCount=backup_count,
        encoding="utf-8",
        utc=True,                # rotate by UTC boundaries (matches your JSON ts)
        delay=True,              # open lazily on first emit
    )
    from .logging_setup import JsonFormatter  # reuse your structured formatter
    h.setFormatter(JsonFormatter())
    h.setLevel(level)
    h._apb_path = path
    logger.addHandler(h)

# Pre-configured default logger for the application
LOG = get_logger()

# Enable file logging if LOG_FILE is set (dev-only by default)
LOG_FILE = os.getenv("LOG_FILE")
if LOG_FILE:
    add_optional_file_handler(LOG, LOG_FILE)
