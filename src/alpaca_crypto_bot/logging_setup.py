from __future__ import annotations
import json, logging, os, sys
from datetime import datetime, timezone
from typing import Any, Dict

APP = "alpaca-crypto-bot"
ENV = os.getenv("ENV", "dev")
VERSION = os.getenv("APP_VERSION", "0.0.0")

class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname.lower(),
            "event": record.msg if isinstance(record.msg, str) else record.getMessage(),
            "app": APP,
            "env": ENV,
            "version": VERSION,
        }
        if isinstance(record.args, dict):
            base.update(record.args)
        elif record.args:
            base["args"] = record.args
        if record.exc_info:
            base["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(base, separators=(",", ":"), ensure_ascii=False)

def get_logger(name: str = "bot", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(JsonFormatter())
        logger.addHandler(h)
    logger.setLevel(level)
    logger.propagate = False
    return logger

LOG = get_logger()