"""
Structured logging for the Research Agent.
Uses loguru for pretty console output + file rotation.
"""

import sys
from pathlib import Path
from loguru import logger

# ─── Configure loguru ─────────────────────────────────────────────────────────

# Remove default handler
logger.remove()

# Console: concise, colorful
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    level="INFO",
    colorize=True,
)

# File: detailed, rotated daily, kept for 7 days
log_dir = Path(__file__).resolve().parents[1] / "data" / "logs"
log_dir.mkdir(parents=True, exist_ok=True)

logger.add(
    str(log_dir / "agent_{time:YYYY-MM-DD}.log"),
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
    level="DEBUG",
    rotation="1 day",
    retention="7 days",
    compression="zip",
)


def get_logger(name: str = "researcher"):
    """Return a logger bound to the given module name."""
    return logger.bind(name=name)
