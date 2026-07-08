from __future__ import annotations

import logging
from pathlib import Path

from src.utils.config import resolve_path


def get_logger(name: str = "customer-segmentation", log_file: str | None = None) -> logging.Logger:
    """
    Create or retrieve a configured logger.

    This logger is used across the project; technical details are logged to file/STDERR.
    Streamlit UI should display user-friendly messages without raw stack traces.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file:
        log_path = resolve_path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
