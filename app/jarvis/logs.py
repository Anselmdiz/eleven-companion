from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path

_ROOT = "jarvis"
_DEFAULT_DIR = Path(__file__).resolve().parent.parent / "logs"  # app/logs
_handler: RotatingFileHandler | None = None


def configure(log_dir: Path | None = None) -> None:
    """Attach ONE shared rotating handler to the 'jarvis' logger (idempotent)."""
    global _handler
    root = logging.getLogger(_ROOT)
    if _handler is not None:
        root.removeHandler(_handler)
        _handler.close()
    d = Path(log_dir) if log_dir is not None else _DEFAULT_DIR
    d.mkdir(parents=True, exist_ok=True)
    _handler = RotatingFileHandler(
        d / "jarvis.log", maxBytes=2 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    _handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root.addHandler(_handler)
    root.setLevel(logging.INFO)


def get_logger(name: str) -> logging.Logger:
    if _handler is None:
        configure()
    if name != _ROOT and not name.startswith(_ROOT + "."):
        name = f"{_ROOT}.{name}"
    return logging.getLogger(name)


@contextmanager
def timed(label: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        ms = (time.perf_counter() - t0) * 1000
        get_logger("timing").info("TIMING %s=%d", label, ms)
