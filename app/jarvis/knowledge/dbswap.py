"""Swap a freshly built SQLite file in place of the live one, in one step."""
from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path

log = logging.getLogger(__name__)


def swap_in(tmp: Path, dst: Path) -> None:
    """os.replace is atomic; where it is refused (Windows, while a reader holds `dst` open)
    the temp DB is copied over the live one with SQLite's backup API, then deleted."""
    tmp, dst = Path(tmp), Path(dst)
    try:
        os.replace(tmp, dst)
    except OSError as e:
        log.info("%s in use (%s): copying it in place", dst.name, e)
        src, out = sqlite3.connect(tmp), sqlite3.connect(dst, timeout=30)
        try:
            src.backup(out)
        finally:
            src.close()
            out.close()
        tmp.unlink(missing_ok=True)
