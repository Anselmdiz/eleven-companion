import logging
from logging.handlers import RotatingFileHandler

from jarvis import logs


def _file_handlers():
    return [h for h in logging.getLogger("jarvis").handlers
            if isinstance(h, RotatingFileHandler)]


def test_single_shared_handler(tmp_path):
    logs.configure(tmp_path)
    a = logs.get_logger("a")
    b = logs.get_logger("jarvis.b")
    assert a.name == "jarvis.a" and b.name == "jarvis.b"
    assert len(_file_handlers()) == 1
    logs.configure(tmp_path / "other")
    assert len(_file_handlers()) == 1


def test_timed_writes_line(tmp_path):
    logs.configure(tmp_path)
    with logs.timed("x"):
        pass
    for h in _file_handlers():
        h.flush()
    assert "TIMING x=" in (tmp_path / "jarvis.log").read_text(encoding="utf-8")
