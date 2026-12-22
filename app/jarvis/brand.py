"""Pre-rendered crystal assets shared by the Windows application and tray."""
from pathlib import Path

DIRECTORY = Path(__file__).parent / "ui" / "static" / "brand"
ICO = DIRECTORY / "jarvis.ico"
TRAY_ICONS = (DIRECTORY / "tray-active.ico", DIRECTORY / "tray-paused.ico")
