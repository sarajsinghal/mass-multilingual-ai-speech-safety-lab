"""Centralized configuration and design tokens for MASS Lab."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
AUDIO_UPLOAD_DIR = UPLOAD_DIR / "audio"
TEXT_UPLOAD_DIR = UPLOAD_DIR / "text"
BACKUP_DIR = DATA_DIR / "backups"
EXPORT_DIR = DATA_DIR / "exports"
DB_PATH = Path(os.environ.get("MASS_LAB_DB_PATH", str(DATA_DIR / "mass_lab.db")))

MAX_AUDIO_UPLOAD_MB = 25
MAX_TEXT_UPLOAD_MB = 5
SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".mp3", ".ogg", ".flac", ".m4a")
SUPPORTED_TEXT_EXTENSIONS = (".txt", ".csv", ".json")

# PicnicHealth-inspired clinical research & operations palette
PALETTE = {
    "bg_main": "#F7F8FA",
    "bg_sidebar": "#FFFFFF",
    "bg_header": "#FFFFFF",
    "bg_card": "#FFFFFF",
    "primary": "#6842C2",
    "secondary": "#8057E8",
    "light_lavender": "#EDE7FC",
    "soft_lavender": "#C8B7F5",
    "deep_purple": "#2C1654",
    "text_main": "#292638",
    "text_secondary": "#777482",
    "border": "#E6E4EB",
    "success": "#32A58A",
    "warning": "#E5A443",
    "error": "#D95B69",
    "info": "#4C91D9",
}

CHART_COLORS = [
    "#6842C2",
    "#8057E8",
    "#C8B7F5",
    "#32A58A",
    "#4C91D9",
    "#E5A443",
    "#D95B69",
]


def ensure_directories() -> None:
    """Create required application data directories if they do not exist."""
    for directory in (
        DATA_DIR,
        UPLOAD_DIR,
        AUDIO_UPLOAD_DIR,
        TEXT_UPLOAD_DIR,
        BACKUP_DIR,
        EXPORT_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
