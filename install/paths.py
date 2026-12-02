"""Immutable program files and writable per-user data, for source or release."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGED = (ROOT / "release.json").is_file()
DATA_OVERRIDE = os.environ.get("SPLASH_DESKTOP_DATA")
DATA = Path(DATA_OVERRIDE).expanduser().resolve() if DATA_OVERRIDE else (
    Path.home() / "Library/Application Support/Splash" if PACKAGED else ROOT
)
MODELS = DATA / "models" if PACKAGED or DATA_OVERRIDE else ROOT / "install/models"
RUNTIME = DATA / "runtime" if PACKAGED or DATA_OVERRIDE else ROOT / "build/runtime"
PYTHON = ROOT / ("python/bin/python3" if PACKAGED else ".venv/bin/python")
BINARY = ROOT / ("engine/splash" if PACKAGED else "build/splash")
