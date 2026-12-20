"""Paths shared by the command-line modules."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS = PROJECT_ROOT / "runs"
ASSET_DIR = PROJECT_ROOT / "data" / "assets"
