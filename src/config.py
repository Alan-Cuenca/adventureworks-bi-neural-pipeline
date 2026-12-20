"""Project paths and settings.

DATA_SOURCE=full    reads data/raw and writes to outputs/ (default)
DATA_SOURCE=sample  reads data/sample and writes to outputs/sample, so a quick run
                    never overwrites the published models and figures.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_SOURCE = os.getenv("DATA_SOURCE", "full").strip().lower()
if DATA_SOURCE not in {"full", "sample"}:
    raise ValueError(f"DATA_SOURCE must be 'full' or 'sample', got {DATA_SOURCE!r}")

_IS_SAMPLE = DATA_SOURCE == "sample"
FULL_RAW_DIR = PROJECT_ROOT / "data" / "raw"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"

RAW_DIR = SAMPLE_DIR if _IS_SAMPLE else FULL_RAW_DIR
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / DATA_SOURCE
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "sample" if _IS_SAMPLE else PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"
PUBLISHED_MODELS_DIR = PROJECT_ROOT / "outputs" / "models"  # what the app and the CLI serve
FIGURES_DIR = OUTPUT_DIR / "figures"

# v2 data layer: one extract per SQL file in sql/, see data/README.md
SQL_DIR = PROJECT_ROOT / "sql"
FULL_EXTRACTS_DIR = PROJECT_ROOT / "data" / "extracts"
SAMPLE_EXTRACTS_DIR = SAMPLE_DIR / "extracts"
EXTRACTS_DIR = SAMPLE_EXTRACTS_DIR if _IS_SAMPLE else FULL_EXTRACTS_DIR
