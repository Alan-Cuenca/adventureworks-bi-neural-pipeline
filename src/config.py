"""Project paths and settings.

DATA_SOURCE=full    reads data/extracts and writes to outputs/ (default)
DATA_SOURCE=sample  reads data/sample/extracts and writes to outputs/sample, so a quick run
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

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "sample" if _IS_SAMPLE else PROJECT_ROOT / "outputs"
PUBLISHED_MODELS_DIR = PROJECT_ROOT / "outputs" / "models"  # what the app and the command line serve

# One extract per SQL file in sql/, see data/README.md
SQL_DIR = PROJECT_ROOT / "sql"
FULL_EXTRACTS_DIR = PROJECT_ROOT / "data" / "extracts"
SAMPLE_EXTRACTS_DIR = PROJECT_ROOT / "data" / "sample" / "extracts"
EXTRACTS_DIR = SAMPLE_EXTRACTS_DIR if _IS_SAMPLE else FULL_EXTRACTS_DIR
