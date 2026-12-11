"""Project paths and constants."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "home-credit-default-risk" / "home-credit-default-risk"
CLEANED_DATA_DIR = ROOT_DIR / "data" / "cleaned"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT_DIR / "models"
SLIDES_DIR = ROOT_DIR / "slides"

RANDOM_STATE = 42
TARGET_COL = "TARGET"
ID_COL = "SK_ID_CURR"
