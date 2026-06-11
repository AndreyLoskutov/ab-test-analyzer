"""
Shared project configuration.

Keep repository paths and dataset schema constants in one place so notebooks,
apps, validation code, and tests can use the same definitions without hardcoded
local paths.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DEFAULT_DATA_PATH = RAW_DATA_DIR / "abtest.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DEFAULT_REQUIRED_COLS = [
    "user_id",
    "group",
    "landing_page",
    "time_spent_on_the_page",
    "converted",
    "language_preferred",
]

USER_ID_COL = "user_id"
GROUP_COL = "group"
LANDING_PAGE_COL = "landing_page"
CONTROL_LABEL = "control"
TREATMENT_LABEL = "treatment"
CONTROL_PAGE = "old"
TREATMENT_PAGE = "new"
CONVERSION_COL = "converted"
TIME_COL = "time_spent_on_the_page"
LANGUAGE_COL = "language_preferred"

EXPECTED_GROUPS = {CONTROL_LABEL, TREATMENT_LABEL}
EXPECTED_PAGES = {CONTROL_PAGE, TREATMENT_PAGE}
EXPECTED_CONVERSION = {"yes", "no"}
EXPECTED_LANGUAGES = {"english", "french", "spanish"}
BINARY_VALUES = {"yes", "no", "0", "1", "true", "false"}
TRUTHY_VALUES = {"yes", "1", "true"}

DEFAULT_ALPHA = 0.05
DEFAULT_POWER = 0.80
