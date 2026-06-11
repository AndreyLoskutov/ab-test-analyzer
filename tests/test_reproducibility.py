"""
Lightweight reproducibility smoke tests.
"""

from pathlib import Path

from src import config


def test_project_paths_are_relative_to_repository():
    assert config.PROJECT_ROOT == Path(__file__).resolve().parents[1]
    assert config.DEFAULT_DATA_PATH == config.PROJECT_ROOT / "data" / "raw" / "abtest.csv"


def test_default_dataset_exists():
    assert config.DEFAULT_DATA_PATH.exists()


def test_required_columns_match_project_schema():
    assert config.DEFAULT_REQUIRED_COLS == [
        config.USER_ID_COL,
        config.GROUP_COL,
        config.LANDING_PAGE_COL,
        config.TIME_COL,
        config.CONVERSION_COL,
        config.LANGUAGE_COL,
    ]
