"""
Schema checks for the small included demo dataset.
"""

import pandas as pd

from src.config import DEFAULT_DATA_PATH, DEFAULT_REQUIRED_COLS
from src.data_validation import validate_dataset


def test_demo_dataset_schema_and_validation():
    assert DEFAULT_DATA_PATH.exists()

    df = pd.read_csv(DEFAULT_DATA_PATH)
    assert list(df.columns) == DEFAULT_REQUIRED_COLS
    assert df.shape == (100, 6)

    validation = validate_dataset(df)
    assert validation["passed"] is True
    assert validation["summary"]["n_rows"] == 100
