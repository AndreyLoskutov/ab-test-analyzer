"""
Tests for src/data_validation.py
"""

import pandas as pd

from src.data_validation import validate_dataset

# ---------------------------------------------------------------------------
# Fixture - valid base dataset
# ---------------------------------------------------------------------------

def make_valid_df():
    return pd.DataFrame({
        "user_id": range(1, 11),
        "group": ["control"] * 5 + ["treatment"] * 5,
        "landing_page": ["old"] * 5 + ["new"] * 5,
        "time_spent_on_the_page": [3.0, 4.1, 5.2, 3.8, 4.5,
                                   6.0, 7.1, 6.5, 5.9, 6.8],
        "converted": ["no", "yes", "no", "no", "yes",
                      "yes", "yes", "no", "yes", "yes"],
        "language_preferred": ["English", "French", "Spanish",
                               "English", "French",
                               "Spanish", "English", "French",
                               "Spanish", "English"],
    })


# ===========================================================================
# Happy-path
# ===========================================================================

class TestValidDataset:

    def test_valid_dataset_passes(self):
        result = validate_dataset(make_valid_df())
        assert result["passed"] is True

    def test_valid_dataset_no_issues(self):
        result = validate_dataset(make_valid_df())
        assert len(result["issues"]) == 0

    def test_summary_has_expected_keys(self):
        result = validate_dataset(make_valid_df())
        for key in ["n_rows", "n_groups", "group_counts", "n_missing_total",
                    "n_duplicate_ids", "conversion_rate_overall"]:
            assert key in result["summary"]

    def test_n_rows_correct(self):
        df = make_valid_df()
        result = validate_dataset(df)
        assert result["summary"]["n_rows"] == len(df)


# ===========================================================================
# Missing columns
# ===========================================================================

class TestMissingColumns:

    def test_missing_converted_detected(self):
        df = make_valid_df().drop(columns=["converted"])
        result = validate_dataset(df)
        assert result["passed"] is False
        assert any("converted" in issue for issue in result["issues"])

    def test_missing_user_id_detected(self):
        df = make_valid_df().drop(columns=["user_id"])
        result = validate_dataset(df)
        assert result["passed"] is False

    def test_missing_multiple_columns(self):
        df = make_valid_df().drop(columns=["converted", "language_preferred"])
        result = validate_dataset(df)
        assert result["passed"] is False
        assert len(result["issues"]) >= 1

    def test_custom_required_cols_respected(self):
        df = make_valid_df()[["user_id", "group"]]
        result = validate_dataset(df, required_cols=["user_id", "group"])
        assert result["passed"] is True


# ===========================================================================
# Duplicate user IDs
# ===========================================================================

class TestDuplicateUserIds:

    def test_duplicate_id_detected(self):
        df = make_valid_df().copy()
        df.loc[5, "user_id"] = 1  # duplicate ID
        result = validate_dataset(df)
        assert result["passed"] is False
        assert any("duplicate" in issue.lower() for issue in result["issues"])

    def test_no_duplicates_in_clean_data(self):
        result = validate_dataset(make_valid_df())
        assert result["summary"]["n_duplicate_ids"] == 0


# ===========================================================================
# Group validation
# ===========================================================================

class TestGroupValidation:

    def test_three_groups_detected(self):
        df = make_valid_df().copy()
        df.loc[0, "group"] = "holdout"
        result = validate_dataset(df)
        assert result["passed"] is False
        assert any("group" in issue.lower() for issue in result["issues"])

    def test_single_group_detected(self):
        df = make_valid_df().copy()
        df["group"] = "control"
        result = validate_dataset(df)
        assert result["passed"] is False

    def test_unexpected_group_label_detected(self):
        df = make_valid_df().copy()
        df.loc[5, "group"] = "variant"
        result = validate_dataset(df)
        assert result["passed"] is False


# ===========================================================================
# Conversion column validation
# ===========================================================================

class TestConversionValidation:

    def test_non_binary_value_detected(self):
        df = make_valid_df().copy()
        df.loc[0, "converted"] = "maybe"
        result = validate_dataset(df)
        assert result["passed"] is False
        assert any("converted" in issue for issue in result["issues"])

    def test_numeric_binary_rejected(self):
        """The validator expects 'yes'/'no', not 0/1."""
        df = make_valid_df().copy()
        df["converted"] = [0, 1, 0, 0, 1, 1, 1, 0, 1, 1]
        result = validate_dataset(df)
        # Should have issues because '0'/'1' are outside expected set {yes, no}
        assert result["passed"] is False


# ===========================================================================
# Missing values
# ===========================================================================

class TestMissingValues:

    def test_missing_values_detected(self):
        df = make_valid_df().copy()
        df.loc[0, "time_spent_on_the_page"] = None
        result = validate_dataset(df)
        assert result["passed"] is False
        assert any("time_spent_on_the_page" in issue for issue in result["issues"])

    def test_zero_missing_in_clean_data(self):
        result = validate_dataset(make_valid_df())
        assert result["summary"]["n_missing_total"] == 0


# ===========================================================================
# Negative time values
# ===========================================================================

class TestTimeColumn:

    def test_negative_time_detected(self):
        df = make_valid_df().copy()
        df.loc[2, "time_spent_on_the_page"] = -1.5
        result = validate_dataset(df)
        assert result["passed"] is False
        assert any("negative" in issue for issue in result["issues"])

    def test_non_numeric_time_detected(self):
        df = make_valid_df().copy()
        df["time_spent_on_the_page"] = df["time_spent_on_the_page"].astype(str)
        df.loc[0, "time_spent_on_the_page"] = "unknown"
        # After astype(str), dtype is object - validator should flag this
        result = validate_dataset(df)
        assert result["passed"] is False
