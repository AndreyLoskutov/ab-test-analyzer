"""
Smoke tests for the Streamlit app support code.
"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from app.app_utils import (
    business_decision_message,
    compute_roi_projection,
    default_group_column_index,
    default_metric_column_index,
    detect_guardrail_columns,
    guardrail_decision_message,
    guardrail_expected_columns,
    is_binary_metric,
    load_csv_data,
    manual_guardrail_decision_message,
    to_binary,
    validate_two_groups,
)


def test_streamlit_app_file_exists():
    assert Path("app/streamlit_app.py").exists()


def test_streamlit_dependency_declared():
    assert importlib.util.find_spec("streamlit") is not None


def test_default_app_data_loads():
    df, source = load_csv_data()
    assert not df.empty
    assert {"group", "time_spent_on_the_page", "converted"}.issubset(df.columns)
    assert source == "data/raw/abtest.csv"


def test_binary_metric_helpers():
    series = pd.Series(["yes", "no", "yes"])
    assert is_binary_metric(series)
    assert to_binary(series).tolist() == [1, 0, 1]


def test_default_app_column_selection_uses_experiment_fields():
    df, _ = load_csv_data()

    group_col = df.columns[default_group_column_index(df)]
    metric_col = df.columns[default_metric_column_index(df, group_col)]

    assert group_col == "group"
    assert metric_col == "time_spent_on_the_page"


def test_default_group_column_falls_back_to_landing_page():
    df = pd.DataFrame(
        {
            "user_id": [101, 102, 103, 104],
            "landing_page": ["old", "new", "old", "new"],
            "converted": ["no", "yes", "no", "yes"],
        }
    )

    group_col = df.columns[default_group_column_index(df)]

    assert group_col == "landing_page"


def test_default_metric_column_uses_non_standard_continuous_metric():
    df = pd.DataFrame(
        {
            "user_id": [101, 102, 103, 104],
            "variant": ["A", "B", "A", "B"],
            "time_on_page": [10.1, 12.4, 9.8, 14.2],
        }
    )

    group_col = df.columns[default_group_column_index(df)]
    metric_col = df.columns[default_metric_column_index(df, group_col)]

    assert group_col == "variant"
    assert metric_col == "time_on_page"


def test_guardrail_detection_reports_missing_and_available_columns():
    df = pd.DataFrame(
        {
            "retention_30d": [0, 1],
            "revenue_per_subscriber": [20.0, 25.0],
            "page_load_time": [1.2, 1.3],
            "bounce_rate": [0.4, 0.3],
            "experiment_week": [1, 2],
        }
    )

    rows = detect_guardrail_columns(df)

    assert all(row["Status"] == "Available" for row in rows)
    assert "Guardrail columns are available" in guardrail_decision_message(rows)


def test_guardrail_expected_columns_exposes_hints():
    rows = guardrail_expected_columns()

    assert len(rows) == 5
    assert any("retention" in row["Column-name hints"] for row in rows)


def test_manual_guardrail_decision_message_prioritizes_risk():
    assert manual_guardrail_decision_message(["Pass"] * 5)[0] == "success"
    assert manual_guardrail_decision_message(["Pass", "Not measured"])[0] == "warning"
    assert manual_guardrail_decision_message(["Pass", "At risk"])[0] == "warning"
    assert manual_guardrail_decision_message(["Pass", "Fail", "At risk"])[0] == "error"


def test_roi_projection_calculates_incremental_value():
    result = compute_roi_projection(
        monthly_visitors=10_000,
        baseline_conversion_rate=10.0,
        absolute_lift_pp=2.0,
        revenue_per_subscriber=25.0,
        retention_rate=0.80,
        implementation_cost=1_000.0,
    )

    assert result["baseline_subscribers"] == 1_000
    assert result["projected_subscribers"] == 1_200
    assert result["incremental_subscribers"] == 200
    assert result["incremental_retained_subscribers"] == 160
    assert result["gross_incremental_revenue"] == 4_000
    assert result["net_incremental_revenue"] == 3_000
    assert result["roi"] == 3.0


def test_roi_projection_caps_impossible_conversion_rates():
    result = compute_roi_projection(
        monthly_visitors=1_000,
        baseline_conversion_rate=95.0,
        absolute_lift_pp=10.0,
        revenue_per_subscriber=10.0,
        retention_rate=1.0,
        implementation_cost=100.0,
    )

    assert result["projected_conversion_rate"] == 1.0
    assert result["effective_lift_pp"] == pytest.approx(5.0)
    assert result["incremental_subscribers"] == 50


def test_group_validation_and_business_message():
    valid, message = validate_two_groups(["control", "treatment"])
    assert valid is True
    assert message == ""

    valid, message = validate_two_groups(["control"])
    assert valid is False
    assert "Expected exactly 2 groups" in message

    decision = business_decision_message(0.2, 0.05, "conversion-rate")
    assert "not statistically significant" in decision
