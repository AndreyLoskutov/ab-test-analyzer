"""
Importable helpers for the Streamlit app.

These functions keep input handling and business-language messaging testable
without importing Streamlit or executing the app script.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from src.config import (
    BINARY_VALUES,
    CONVERSION_COL,
    DEFAULT_DATA_PATH,
    GROUP_COL,
    LANDING_PAGE_COL,
    PROJECT_ROOT,
    TIME_COL,
    TRUTHY_VALUES,
)

PREFERRED_GROUP_COLUMNS = (
    GROUP_COL,
    "variant",
    "variation",
    "experiment_group",
    "ab_group",
    "bucket",
    "arm",
    LANDING_PAGE_COL,
)
PREFERRED_METRIC_COLUMNS = (
    TIME_COL,
    CONVERSION_COL,
    "conversion",
    "conversion_rate",
    "revenue",
    "purchase",
    "order_value",
)
METRIC_NAME_HINTS = (
    "converted",
    "conversion",
    "metric",
    "revenue",
    "time",
    "duration",
    "spent",
    "rate",
    "score",
    "value",
)
GUARDRAIL_DEFINITIONS = (
    {
        "guardrail": "Retention",
        "column_hints": ("retention", "retained", "renewal", "churn"),
        "why": "Initial conversion can rise while subscriber quality or renewal behavior worsens.",
        "rollout_requirement": "Retention/churn is neutral or better versus control.",
    },
    {
        "guardrail": "Revenue per subscriber",
        "column_hints": ("revenue", "subscriber_value", "ltv", "arpu", "subscription_value"),
        "why": "More subscribers are not enough if downstream value declines.",
        "rollout_requirement": "Revenue per subscriber is neutral or better versus control.",
    },
    {
        "guardrail": "Page load time",
        "column_hints": ("load_time", "latency", "performance", "lcp", "page_speed"),
        "why": "A slower page can hurt experience and bias time-on-page interpretation.",
        "rollout_requirement": "Load-time metrics stay within the pre-defined performance budget.",
    },
    {
        "guardrail": "Bounce / unsubscribe",
        "column_hints": ("bounce", "unsubscribe", "opt_out", "exit_rate"),
        "why": "A treatment should not increase immediate exits or later opt-outs.",
        "rollout_requirement": "Bounce and unsubscribe rates are neutral or better versus control.",
    },
    {
        "guardrail": "Novelty effect monitoring",
        "column_hints": ("week", "cohort", "date", "period", "day", "novelty"),
        "why": "Early engagement lift can decay after users become familiar with the new design.",
        "rollout_requirement": "Effect remains stable across follow-up windows, especially weeks 2-4.",
    },
)


def _display_data_source(path: Path) -> str:
    """Return a UI-safe dataset path without exposing local machine folders."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def load_csv_data(upload: BinaryIO | None = None, default_path: Path = DEFAULT_DATA_PATH) -> tuple[pd.DataFrame, str]:
    """Load uploaded CSV data, the project demo CSV, or a fallback sample."""
    if upload is not None:
        return pd.read_csv(upload), "uploaded CSV"
    if default_path.exists():
        return pd.read_csv(default_path), _display_data_source(default_path)
    fallback = """user_id,group,landing_page,time_spent_on_the_page,converted,language_preferred
1,control,old,3.48,no,Spanish
2,treatment,new,7.13,yes,English
3,treatment,new,4.40,no,Spanish
4,control,old,3.02,no,French
"""
    return pd.read_csv(io.StringIO(fallback)), "built-in fallback sample"


def is_binary_metric(series: pd.Series) -> bool:
    """Return True when a selected metric can be interpreted as binary."""
    non_null = series.dropna()
    if non_null.empty:
        return False
    values = set(non_null.astype(str).str.lower().unique())
    return non_null.nunique() == 2 or values.issubset(BINARY_VALUES)


def to_binary(series: pd.Series) -> pd.Series:
    """Map common truthy values to 1 and all other values to 0."""
    return series.astype(str).str.lower().isin(TRUTHY_VALUES).astype(int)


def _looks_like_identifier(column: str, series: pd.Series) -> bool:
    """Return True for columns that should not be used as experiment groups."""
    name = column.lower()
    return name == "id" or name.endswith("_id") or name.endswith("id") or "uuid" in name or "email" in name


def _looks_like_metric_name(column: str) -> bool:
    """Return True when a column name is more likely an outcome than an assignment."""
    name = column.lower()
    return any(hint in name for hint in METRIC_NAME_HINTS)


def default_group_column_index(df: pd.DataFrame) -> int:
    """Choose a sensible initial group-column index for the app selectbox."""
    columns = list(df.columns)
    if not columns:
        return 0

    two_value_columns = [col for col in columns if df[col].dropna().nunique() == 2]

    for preferred in PREFERRED_GROUP_COLUMNS:
        if preferred in two_value_columns:
            return columns.index(preferred)

    for col in two_value_columns:
        if not _looks_like_identifier(col, df[col]) and not _looks_like_metric_name(col):
            return columns.index(col)

    for preferred in PREFERRED_GROUP_COLUMNS:
        if preferred in columns:
            return columns.index(preferred)

    return 0


def default_metric_column_index(df: pd.DataFrame, group_col: str | None = None) -> int:
    """Choose a sensible initial metric-column index for the app selectbox."""
    columns = list(df.columns)
    if not columns:
        return 0

    excluded = {group_col} if group_col else set()

    for preferred in PREFERRED_METRIC_COLUMNS:
        if preferred in columns and preferred not in excluded:
            return columns.index(preferred)

    for col in columns:
        if col not in excluded and not _looks_like_identifier(col, df[col]) and is_binary_metric(df[col]):
            return columns.index(col)

    for col in columns:
        if col not in excluded and not _looks_like_identifier(col, df[col]):
            return columns.index(col)

    return 0


def detect_guardrail_columns(df: pd.DataFrame) -> list[dict[str, str]]:
    """Return guardrail availability rows for the current dataset."""
    lower_columns = {column: column.lower() for column in df.columns}
    rows = []

    for definition in GUARDRAIL_DEFINITIONS:
        matches = [
            column
            for column, lower_column in lower_columns.items()
            if any(hint in lower_column for hint in definition["column_hints"])
        ]
        rows.append(
            {
                "Guardrail": definition["guardrail"],
                "Status": "Available" if matches else "Missing",
                "Matching columns": ", ".join(matches) if matches else "None",
                "Decision risk": definition["why"],
                "Rollout requirement": definition["rollout_requirement"],
            }
        )

    return rows


def guardrail_expected_columns() -> list[dict[str, str]]:
    """Return expected guardrail column-name hints for the UI."""
    return [
        {
            "Guardrail": definition["guardrail"],
            "Column-name hints": ", ".join(definition["column_hints"]),
        }
        for definition in GUARDRAIL_DEFINITIONS
    ]


def guardrail_decision_message(rows: list[dict[str, str]]) -> str:
    """Summarize whether available guardrails are sufficient for rollout framing."""
    missing = [row["Guardrail"] for row in rows if row["Status"] == "Missing"]
    if missing:
        return (
            f"Not production rollout-ready: {len(missing)} of {len(rows)} guardrail areas "
            f"are missing ({', '.join(missing)})."
        )
    return "Guardrail columns are available. Compare them against pre-defined thresholds before rollout."


def manual_guardrail_decision_message(statuses: list[str]) -> tuple[str, str]:
    """Summarize a manual guardrail assessment for rollout readiness."""
    normalized_statuses = [status.strip().lower() for status in statuses]
    if any(status == "fail" for status in normalized_statuses):
        return "error", "Do not rollout: one or more guardrails failed the product decision check."
    if any(status == "at risk" for status in normalized_statuses):
        return "warning", "Do not rollout yet: resolve at-risk guardrails before launch."
    if any(status == "not measured" for status in normalized_statuses):
        return "warning", "Decision incomplete: measure or manually assess every guardrail before rollout."
    return "success", "Guardrails pass. Continue only if the statistical and business thresholds also pass."


def compute_roi_projection(
    monthly_visitors: int,
    baseline_conversion_rate: float,
    absolute_lift_pp: float,
    revenue_per_subscriber: float,
    retention_rate: float,
    implementation_cost: float,
) -> dict[str, float | None]:
    """Estimate directional ROI from a baseline conversion scenario."""
    baseline_rate = min(max(baseline_conversion_rate / 100, 0), 1)
    projected_rate = min(max((baseline_conversion_rate + absolute_lift_pp) / 100, 0), 1)
    effective_lift_pp = (projected_rate - baseline_rate) * 100

    baseline_subscribers = monthly_visitors * baseline_rate
    projected_subscribers = monthly_visitors * projected_rate
    incremental_subscribers = projected_subscribers - baseline_subscribers
    incremental_retained_subscribers = incremental_subscribers * retention_rate
    gross_incremental_revenue = incremental_retained_subscribers * revenue_per_subscriber
    net_incremental_revenue = gross_incremental_revenue - implementation_cost
    roi = net_incremental_revenue / implementation_cost if implementation_cost > 0 else None

    return {
        "baseline_conversion_rate": baseline_rate,
        "projected_conversion_rate": projected_rate,
        "effective_lift_pp": effective_lift_pp,
        "baseline_subscribers": baseline_subscribers,
        "projected_subscribers": projected_subscribers,
        "incremental_subscribers": incremental_subscribers,
        "incremental_retained_subscribers": incremental_retained_subscribers,
        "gross_incremental_revenue": gross_incremental_revenue,
        "net_incremental_revenue": net_incremental_revenue,
        "roi": roi,
    }


def validate_two_groups(groups: list[object]) -> tuple[bool, str]:
    """Validate that the selected group column contains exactly two groups."""
    if len(groups) == 2:
        return True, ""
    return False, (
        f"Expected exactly 2 groups, but found {len(groups)}: {list(groups)}. "
        "Select the column that identifies control and treatment."
    )


def business_decision_message(p_value: float, alpha: float, metric_kind: str) -> str:
    """Return a concise business interpretation for the statistical decision."""
    if p_value < alpha:
        return (
            f"The {metric_kind} difference is statistically significant at alpha={alpha:.2f}. "
            "Review practical significance and guardrail metrics before rollout."
        )
    return (
        f"The {metric_kind} difference is not statistically significant at alpha={alpha:.2f}. "
        "Do not use this result alone as launch evidence."
    )
