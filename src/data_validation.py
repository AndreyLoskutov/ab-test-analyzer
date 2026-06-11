"""
data_validation.py
------------------
Input validation and quality checks for A/B test datasets.

Usage
-----
    from src.data_validation import validate_dataset

    result = validate_dataset(df)
    if not result["passed"]:
        for issue in result["issues"]:
            print("ISSUE:", issue)
"""

from __future__ import annotations

import pandas as pd

from src.config import (
    CONTROL_LABEL,
    CONTROL_PAGE,
    CONVERSION_COL,
    DEFAULT_REQUIRED_COLS,
    EXPECTED_CONVERSION,
    EXPECTED_GROUPS,
    EXPECTED_LANGUAGES,
    GROUP_COL,
    LANDING_PAGE_COL,
    LANGUAGE_COL,
    TIME_COL,
    TREATMENT_LABEL,
    TREATMENT_PAGE,
    USER_ID_COL,
)


def _normalized_strings(series: pd.Series) -> pd.Series:
    """Return non-null values as lowercase strings for category validation."""
    return series.dropna().astype(str).str.lower()


def validate_dataset(
    df: pd.DataFrame,
    required_cols: list[str] | None = None,
) -> dict:
    """
    Validate an A/B test dataset for correctness and completeness.

    Checks performed
    ----------------
    1. Required columns are present.
    2. No missing values in required columns.
    3. No duplicate user_id values.
    4. Exactly 2 group labels (control / treatment).
    5. landing_page values are consistent with group (control → old, treatment → new).
    6. converted column is binary (yes / no).
    7. language_preferred contains expected categories.
    8. time_spent_on_the_page is numeric and non-negative.

    Parameters
    ----------
    df : pd.DataFrame
        The A/B test dataset to validate.
    required_cols : list of str, optional
        Columns that must be present. Defaults to the project's standard columns.

    Returns
    -------
    dict
        Keys:
          passed   (bool)          - True if no blocking issues found.
          issues   (list of str)   - Blocking problems that must be fixed.
          warnings (list of str)   - Non-blocking concerns worth investigating.
          summary  (dict)          - Quick stats: n_rows, n_groups, etc.
    """
    if required_cols is None:
        required_cols = DEFAULT_REQUIRED_COLS

    issues: list[str] = []
    warnings_list: list[str] = []

    # ------------------------------------------------------------------
    # 1. Required columns
    # ------------------------------------------------------------------
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        issues.append(f"Missing required column(s): {missing_cols}")
        # Cannot proceed with further checks if columns are missing
        return {
            "passed": False,
            "issues": issues,
            "warnings": warnings_list,
            "summary": {"n_rows": len(df)},
        }

    # ------------------------------------------------------------------
    # 2. Missing values
    # ------------------------------------------------------------------
    null_counts = df[required_cols].isnull().sum()
    for col, count in null_counts.items():
        if count > 0:
            issues.append(
                f"Column '{col}' has {count} missing value(s) "
                f"({count / len(df):.1%} of rows)."
            )

    # ------------------------------------------------------------------
    # 3. Duplicate user IDs
    # ------------------------------------------------------------------
    n_dupes = int(df[USER_ID_COL].duplicated().sum()) if USER_ID_COL in df.columns else 0
    if n_dupes > 0:
        issues.append(
            f"Found {n_dupes} duplicate user_id value(s). "
            "Each user should appear only once."
        )

    # ------------------------------------------------------------------
    # 4. Group labels
    # ------------------------------------------------------------------
    if GROUP_COL in df.columns:
        actual_groups = set(_normalized_strings(df[GROUP_COL]).unique())
        unexpected_groups = actual_groups - EXPECTED_GROUPS
        if unexpected_groups:
            issues.append(
                f"Unexpected group label(s): {unexpected_groups}. "
                f"Expected: {EXPECTED_GROUPS}."
            )
        if len(actual_groups) < 2:
            issues.append(
                f"Only {len(actual_groups)} group(s) found. "
                "A/B test requires exactly 2 groups."
            )
        if len(actual_groups) > 2:
            issues.append(
                f"Found {len(actual_groups)} groups: {actual_groups}. "
                "Expected exactly 2 (control and treatment)."
            )

    # ------------------------------------------------------------------
    # 5. Landing page / group consistency
    # ------------------------------------------------------------------
    if GROUP_COL in df.columns and LANDING_PAGE_COL in df.columns:
        normalized_groups = df[GROUP_COL].astype(str).str.lower()
        normalized_pages = df[LANDING_PAGE_COL].astype(str).str.lower()
        ctrl_mask = normalized_groups == CONTROL_LABEL
        trt_mask = normalized_groups == TREATMENT_LABEL

        if ctrl_mask.any():
            ctrl_pages = normalized_pages.loc[ctrl_mask].dropna().unique()
            if not all(p == CONTROL_PAGE for p in ctrl_pages):
                warnings_list.append(
                    f"Control group has non-{CONTROL_PAGE!r} landing page values: {list(ctrl_pages)}."
                )

        if trt_mask.any():
            trt_pages = normalized_pages.loc[trt_mask].dropna().unique()
            if not all(p == TREATMENT_PAGE for p in trt_pages):
                warnings_list.append(
                    f"Treatment group has non-{TREATMENT_PAGE!r} landing page values: {list(trt_pages)}."
                )

    # ------------------------------------------------------------------
    # 6. Conversion column - must be binary
    # ------------------------------------------------------------------
    if CONVERSION_COL in df.columns:
        actual_conv = set(_normalized_strings(df[CONVERSION_COL]).unique())
        unexpected_conv = actual_conv - EXPECTED_CONVERSION
        if unexpected_conv:
            issues.append(
                f"Unexpected 'converted' value(s): {unexpected_conv}. "
                f"Expected: {EXPECTED_CONVERSION}."
            )

    # ------------------------------------------------------------------
    # 7. Language column
    # ------------------------------------------------------------------
    if LANGUAGE_COL in df.columns:
        actual_langs = set(_normalized_strings(df[LANGUAGE_COL]).unique())
        unexpected_langs = actual_langs - EXPECTED_LANGUAGES
        if unexpected_langs:
            warnings_list.append(
                f"Unexpected language value(s): {unexpected_langs}. "
                f"Expected: {EXPECTED_LANGUAGES}."
            )

    # ------------------------------------------------------------------
    # 8. Time column - numeric and non-negative
    # ------------------------------------------------------------------
    if TIME_COL in df.columns:
        time_col = df[TIME_COL]
        if not pd.api.types.is_numeric_dtype(time_col):
            issues.append("'time_spent_on_the_page' is not numeric.")
        else:
            n_negative = (time_col.dropna() < 0).sum()
            if n_negative > 0:
                issues.append(
                    f"'time_spent_on_the_page' has {n_negative} negative value(s)."
                )
            n_zero = (time_col.dropna() == 0).sum()
            if n_zero > 0:
                warnings_list.append(
                    f"'time_spent_on_the_page' has {n_zero} zero value(s). "
                    "Verify these are real 0-second visits, not data errors."
                )

    # ------------------------------------------------------------------
    # Group balance warning
    # ------------------------------------------------------------------
    group_counts = df[GROUP_COL].value_counts() if GROUP_COL in df.columns else pd.Series(dtype=int)
    if len(group_counts) == 2:
        ratio = group_counts.max() / group_counts.min()
        if ratio > 1.1:
            warnings_list.append(
                f"Group sizes are imbalanced (ratio {ratio:.2f}): {group_counts.to_dict()}. "
                "This may reduce power and should be checked."
            )

    # ------------------------------------------------------------------
    # Summary stats
    # ------------------------------------------------------------------
    conversion_rate = None
    if CONVERSION_COL in df.columns:
        conversion_rate = float((_normalized_strings(df[CONVERSION_COL]) == "yes").mean())

    summary = {
        "n_rows": len(df),
        "n_groups": df[GROUP_COL].nunique() if GROUP_COL in df.columns else 0,
        "group_counts": group_counts.to_dict(),
        "n_missing_total": int(df[required_cols].isnull().sum().sum()),
        "n_duplicate_ids": n_dupes,
        "conversion_rate_overall": conversion_rate,
    }

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "warnings": warnings_list,
        "summary": summary,
    }


def print_validation_report(result: dict) -> None:
    """Pretty-print the output of validate_dataset()."""
    status = "✅ PASSED" if result["passed"] else "❌ FAILED"
    print(f"\n{'='*50}")
    print(f"Data Validation Report - {status}")
    print(f"{'='*50}")

    s = result["summary"]
    print(f"\nSummary: {s['n_rows']} rows | "
          f"{s['n_groups']} groups | "
          f"{s['n_missing_total']} missing values | "
          f"{s['n_duplicate_ids']} duplicate IDs")

    if result["issues"]:
        print("\n🔴 Blocking Issues:")
        for i, issue in enumerate(result["issues"], 1):
            print(f"  {i}. {issue}")

    if result["warnings"]:
        print("\n🟡 Warnings:")
        for i, w in enumerate(result["warnings"], 1):
            print(f"  {i}. {w}")

    if not result["issues"] and not result["warnings"]:
        print("\n  No issues or warnings found.")
    print()
