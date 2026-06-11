"""
A/B Test Analyzer - interactive Streamlit app.

Upload any A/B test CSV, pick group and metric columns,
and get the appropriate statistical test, effect size,
confidence interval, power estimate, and a plain-English recommendation.

Run
---
    # macOS / Linux
    streamlit run app/streamlit_app.py

    # Windows PowerShell
    python -m streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Make src/ importable when running from any working directory
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
from src.abtest_utils import (
    bayesian_conversion_test,
    check_normality,
    check_variance_equality,
    compute_required_n,
    run_ttest,
    run_ztest,
)
from src.config import (
    DEFAULT_ALPHA,
    DEFAULT_POWER,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="A/B Test Analyzer",
    page_icon="📊",
    layout="centered",
)

@st.cache_data(show_spinner=False)
def cached_load_csv_data(upload):
    """Cache default and uploaded CSV loading."""
    return load_csv_data(upload)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📊 A/B Test Analyzer")
st.caption(
    "Upload an A/B test CSV - or use the demo dataset. "
    "Select group and metric columns. Get the right test, p-value, "
    "confidence interval, effect size, and power estimate."
)
st.caption(
    "No model artifact is loaded or trained at startup; the app runs statistical tests "
    "on tabular experiment data."
)

st.divider()

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
upload = st.file_uploader("Upload CSV file", type=["csv"])

if upload is None:
    df, source_label = cached_load_csv_data(None)
    st.info(f"No file uploaded - using `{source_label}`.")
else:
    try:
        df, source_label = cached_load_csv_data(upload)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        st.stop()

st.markdown("**Preview** (first 5 rows)")
st.dataframe(df.head(), width="stretch")
st.caption(f"Dataset: {len(df):,} rows × {len(df.columns)} columns")

st.divider()

# ---------------------------------------------------------------------------
# Column selection
# ---------------------------------------------------------------------------
st.subheader("⚙️ Configuration")

col1, col2, col3 = st.columns(3)
with col1:
    group_col = st.selectbox("Group column", df.columns, index=default_group_column_index(df))
with col2:
    metric_col = st.selectbox(
        "Metric column",
        df.columns,
        index=default_metric_column_index(df, group_col),
    )
with col3:
    alpha = st.slider("Significance level α", 0.01, 0.10, DEFAULT_ALPHA, step=0.01)

# ---------------------------------------------------------------------------
# Input validation - groups
# ---------------------------------------------------------------------------
results_tab, decision_tab, roi_tab = st.tabs(["A/B test results", "Product decision", "ROI planner"])

with decision_tab:
    st.subheader("Product decision guardrails")
    guardrail_rows = detect_guardrail_columns(df)
    missing_guardrails = sum(row["Status"] == "Missing" for row in guardrail_rows)

    if missing_guardrails:
        st.warning(guardrail_decision_message(guardrail_rows))
    else:
        st.success(guardrail_decision_message(guardrail_rows))

    if missing_guardrails:
        st.info(
            "Missing means the uploaded CSV does not contain columns whose names match "
            "the expected guardrail hints. The analysis still works, but the rollout "
            "decision is incomplete until these metrics are measured or assessed."
        )

    st.dataframe(pd.DataFrame(guardrail_rows), width="stretch", hide_index=True)

    with st.expander("Expected guardrail column names", expanded=bool(missing_guardrails)):
        st.dataframe(pd.DataFrame(guardrail_expected_columns()), width="stretch", hide_index=True)

    st.markdown("**Manual guardrail assessment**")
    st.caption("Use this when guardrail metrics are reviewed outside the uploaded CSV.")
    assessment_options = ["Not measured", "Pass", "At risk", "Fail"]
    manual_statuses = []

    for row in guardrail_rows:
        default_assessment = "Pass" if row["Status"] == "Available" else "Not measured"
        label_col, select_col = st.columns([2, 1])

        with label_col:
            st.write(f"**{row['Guardrail']}**")
            st.caption(row["Rollout requirement"])

        with select_col:
            guardrail_key = row["Guardrail"].lower().replace(" ", "_").replace("/", "_")
            manual_statuses.append(
                st.selectbox(
                    row["Guardrail"],
                    assessment_options,
                    index=assessment_options.index(default_assessment),
                    key=f"guardrail_assessment_{guardrail_key}",
                    label_visibility="collapsed",
                )
            )

    manual_level, manual_message = manual_guardrail_decision_message(manual_statuses)
    if manual_level == "error":
        st.error(manual_message)
    elif manual_level == "warning":
        st.warning(manual_message)
    else:
        st.success(manual_message)

    st.markdown("**Pre-defined rollout rule**")
    st.table(
        pd.DataFrame(
            [
                {"Step": "Primary metric", "Requirement": "Conversion is the primary decision metric."},
                {
                    "Step": "Statistical evidence",
                    "Requirement": f"Primary metric rejects H0 at alpha={alpha:.2f}.",
                },
                {
                    "Step": "Business threshold",
                    "Requirement": "Confidence interval clears the pre-defined MDE.",
                },
                {
                    "Step": "Guardrails",
                    "Requirement": (
                        "Retention, revenue, load time, bounce/unsubscribe, "
                        "and novelty are neutral or better."
                    ),
                },
                {
                    "Step": "Rollout",
                    "Requirement": "Ship gradually and monitor downstream metrics after launch.",
                },
            ]
        )
    )

with roi_tab:
    st.subheader("Directional ROI scenario planner")
    st.info(
        "This is a financial scenario model, not experiment proof. Use the A/B test results "
        "tab for statistical evidence and the Product decision tab for guardrails before rollout."
    )

    default_baseline_rate = 10.0
    default_lift_pp = 1.0
    default_ci_low_pp = None
    default_ci_high_pp = None
    roi_source_note = "Enter a scenario lift manually, then pair the result with statistical evidence and guardrails."
    roi_metric_col = "converted" if "converted" in df.columns and is_binary_metric(df["converted"]) else metric_col
    roi_groups = df[group_col].dropna().unique() if group_col in df.columns else []

    if len(roi_groups) == 2 and roi_metric_col in df.columns and is_binary_metric(df[roi_metric_col]):
        group_a_label, group_b_label = roi_groups[0], roi_groups[1]
        roi_a_series = to_binary(df.loc[df[group_col] == group_a_label, roi_metric_col])
        roi_b_series = to_binary(df.loc[df[group_col] == group_b_label, roi_metric_col])

        if len(roi_a_series) > 0 and len(roi_b_series) > 0:
            roi_a = roi_a_series.mean()
            roi_b = roi_b_series.mean()
            default_baseline_rate = float(roi_a * 100)
            default_lift_pp = float((roi_b - roi_a) * 100)

            roi_test = run_ztest(
                int(roi_a_series.sum()),
                len(roi_a_series),
                int(roi_b_series.sum()),
                len(roi_b_series),
                alpha=alpha,
                alternative="two-sided",
            )
            default_ci_low_pp = float(roi_test["ci_low"] * 100)
            default_ci_high_pp = float(roi_test["ci_high"] * 100)
            roi_source_note = (
                f"Defaults use observed lift from `{roi_metric_col}` for `{group_a_label}` "
                f"vs `{group_b_label}`. Edit the scenario inputs if finance assumptions differ."
            )

    st.caption(roi_source_note)

    r1, r2 = st.columns(2)
    with r1:
        monthly_visitors = st.number_input(
            "Monthly eligible visitors",
            min_value=0,
            value=max(int(len(df) * 100), 10_000),
            step=500,
        )
        absolute_lift_pp = st.number_input(
            "Expected absolute conversion lift (pp, scenario)",
            value=round(default_lift_pp, 2),
            step=0.25,
        )
        revenue_per_subscriber = st.number_input(
            "Revenue per subscriber",
            min_value=0.0,
            value=25.0,
            step=1.0,
            format="%.2f",
        )
    with r2:
        baseline_conversion = st.number_input(
            "Baseline conversion rate (% used in scenario)",
            min_value=0.0,
            max_value=100.0,
            value=round(default_baseline_rate, 2),
            step=0.25,
        )
        retention_rate_pct = st.slider("Retained subscribers (%)", 0.0, 100.0, 80.0, step=1.0)
        implementation_cost = st.number_input(
            "Implementation cost",
            min_value=0.0,
            value=5_000.0,
            step=500.0,
            format="%.2f",
        )

    roi_projection = compute_roi_projection(
        monthly_visitors=int(monthly_visitors),
        baseline_conversion_rate=float(baseline_conversion),
        absolute_lift_pp=float(absolute_lift_pp),
        revenue_per_subscriber=float(revenue_per_subscriber),
        retention_rate=float(retention_rate_pct / 100),
        implementation_cost=float(implementation_cost),
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Baseline subscribers", f"{roi_projection['baseline_subscribers']:,.0f}")
    k2.metric("Projected subscribers", f"{roi_projection['projected_subscribers']:,.0f}")
    k3.metric("Incremental retained subscribers", f"{roi_projection['incremental_retained_subscribers']:,.0f}")

    k4, k5, k6 = st.columns(3)
    k4.metric("Gross incremental revenue", f"${roi_projection['gross_incremental_revenue']:,.0f}")
    k5.metric("Net incremental revenue", f"${roi_projection['net_incremental_revenue']:,.0f}")
    roi_value = roi_projection["roi"]
    k6.metric("ROI", "N/A" if roi_value is None else f"{roi_value:.1%}")

    if abs(float(roi_projection["effective_lift_pp"]) - float(absolute_lift_pp)) > 0.001:
        st.warning(
            f"The requested lift was capped to {roi_projection['effective_lift_pp']:+.2f} pp "
            "because conversion rates cannot go below 0% or above 100%."
        )

    scenario_rows = [
        {
            "Scenario": "Expected scenario input",
            "Lift used": f"{roi_projection['effective_lift_pp']:+.2f} pp",
            "Projected conversion": f"{roi_projection['projected_conversion_rate']:.2%}",
            "Incremental retained subscribers": f"{roi_projection['incremental_retained_subscribers']:,.0f}",
            "Net incremental revenue": f"${roi_projection['net_incremental_revenue']:,.0f}",
            "ROI": "N/A" if roi_value is None else f"{roi_value:.1%}",
        }
    ]

    if default_ci_low_pp is not None:
        conservative_projection = compute_roi_projection(
            monthly_visitors=int(monthly_visitors),
            baseline_conversion_rate=float(baseline_conversion),
            absolute_lift_pp=float(default_ci_low_pp),
            revenue_per_subscriber=float(revenue_per_subscriber),
            retention_rate=float(retention_rate_pct / 100),
            implementation_cost=float(implementation_cost),
        )
        conservative_roi = conservative_projection["roi"]
        scenario_rows.append(
            {
                "Scenario": "Conservative CI lower-bound scenario",
                "Lift used": f"{conservative_projection['effective_lift_pp']:+.2f} pp",
                "Projected conversion": f"{conservative_projection['projected_conversion_rate']:.2%}",
                "Incremental retained subscribers": (
                    f"{conservative_projection['incremental_retained_subscribers']:,.0f}"
                ),
                "Net incremental revenue": f"${conservative_projection['net_incremental_revenue']:,.0f}",
                "ROI": "N/A" if conservative_roi is None else f"{conservative_roi:.1%}",
            }
        )

    st.markdown("**Scenario sensitivity**")
    st.dataframe(pd.DataFrame(scenario_rows), width="stretch", hide_index=True)

    if default_ci_low_pp is not None and default_ci_high_pp is not None:
        st.caption(
            f"Observed A/B lift CI used for sensitivity: "
            f"[{default_ci_low_pp:+.2f} pp, {default_ci_high_pp:+.2f} pp]."
        )

    st.caption(
        f"Baseline conversion input: {baseline_conversion:.2f}%. "
        "Treat ROI as planning context, not as launch evidence by itself."
    )

with results_tab:
    run_btn = st.button("▶ Run Analysis", type="primary", width="stretch")

    if run_btn:
        groups = df[group_col].dropna().unique()

        groups_valid, group_error = validate_two_groups(list(groups))
        if not groups_valid:
            st.error(f"**Invalid group column.** {group_error}")
            st.stop()

        group_a_label, group_b_label = groups[0], groups[1]
        s_a = df.loc[df[group_col] == group_a_label, metric_col].dropna()
        s_b = df.loc[df[group_col] == group_b_label, metric_col].dropna()

        if len(s_a) == 0 or len(s_b) == 0:
            st.error("One or both groups have no valid observations for the selected metric column.")
            st.stop()

        # ------------------------------------------------------------------
        # Determine test type
        # ------------------------------------------------------------------
        is_binary = is_binary_metric(df[metric_col])

        st.divider()
        st.subheader(f"📋 Results: `{group_a_label}` (A) vs `{group_b_label}` (B)")

        # ==================================================================
        # PATH A - Binary metric → Z-test
        # ==================================================================
        if is_binary:
            st.markdown("**Selected test:** Two-proportion Z-test *(binary outcome detected)*")

            a_binary = to_binary(s_a)
            b_binary = to_binary(s_b)

            n_a, n_b = len(a_binary), len(b_binary)
            succ_a, succ_b = int(a_binary.sum()), int(b_binary.sum())

            result = run_ztest(succ_a, n_a, succ_b, n_b, alpha=alpha, alternative="two-sided")
            p_value = result["p_value"]

            # Metrics row
            m1, m2, m3 = st.columns(3)
            m1.metric(f"Conversion A ({group_a_label})", f"{result['prop_a']:.1%}", f"n={n_a}")
            m2.metric(f"Conversion B ({group_b_label})", f"{result['prop_b']:.1%}", f"n={n_b}")
            m3.metric("Absolute lift (B − A)", f"{result['absolute_lift']:+.1%}")

            m4, m5, m6 = st.columns(3)
            m4.metric("Relative lift", f"{result['relative_lift']:+.1%}")
            m5.metric("p-value", f"{p_value:.4f}", delta=None)
            m6.metric("Z-statistic", f"{result['statistic']:.3f}")

            st.info(
                f"**Two-sided 95% confidence interval for difference (B − A):** "
                f"[{result['ci_low']:.4f}, {result['ci_high']:.4f}]"
            )

            # Decision
            if p_value < alpha:
                st.success(
                    f"✅ **Reject H₀** (p = {p_value:.4f} < α = {alpha}). "
                    "The difference in conversion rates is statistically significant."
                )
            else:
                st.warning(
                    f"⚠️ **Fail to reject H₀** (p = {p_value:.4f} ≥ α = {alpha}). "
                    "No statistically significant difference detected."
                )
            st.caption(business_decision_message(p_value, alpha, "conversion-rate"))

            st.markdown(
                "> **Plain-English interpretation:** "
                + result["interpretation"]
            )

            # Power analysis
            with st.expander("🔋 Power analysis"):
                obs_diff = abs(result["absolute_lift"])
                pooled_p = (succ_a + succ_b) / (n_a + n_b)
                if pooled_p > 0 and pooled_p < 1 and obs_diff > 0:
                    # Cohen's h for proportions
                    h = 2 * (np.arcsin(np.sqrt(result["prop_b"])) - np.arcsin(np.sqrt(result["prop_a"])))
                    req_n = compute_required_n(abs(h), alpha=alpha, power=DEFAULT_POWER, test_type="z")
                    st.write(
                        f"**Required N per arm** to detect a {obs_diff:.1%} absolute lift "
                        f"with {DEFAULT_POWER:.0%} power at α={alpha}: **≈ {req_n:,}**"
                    )
                    st.caption(
                        "⚠️ Post-hoc power is informational only. "
                        "Plan sample size *before* running the experiment."
                    )

            # Bayesian section
            with st.expander("🔮 Bayesian A/B test (Beta-Binomial)"):
                bayes = bayesian_conversion_test(succ_a, n_a, succ_b, n_b)
                b1, b2, b3 = st.columns(3)
                b1.metric("P(B > A)", f"{bayes['prob_b_better']:.3f}")
                b2.metric("Expected lift", f"{bayes['expected_lift']:+.3f}")
                b3.metric("95% Credible Interval", f"[{bayes['ci_low']:.3f}, {bayes['ci_high']:.3f}]")
                st.caption(bayes["interpretation"])

        # ==================================================================
        # PATH B - Continuous metric → t-test
        # ==================================================================
        else:
            st.markdown("**Selected test:** Welch's two-sample t-test *(continuous outcome detected)*")

            # Assumption checks (shown in expander, do not block analysis)
            with st.expander("🔍 Assumption checks"):
                norm_a = check_normality(s_a, label=str(group_a_label))
                norm_b = check_normality(s_b, label=str(group_b_label))
                lev = check_variance_equality(s_a, s_b)

                st.markdown(
                    f"**Shapiro-Wilk** - {group_a_label}: W={norm_a['statistic']:.4f}, "
                    f"p={norm_a['p_value']:.4f} → {'normal ✅' if norm_a['normal'] else 'non-normal ⚠️'}"
                )
                st.markdown(
                    f"**Shapiro-Wilk** - {group_b_label}: W={norm_b['statistic']:.4f}, "
                    f"p={norm_b['p_value']:.4f} → {'normal ✅' if norm_b['normal'] else 'non-normal ⚠️'}"
                )
                st.markdown(
                    f"**Levene's test** - F={lev['statistic']:.4f}, p={lev['p_value']:.4f} → "
                    f"{'equal variances ✅' if lev['equal_variances'] else 'unequal variances ⚠️ (Welch is robust)'}"
                )
                st.caption(norm_a["note"])

            result = run_ttest(s_a, s_b, alpha=alpha, alternative="two-sided")
            p_value = result["p_value"]

            m1, m2, m3 = st.columns(3)
            m1.metric(f"Mean A ({group_a_label})", f"{result['mean_a']:.3f}", f"n={result['n_a']}")
            m2.metric(f"Mean B ({group_b_label})", f"{result['mean_b']:.3f}", f"n={result['n_b']}")
            diff = result["mean_b"] - result["mean_a"]
            m3.metric("Mean difference (B − A)", f"{diff:+.3f}")

            m4, m5, m6 = st.columns(3)
            m4.metric("Cohen's d", f"{result['cohens_d']:+.3f}")
            m5.metric("p-value", f"{p_value:.4f}")
            m6.metric("t-statistic", f"{result['statistic']:.3f}")

            st.info(
                f"**Two-sided 95% confidence interval for difference (B − A):** "
                f"[{result['ci_low']:.4f}, {result['ci_high']:.4f}]"
            )

            if p_value < alpha:
                st.success(
                    f"✅ **Reject H₀** (p = {p_value:.4f} < α = {alpha}). "
                    "The difference in means is statistically significant."
                )
            else:
                st.warning(
                    f"⚠️ **Fail to reject H₀** (p = {p_value:.4f} ≥ α = {alpha}). "
                    "No statistically significant difference detected."
                )
            st.caption(business_decision_message(p_value, alpha, "mean-metric"))

            st.markdown(
                "> **Plain-English interpretation:** "
                + result["interpretation"]
            )

            # Cohen's d interpretation guide
            d_abs = abs(result["cohens_d"])
            effect_label = (
                "negligible" if d_abs < 0.2 else
                "small" if d_abs < 0.5 else
                "medium" if d_abs < 0.8 else "large"
            )
            st.caption(
                f"Cohen's d = {result['cohens_d']:.3f} → **{effect_label} effect** "
                "(Cohen's convention: small=0.2, medium=0.5, large=0.8)"
            )

            # Power analysis
            with st.expander("🔋 Power analysis"):
                req_n = compute_required_n(
                    abs(result["cohens_d"]), alpha=alpha, power=DEFAULT_POWER, test_type="t"
                )
                st.write(
                    f"**Required N per arm** to detect d = {result['cohens_d']:.3f} "
                    f"with {DEFAULT_POWER:.0%} power at α={alpha}: **≈ {req_n:,}**"
                )
                st.caption(
                    "⚠️ Post-hoc power is informational only. "
                    "Plan sample size *before* running the experiment."
                )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Built by Andrey Loskutov · "
    "[GitHub](https://github.com/andreyloskutov) · "
    "Stack: Python · scipy · statsmodels · Streamlit"
)
