"""
abtest_utils.py
---------------
Reusable statistical functions for A/B test analysis.

All functions return a dict with consistent keys so they can be tabulated,
logged, or passed directly to summarize_results().

Naming convention (strictly enforced):
- p_value  - always this key in returned dicts (never pval, never p)
- ci_low / ci_high - lower and upper confidence interval bounds
- decision - 'reject H0' or 'fail to reject H0'
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats
from scipy.stats import beta as beta_dist
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportions_ztest,
)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_array(arr, name: str) -> np.ndarray:
    """Convert to numpy array and raise ValueError if empty or all-NaN."""
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        raise ValueError(f"'{name}' is empty or contains only NaN values.")
    return arr


def _decision(p_value: float, alpha: float) -> str:
    return "reject H0" if p_value < alpha else "fail to reject H0"


def _scipy_ttest_alternative(
    alternative: Literal["two-sided", "greater", "less"],
) -> Literal["two-sided", "greater", "less"]:
    """
    Map this project's B-vs-A alternative to scipy's A-vs-B convention.

    Public API convention:
    - greater: group_b mean > group_a mean
    - less: group_b mean < group_a mean

    scipy.stats.ttest_ind convention:
    - greater: group_a mean > group_b mean
    - less: group_a mean < group_b mean
    """
    return {"greater": "less", "less": "greater"}.get(alternative, alternative)


def _proportion_ztest_alternative(
    alternative: Literal["two-sided", "larger", "smaller"],
) -> Literal["two-sided", "larger", "smaller"]:
    """
    Map this project's B-vs-A alternative to statsmodels' A-vs-B convention.

    Public API convention:
    - larger: prop_b > prop_a
    - smaller: prop_b < prop_a

    statsmodels.proportions_ztest convention for count[0], count[1]:
    - larger: prop_a > prop_b
    - smaller: prop_a < prop_b
    """
    return {"larger": "smaller", "smaller": "larger"}.get(alternative, alternative)


# ---------------------------------------------------------------------------
# 1. Two-sample t-test (Welch)
# ---------------------------------------------------------------------------

def run_ttest(
    group_a: ArrayLike,
    group_b: ArrayLike,
    alpha: float = 0.05,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
) -> dict:
    """
    Run Welch's independent two-sample t-test.

    Parameters
    ----------
    group_a : array-like
        Observations for group A (control). NaNs are dropped.
    group_b : array-like
        Observations for group B (treatment). NaNs are dropped.
    alpha : float, optional
        Significance level. Default 0.05.
    alternative : {'two-sided', 'greater', 'less'}, optional
        Direction of the alternative hypothesis using the project convention:
        'greater' means group_b mean > group_a mean and 'less' means group_b
        mean < group_a mean. Default 'two-sided'.

    Returns
    -------
    dict
        Keys: test_name, n_a, n_b, mean_a, mean_b, statistic, p_value,
              cohens_d, ci_low, ci_high, decision, interpretation
    """
    a = _validate_array(group_a, "group_a")
    b = _validate_array(group_b, "group_b")

    scipy_alternative = _scipy_ttest_alternative(alternative)
    raw_stat, p_value = stats.ttest_ind(a, b, equal_var=False, alternative=scipy_alternative)
    stat = -raw_stat  # Public API reports the statistic in the project convention: B - A.
    d = compute_cohens_d(a, b)
    ci_low, ci_high = compute_mean_ci(a, b, alpha=alpha)
    dec = _decision(p_value, alpha)

    diff = b.mean() - a.mean()
    direction = "higher" if diff > 0 else "lower"
    interp = (
        f"Group B mean ({b.mean():.3f}) is {direction} than Group A mean ({a.mean():.3f}) "
        f"by {abs(diff):.3f} units (Cohen's d = {d:.3f}). "
        f"Two-sided 95% CI for difference: [{ci_low:.3f}, {ci_high:.3f}]. "
        f"Decision: {dec} at α={alpha}."
    )

    return {
        "test_name": "Welch two-sample t-test",
        "n_a": len(a),
        "n_b": len(b),
        "mean_a": round(a.mean(), 4),
        "mean_b": round(b.mean(), 4),
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_value), 6),
        "cohens_d": round(float(d), 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "decision": dec,
        "interpretation": interp,
    }


# ---------------------------------------------------------------------------
# 2. Two-proportion Z-test
# ---------------------------------------------------------------------------

def run_ztest(
    successes_a: int,
    n_a: int,
    successes_b: int,
    n_b: int,
    alpha: float = 0.05,
    alternative: Literal["two-sided", "larger", "smaller"] = "larger",
) -> dict:
    """
    Run a two-proportion z-test.

    Parameters
    ----------
    successes_a : int
        Number of successes in group A (control).
    n_a : int
        Total observations in group A.
    successes_b : int
        Number of successes in group B (treatment).
    n_b : int
        Total observations in group B.
    alpha : float, optional
        Significance level. Default 0.05.
    alternative : {'two-sided', 'larger', 'smaller'}, optional
        Direction of the alternative hypothesis using the project convention:
        'larger' means prop_b > prop_a and 'smaller' means prop_b < prop_a.
        Default 'larger'.

    Returns
    -------
    dict
        Keys: test_name, prop_a, prop_b, absolute_lift, relative_lift,
              statistic, p_value, ci_low, ci_high, decision, interpretation
    """
    for val, name in [(successes_a, "successes_a"), (n_a, "n_a"),
                      (successes_b, "successes_b"), (n_b, "n_b")]:
        if not isinstance(val, (int, np.integer)) or val < 0:
            raise ValueError(f"'{name}' must be a non-negative integer, got {val}.")
    if successes_a > n_a:
        raise ValueError("successes_a cannot exceed n_a.")
    if successes_b > n_b:
        raise ValueError("successes_b cannot exceed n_b.")

    counts = np.array([successes_a, successes_b])
    nobs = np.array([n_a, n_b])
    ztest_alternative = _proportion_ztest_alternative(alternative)
    raw_stat, p_value = proportions_ztest(counts, nobs, alternative=ztest_alternative)
    stat = -raw_stat  # Public API reports the statistic in the project convention: B - A.

    prop_a = successes_a / n_a
    prop_b = successes_b / n_b
    absolute_lift = prop_b - prop_a
    relative_lift = (absolute_lift / prop_a) if prop_a > 0 else float("nan")

    ci_low, ci_high = compute_proportion_ci(successes_a, n_a, successes_b, n_b, alpha=alpha)
    dec = _decision(p_value, alpha)

    interp = (
        f"Control conversion: {prop_a:.1%} ({successes_a}/{n_a}). "
        f"Treatment conversion: {prop_b:.1%} ({successes_b}/{n_b}). "
        f"Absolute lift: {absolute_lift:+.1%}, relative lift: {relative_lift:+.1%}. "
        f"Two-sided 95% CI for difference: [{ci_low:.4f}, {ci_high:.4f}]. "
        f"Decision: {dec} at α={alpha}."
    )

    return {
        "test_name": "Two-proportion z-test",
        "prop_a": round(prop_a, 4),
        "prop_b": round(prop_b, 4),
        "absolute_lift": round(absolute_lift, 4),
        "relative_lift": round(relative_lift, 4),
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_value), 6),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "decision": dec,
        "interpretation": interp,
    }


# ---------------------------------------------------------------------------
# 3. Chi-square test of independence
# ---------------------------------------------------------------------------

def run_chisquare(
    contingency_table: "pd.DataFrame | np.ndarray",
    alpha: float = 0.05,
) -> dict:
    """
    Run Pearson's chi-square test of independence.

    Parameters
    ----------
    contingency_table : pd.DataFrame or np.ndarray
        2-D contingency table (rows = one variable, columns = another).
    alpha : float, optional
        Significance level. Default 0.05.

    Returns
    -------
    dict
        Keys: test_name, chi2, p_value, dof, cramers_v,
              min_expected_freq, decision, interpretation
    """
    if isinstance(contingency_table, pd.DataFrame):
        table = contingency_table.values.astype(float)
    else:
        table = np.asarray(contingency_table, dtype=float)

    if table.ndim != 2:
        raise ValueError("contingency_table must be 2-dimensional.")
    if (table < 0).any():
        raise ValueError("contingency_table must not contain negative values.")

    chi2, p_value, dof, expected = stats.chi2_contingency(table)
    min_expected = expected.min()

    if min_expected < 5:
        warnings.warn(
            f"Minimum expected cell frequency is {min_expected:.2f} (< 5). "
            "Chi-square approximation may be unreliable. Consider Fisher's exact test.",
            UserWarning,
            stacklevel=2,
        )

    n = table.sum()
    r, c = table.shape
    v = compute_cramers_v(chi2, n, r, c)
    dec = _decision(p_value, alpha)

    interp = (
        f"χ²({dof}) = {chi2:.4f}, p = {p_value:.4f}. "
        f"Cramér's V = {v:.4f} (effect size). "
        f"Minimum expected cell frequency = {min_expected:.2f}. "
        f"Decision: {dec} at α={alpha}."
    )

    return {
        "test_name": "Pearson chi-square test of independence",
        "chi2": round(float(chi2), 4),
        "p_value": round(float(p_value), 6),
        "dof": int(dof),
        "cramers_v": round(float(v), 4),
        "min_expected_freq": round(float(min_expected), 4),
        "decision": dec,
        "interpretation": interp,
    }


# ---------------------------------------------------------------------------
# 4. One-way ANOVA
# ---------------------------------------------------------------------------

def run_anova(*groups: ArrayLike, alpha: float = 0.05) -> dict:
    """
    Run one-way ANOVA (Fisher's F-test).

    Parameters
    ----------
    *groups : array-like
        Two or more groups of observations. NaNs are dropped per group.
    alpha : float, optional
        Significance level. Default 0.05.

    Returns
    -------
    dict
        Keys: test_name, n_groups, group_means, statistic, p_value,
              eta_squared, decision, interpretation
    """
    if len(groups) < 2:
        raise ValueError("At least 2 groups are required for ANOVA.")

    cleaned = [_validate_array(g, f"group_{i}") for i, g in enumerate(groups)]
    f_stat, p_value = stats.f_oneway(*cleaned)

    n_total = sum(len(g) for g in cleaned)
    k = len(cleaned)
    # Between-group degrees of freedom
    df_between = k - 1
    df_within = n_total - k
    eta_sq = compute_eta_squared(f_stat, df_between, df_within)

    means = [round(g.mean(), 4) for g in cleaned]
    dec = _decision(p_value, alpha)

    interp = (
        f"One-way ANOVA: F({df_between}, {df_within}) = {f_stat:.4f}, p = {p_value:.4f}. "
        f"η² = {eta_sq:.4f}. Group means: {means}. "
        f"Decision: {dec} at α={alpha}."
    )

    return {
        "test_name": "One-way ANOVA",
        "n_groups": k,
        "group_means": means,
        "statistic": round(float(f_stat), 4),
        "p_value": round(float(p_value), 6),
        "eta_squared": round(float(eta_sq), 4),
        "decision": dec,
        "interpretation": interp,
    }


# ---------------------------------------------------------------------------
# 5. Effect sizes
# ---------------------------------------------------------------------------

def compute_cohens_d(group_a: ArrayLike, group_b: ArrayLike) -> float:
    """
    Compute Cohen's d using pooled standard deviation (Hedges' formula).

    Parameters
    ----------
    group_a, group_b : array-like
        Observations for each group. NaNs are dropped.

    Returns
    -------
    float
        Cohen's d. Positive means group_b > group_a.
    """
    a = _validate_array(group_a, "group_a")
    b = _validate_array(group_b, "group_b")

    n_a, n_b = len(a), len(b)
    pooled_var = (
        (n_a - 1) * a.var(ddof=1) + (n_b - 1) * b.var(ddof=1)
    ) / (n_a + n_b - 2)
    pooled_sd = np.sqrt(pooled_var)

    if pooled_sd == 0:
        return 0.0
    return float((b.mean() - a.mean()) / pooled_sd)


def compute_cramers_v(chi2_stat: float, n: int, r: int, c: int) -> float:
    """
    Compute Cramér's V effect size for chi-square tests.

    Parameters
    ----------
    chi2_stat : float
        Chi-square test statistic.
    n : int
        Total number of observations.
    r : int
        Number of rows in the contingency table.
    c : int
        Number of columns in the contingency table.

    Returns
    -------
    float
        Cramér's V in [0, 1]. 0 = no association, 1 = perfect association.
    """
    if n <= 0:
        raise ValueError("n must be positive.")
    if min(r, c) < 2:
        raise ValueError("Both r and c must be at least 2.")
    return float(np.sqrt(chi2_stat / (n * (min(r, c) - 1))))


def compute_eta_squared(f_stat: float, df_between: int, df_within: int) -> float:
    """
    Compute eta-squared (η²) for one-way ANOVA.

    Parameters
    ----------
    f_stat : float
        F-test statistic.
    df_between : int
        Degrees of freedom between groups (k - 1).
    df_within : int
        Degrees of freedom within groups (N - k).

    Returns
    -------
    float
        η² in [0, 1].
    """
    ss_between = f_stat * df_between
    ss_total = ss_between + df_within
    if ss_total == 0:
        return 0.0
    return float(ss_between / ss_total)


# ---------------------------------------------------------------------------
# 6. Confidence intervals
# ---------------------------------------------------------------------------

def compute_mean_ci(
    group_a: ArrayLike,
    group_b: ArrayLike,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """
    Compute Welch–Satterthwaite confidence interval for the difference in means
    (group_b mean − group_a mean).

    Parameters
    ----------
    group_a, group_b : array-like
        Observations. NaNs are dropped.
    alpha : float
        Significance level. Default 0.05.

    Returns
    -------
    tuple of float
        (ci_low, ci_high)
    """
    a = _validate_array(group_a, "group_a")
    b = _validate_array(group_b, "group_b")

    diff = b.mean() - a.mean()
    se_a = a.var(ddof=1) / len(a)
    se_b = b.var(ddof=1) / len(b)
    se = np.sqrt(se_a + se_b)

    # Welch–Satterthwaite degrees of freedom
    df = (se_a + se_b) ** 2 / (
        se_a ** 2 / (len(a) - 1) + se_b ** 2 / (len(b) - 1)
    )

    t_crit = stats.t.ppf(1 - alpha / 2, df)
    return float(diff - t_crit * se), float(diff + t_crit * se)


def compute_proportion_ci(
    successes_a: int,
    n_a: int,
    successes_b: int,
    n_b: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """
    Compute Wilson score confidence interval for the difference in proportions
    (prop_b − prop_a).

    Parameters
    ----------
    successes_a : int
    n_a : int
    successes_b : int
    n_b : int
    alpha : float
        Significance level. Default 0.05.

    Returns
    -------
    tuple of float
        (ci_low, ci_high)
    """
    ci = confint_proportions_2indep(
        successes_b, n_b, successes_a, n_a,
        method="newcomb",
        alpha=alpha,
    )
    return float(ci[0]), float(ci[1])


# ---------------------------------------------------------------------------
# 7. Assumption checks
# ---------------------------------------------------------------------------

def check_normality(
    series: ArrayLike,
    label: str = "",
    alpha: float = 0.05,
) -> dict:
    """
    Run Shapiro-Wilk normality test.

    Parameters
    ----------
    series : array-like
        Observations to test. NaNs are dropped.
    label : str
        Human-readable label for reporting.
    alpha : float
        Significance level. Default 0.05.

    Returns
    -------
    dict
        Keys: label, n, statistic, p_value, normal, note
    """
    arr = _validate_array(series, label or "series")
    if len(arr) > 5000:
        warnings.warn(
            "Shapiro-Wilk is not recommended for n > 5000. "
            "Consider Kolmogorov-Smirnov or D'Agostino-Pearson instead.",
            UserWarning,
            stacklevel=2,
        )

    stat, p_value = stats.shapiro(arr)
    is_normal = p_value >= alpha

    note = (
        "Cannot reject normality." if is_normal
        else "Evidence against normality - consider robustness of test or non-parametric alternative."
    )
    if len(arr) >= 30:
        note += " (n ≥ 30: CLT applies, t-test is robust to non-normality.)"

    return {
        "label": label,
        "n": len(arr),
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_value), 6),
        "normal": bool(is_normal),
        "note": note,
    }


def check_variance_equality(*groups: ArrayLike, alpha: float = 0.05) -> dict:
    """
    Run Levene's test for equality of variances across groups.

    Parameters
    ----------
    *groups : array-like
        Two or more groups. NaNs are dropped.
    alpha : float
        Significance level. Default 0.05.

    Returns
    -------
    dict
        Keys: test_name, statistic, p_value, equal_variances, note
    """
    if len(groups) < 2:
        raise ValueError("At least 2 groups required.")
    cleaned = [_validate_array(g, f"group_{i}") for i, g in enumerate(groups)]
    stat, p_value = stats.levene(*cleaned)
    equal = p_value >= alpha

    return {
        "test_name": "Levene's test",
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_value), 6),
        "equal_variances": bool(equal),
        "note": (
            "Variances are not significantly different - equal_var=True is acceptable."
            if equal else
            "Variances differ significantly - use Welch's t-test (equal_var=False)."
        ),
    }


# ---------------------------------------------------------------------------
# 8. Power analysis
# ---------------------------------------------------------------------------

def compute_power(
    effect_size: float,
    n_per_arm: int,
    alpha: float = 0.05,
    test_type: Literal["t", "z"] = "t",
) -> float:
    """
    Compute statistical power for a two-sample test.

    Parameters
    ----------
    effect_size : float
        Cohen's d (for t-test) or h (for z-test).
    n_per_arm : int
        Sample size per arm.
    alpha : float
        Significance level. Default 0.05.
    test_type : {'t', 'z'}
        'z' uses NormalIndPower; 't' uses TTestIndPower. Default 't'.

    Returns
    -------
    float
        Power in [0, 1].
    """
    if effect_size == 0:
        return float(alpha)
    if test_type == "z":
        analysis = NormalIndPower()
    else:
        analysis = TTestIndPower()
    return float(analysis.solve_power(
        effect_size=abs(effect_size),
        nobs1=n_per_arm,
        alpha=alpha,
        ratio=1.0,
        alternative="two-sided",
    ))


def compute_required_n(
    effect_size: float,
    alpha: float = 0.05,
    power: float = 0.80,
    test_type: Literal["t", "z"] = "t",
) -> int:
    """
    Compute required sample size per arm to achieve a target power.

    Parameters
    ----------
    effect_size : float
        Expected Cohen's d (t-test) or Cohen's h (z-test).
    alpha : float
        Significance level. Default 0.05.
    power : float
        Desired power. Default 0.80.
    test_type : {'t', 'z'}
        Default 't'.

    Returns
    -------
    int
        Required n per arm (rounded up).
    """
    if test_type == "z":
        analysis = NormalIndPower()
    else:
        analysis = TTestIndPower()
    n = analysis.solve_power(
        effect_size=abs(effect_size), alpha=alpha, power=power, ratio=1.0
    )
    return int(np.ceil(n))


# ---------------------------------------------------------------------------
# 9. Bayesian A/B test (Beta-Binomial conjugate)
# ---------------------------------------------------------------------------

def bayesian_conversion_test(
    successes_a: int,
    n_a: int,
    successes_b: int,
    n_b: int,
    n_samples: int = 100_000,
    alpha_prior: float = 1.0,
    beta_prior: float = 1.0,
    credible_interval: float = 0.95,
    seed: int = 42,
) -> dict:
    """
    Bayesian A/B test for binary conversion using Beta-Binomial conjugate model.

    Prior: Beta(alpha_prior, beta_prior). Default is Beta(1,1) = uniform.

    Parameters
    ----------
    successes_a : int
        Conversions in group A (control).
    n_a : int
        Total users in group A.
    successes_b : int
        Conversions in group B (treatment).
    n_b : int
        Total users in group B.
    n_samples : int
        Monte Carlo sample size. Default 100,000.
    alpha_prior, beta_prior : float
        Beta distribution prior parameters. Default 1.0 each (uniform).
    credible_interval : float
        Width of the credible interval, e.g. 0.95. Default 0.95.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Keys: prob_b_better, expected_lift, ci_low, ci_high,
              posterior_mean_a, posterior_mean_b, interpretation
    """
    rng = np.random.default_rng(seed)

    post_alpha_a = alpha_prior + successes_a
    post_beta_a = beta_prior + (n_a - successes_a)
    post_alpha_b = alpha_prior + successes_b
    post_beta_b = beta_prior + (n_b - successes_b)

    samples_a = beta_dist.rvs(post_alpha_a, post_beta_a, size=n_samples, random_state=rng)
    samples_b = beta_dist.rvs(post_alpha_b, post_beta_b, size=n_samples, random_state=rng)

    prob_b_better = float((samples_b > samples_a).mean())
    lift_samples = samples_b - samples_a
    expected_lift = float(lift_samples.mean())

    tail = (1 - credible_interval) / 2
    ci_low = float(np.percentile(lift_samples, 100 * tail))
    ci_high = float(np.percentile(lift_samples, 100 * (1 - tail)))

    post_mean_a = post_alpha_a / (post_alpha_a + post_beta_a)
    post_mean_b = post_alpha_b / (post_alpha_b + post_beta_b)

    interp = (
        f"P(B > A) = {prob_b_better:.3f}. "
        f"Expected lift: {expected_lift:+.3f} ({100*credible_interval:.0f}% CrI: "
        f"[{ci_low:.3f}, {ci_high:.3f}]). "
        f"Posterior means - A: {post_mean_a:.3f}, B: {post_mean_b:.3f}."
    )

    return {
        "prob_b_better": round(prob_b_better, 4),
        "expected_lift": round(expected_lift, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "posterior_mean_a": round(post_mean_a, 4),
        "posterior_mean_b": round(post_mean_b, 4),
        "interpretation": interp,
    }


# ---------------------------------------------------------------------------
# 10. Results summary
# ---------------------------------------------------------------------------

def summarize_results(results_list: list[dict]) -> pd.DataFrame:
    """
    Build a formatted summary DataFrame from a list of test result dicts.

    Parameters
    ----------
    results_list : list of dict
        Each dict is the output of run_ttest, run_ztest, run_chisquare, or run_anova.

    Returns
    -------
    pd.DataFrame
        One row per test with columns: test_name, statistic, p_value, effect_size,
        ci, decision.
    """
    rows = []
    for r in results_list:
        effect_col = (
            r.get("cohens_d") or r.get("cramers_v") or
            r.get("eta_squared") or r.get("absolute_lift")
        )
        ci_col = (
            f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
            if "ci_low" in r else "-"
        )
        rows.append({
            "Test": r.get("test_name", ""),
            "Statistic": r.get("statistic", ""),
            "p-value": r.get("p_value", ""),
            "Effect size": effect_col,
            "95% CI": ci_col,
            "Decision": r.get("decision", ""),
        })
    return pd.DataFrame(rows)
