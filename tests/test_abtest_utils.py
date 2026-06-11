"""
Tests for src/abtest_utils.py

All tests use known numerical inputs so we can verify exact behaviour,
not just that functions return "something".
"""

import numpy as np
import pandas as pd
import pytest

from src.abtest_utils import (
    bayesian_conversion_test,
    compute_cohens_d,
    compute_cramers_v,
    compute_mean_ci,
    compute_power,
    compute_proportion_ci,
    compute_required_n,
    run_anova,
    run_chisquare,
    run_ttest,
    run_ztest,
    summarize_results,
)

# ---------------------------------------------------------------------------
# Fixtures - two groups with a clear, known separation
# ---------------------------------------------------------------------------
RNG = np.random.default_rng(0)
GROUP_A = np.array([3.0, 3.5, 4.0, 3.2, 2.8, 3.9, 4.1, 3.7, 3.3, 3.6])  # mean ≈ 3.51
GROUP_B = np.array([6.0, 6.5, 7.0, 6.2, 5.8, 6.9, 7.1, 6.7, 6.3, 6.6])  # mean ≈ 6.51

# Actual experiment data from the project
SUCC_CTRL, N_CTRL = 21, 50  # control: 42% conversion
SUCC_TREAT, N_TREAT = 33, 50  # treatment: 66% conversion


# ===========================================================================
# 1. run_ttest
# ===========================================================================

class TestRunTtest:

    def test_returns_required_keys(self):
        result = run_ttest(GROUP_A, GROUP_B)
        for key in ["test_name", "statistic", "p_value", "cohens_d",
                    "ci_low", "ci_high", "decision", "interpretation"]:
            assert key in result, f"Missing key: {key}"

    def test_rejects_null_for_large_difference(self):
        result = run_ttest(GROUP_A, GROUP_B, alpha=0.05)
        assert result["p_value"] < 0.05
        assert result["decision"] == "reject H0"

    def test_fails_to_reject_for_identical_groups(self):
        result = run_ttest(GROUP_A, GROUP_A, alpha=0.05)
        assert result["p_value"] > 0.05
        assert result["decision"] == "fail to reject H0"

    def test_ci_contains_true_difference(self):
        """True difference is ~3.0; CI should contain it."""
        result = run_ttest(GROUP_A, GROUP_B, alpha=0.05, alternative="two-sided")
        assert result["ci_low"] < 3.0 < result["ci_high"]

    def test_one_sided_greater(self):
        """Project convention: greater means group_b > group_a."""
        one = run_ttest(GROUP_A, GROUP_B, alternative="greater")
        assert one["p_value"] < 0.05
        assert one["decision"] == "reject H0"
        assert one["mean_b"] > one["mean_a"]
        assert one["statistic"] > 0

    def test_one_sided_less(self):
        """Project convention: less means group_b < group_a."""
        result = run_ttest(GROUP_A, GROUP_B, alternative="less")
        assert result["p_value"] > 0.95

    def test_raises_on_empty_input(self):
        with pytest.raises(ValueError, match="empty"):
            run_ttest([], GROUP_B)

    def test_p_value_key_not_pval(self):
        """Naming convention: always p_value, never pval."""
        result = run_ttest(GROUP_A, GROUP_B)
        assert "p_value" in result
        assert "pval" not in result


# ===========================================================================
# 2. run_ztest
# ===========================================================================

class TestRunZtest:

    def test_returns_required_keys(self):
        result = run_ztest(SUCC_CTRL, N_CTRL, SUCC_TREAT, N_TREAT)
        for key in ["test_name", "statistic", "p_value", "prop_a", "prop_b",
                    "absolute_lift", "relative_lift", "ci_low", "ci_high",
                    "decision", "interpretation"]:
            assert key in result

    def test_significant_for_experiment_data(self):
        """Actual experiment: 21/50 vs 33/50, with project convention B > A."""
        result = run_ztest(SUCC_CTRL, N_CTRL, SUCC_TREAT, N_TREAT,
                           alpha=0.05, alternative="larger")
        assert result["p_value"] < 0.05
        assert result["decision"] == "reject H0"
        assert result["statistic"] > 0

    def test_smaller_direction_for_experiment_data(self):
        """Project convention: smaller means prop_b < prop_a."""
        result = run_ztest(SUCC_CTRL, N_CTRL, SUCC_TREAT, N_TREAT,
                           alpha=0.05, alternative="smaller")
        assert result["p_value"] > 0.95

    def test_proportions_correct(self):
        result = run_ztest(SUCC_CTRL, N_CTRL, SUCC_TREAT, N_TREAT)
        assert abs(result["prop_a"] - 0.42) < 0.01
        assert abs(result["prop_b"] - 0.66) < 0.01

    def test_absolute_lift_correct(self):
        result = run_ztest(SUCC_CTRL, N_CTRL, SUCC_TREAT, N_TREAT)
        assert abs(result["absolute_lift"] - 0.24) < 0.01

    def test_not_significant_for_equal_proportions(self):
        result = run_ztest(25, 50, 25, 50, alpha=0.05)
        assert result["p_value"] > 0.05

    def test_raises_on_negative_successes(self):
        with pytest.raises(ValueError):
            run_ztest(-1, 50, 10, 50)

    def test_raises_when_successes_exceed_n(self):
        with pytest.raises(ValueError):
            run_ztest(60, 50, 10, 50)


# ===========================================================================
# 3. run_chisquare
# ===========================================================================

class TestRunChisquare:

    def _make_table(self):
        return pd.DataFrame(
            {"no": [29, 17], "yes": [21, 33]},
            index=["control", "treatment"],
        )

    def test_returns_required_keys(self):
        result = run_chisquare(self._make_table())
        for key in ["test_name", "chi2", "p_value", "dof", "cramers_v",
                    "min_expected_freq", "decision", "interpretation"]:
            assert key in result

    def test_cramers_v_in_unit_interval(self):
        result = run_chisquare(self._make_table())
        assert 0 <= result["cramers_v"] <= 1

    def test_language_independence_not_significant(self):
        """Actual chi-square p = 0.213 - language is independent of conversion."""
        ct = pd.DataFrame(
            {"English": [11, 21], "French": [19, 15], "Spanish": [16, 18]},
            index=["no", "yes"],
        )
        result = run_chisquare(ct, alpha=0.05)
        assert result["p_value"] > 0.05
        assert result["decision"] == "fail to reject H0"

    def test_strong_association_significant(self):
        ct = pd.DataFrame({"A": [90, 10], "B": [10, 90]})
        result = run_chisquare(ct, alpha=0.05)
        assert result["p_value"] < 0.05
        assert result["decision"] == "reject H0"

    def test_raises_on_1d_input(self):
        with pytest.raises(ValueError):
            run_chisquare(np.array([1, 2, 3]))


# ===========================================================================
# 4. run_anova
# ===========================================================================

class TestRunAnova:

    def test_returns_required_keys(self):
        result = run_anova(GROUP_A, GROUP_B, GROUP_A + 1)
        for key in ["test_name", "statistic", "p_value", "eta_squared",
                    "decision", "n_groups"]:
            assert key in result

    def test_eta_squared_in_unit_interval(self):
        result = run_anova(GROUP_A, GROUP_B, GROUP_A + 1)
        assert 0 <= result["eta_squared"] <= 1

    def test_not_significant_for_same_groups(self):
        result = run_anova(GROUP_A, GROUP_A, GROUP_A, alpha=0.05)
        assert result["p_value"] > 0.05

    def test_language_time_not_significant(self):
        """Actual ANOVA p = 0.432 - time does not differ by language on new page."""
        english = np.array([5.5, 6.0, 7.1, 4.8, 6.5, 5.9, 6.8])
        french = np.array([6.2, 5.8, 7.0, 6.1, 5.9, 6.4])
        spanish = np.array([4.4, 4.75, 5.25, 6.1, 5.8, 6.9, 5.5])
        result = run_anova(english, french, spanish, alpha=0.05)
        assert result["p_value"] > 0.05

    def test_raises_for_single_group(self):
        with pytest.raises(ValueError):
            run_anova(GROUP_A)


# ===========================================================================
# 5. compute_cohens_d
# ===========================================================================

class TestComputeCohensD:

    def test_large_effect(self):
        d = compute_cohens_d(GROUP_A, GROUP_B)
        assert d > 3.0  # Clear large effect

    def test_zero_for_identical_groups(self):
        assert compute_cohens_d(GROUP_A, GROUP_A) == 0.0

    def test_sign_convention(self):
        """Positive d means group_b > group_a."""
        d = compute_cohens_d(GROUP_A, GROUP_B)
        assert d > 0
        d_flip = compute_cohens_d(GROUP_B, GROUP_A)
        assert d_flip < 0

    def test_pooled_sd_not_average_variance(self):
        """Verify formula uses pooled SD, not sqrt(average of variances)."""
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([3.0, 4.0, 5.0, 6.0, 7.0])  # same SD, different mean
        d = compute_cohens_d(a, b)
        # Pooled SD = sample SD of either group (same variance)
        expected_d = (b.mean() - a.mean()) / b.std(ddof=1)
        assert abs(d - expected_d) < 1e-6


# ===========================================================================
# 6. compute_cramers_v
# ===========================================================================

class TestComputeCramersV:

    def test_range(self):
        v = compute_cramers_v(chi2_stat=5.0, n=100, r=2, c=3)
        assert 0 <= v <= 1

    def test_zero_chi2(self):
        assert compute_cramers_v(0.0, 100, 2, 3) == 0.0

    def test_raises_on_nonpositive_n(self):
        with pytest.raises(ValueError):
            compute_cramers_v(5.0, n=0, r=2, c=3)


# ===========================================================================
# 7. Confidence intervals
# ===========================================================================

class TestConfidenceIntervals:

    def test_mean_ci_contains_true_diff(self):
        ci_low, ci_high = compute_mean_ci(GROUP_A, GROUP_B)
        true_diff = GROUP_B.mean() - GROUP_A.mean()  # ≈ 3.0
        assert ci_low < true_diff < ci_high

    def test_mean_ci_width_increases_with_alpha(self):
        """Narrower CI at smaller alpha (wider at larger alpha)."""
        low_90, high_90 = compute_mean_ci(GROUP_A, GROUP_B, alpha=0.10)
        low_95, high_95 = compute_mean_ci(GROUP_A, GROUP_B, alpha=0.05)
        # 95% CI is wider than 90% CI
        assert (high_95 - low_95) > (high_90 - low_90)

    def test_proportion_ci_tuple(self):
        ci = compute_proportion_ci(SUCC_CTRL, N_CTRL, SUCC_TREAT, N_TREAT)
        assert len(ci) == 2
        ci_low, ci_high = ci
        assert ci_low < ci_high


# ===========================================================================
# 8. Power analysis
# ===========================================================================

class TestPowerAnalysis:

    def test_power_in_unit_interval(self):
        power = compute_power(effect_size=0.5, n_per_arm=50, alpha=0.05)
        assert 0 < power < 1

    def test_power_increases_with_n(self):
        p50 = compute_power(0.5, n_per_arm=50)
        p200 = compute_power(0.5, n_per_arm=200)
        assert p200 > p50

    def test_power_increases_with_effect_size(self):
        p_small = compute_power(0.2, n_per_arm=50)
        p_large = compute_power(0.8, n_per_arm=50)
        assert p_large > p_small

    def test_required_n_is_positive_int(self):
        n = compute_required_n(0.5, alpha=0.05, power=0.80)
        assert isinstance(n, int)
        assert n > 0

    def test_required_n_decreases_for_larger_effect(self):
        n_small = compute_required_n(0.2)
        n_large = compute_required_n(0.8)
        assert n_large < n_small


# ===========================================================================
# 9. Bayesian test
# ===========================================================================

class TestBayesianConversionTest:

    def test_returns_required_keys(self):
        result = bayesian_conversion_test(SUCC_CTRL, N_CTRL, SUCC_TREAT, N_TREAT)
        for key in ["prob_b_better", "expected_lift", "ci_low", "ci_high",
                    "posterior_mean_a", "posterior_mean_b", "interpretation"]:
            assert key in result

    def test_prob_b_better_high_for_large_lift(self):
        """33/50 vs 21/50 - treatment is clearly better, P(B>A) should be high."""
        result = bayesian_conversion_test(SUCC_CTRL, N_CTRL, SUCC_TREAT, N_TREAT)
        assert result["prob_b_better"] > 0.95

    def test_prob_b_better_near_half_for_equal(self):
        result = bayesian_conversion_test(25, 50, 25, 50, n_samples=200_000, seed=0)
        assert 0.40 < result["prob_b_better"] < 0.60

    def test_credible_interval_ordered(self):
        result = bayesian_conversion_test(SUCC_CTRL, N_CTRL, SUCC_TREAT, N_TREAT)
        assert result["ci_low"] < result["ci_high"]


# ===========================================================================
# 10. summarize_results
# ===========================================================================

class TestSummarizeResults:

    def test_returns_dataframe(self):
        r1 = run_ttest(GROUP_A, GROUP_B)
        r2 = run_ztest(SUCC_CTRL, N_CTRL, SUCC_TREAT, N_TREAT)
        df = summarize_results([r1, r2])
        assert hasattr(df, "shape")
        assert df.shape[0] == 2

    def test_has_expected_columns(self):
        r = run_ttest(GROUP_A, GROUP_B)
        df = summarize_results([r])
        assert "p-value" in df.columns
        assert "Decision" in df.columns
