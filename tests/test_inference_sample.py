"""
Sample statistical inference tests.
"""

import pandas as pd

from app.app_utils import business_decision_message, is_binary_metric, to_binary
from src.abtest_utils import run_ztest


def test_valid_sample_conversion_inference_generates_result():
    sample = pd.DataFrame(
        {
            "group": ["control"] * 5 + ["treatment"] * 5,
            "converted": ["no", "yes", "no", "no", "yes", "yes", "yes", "yes", "no", "yes"],
        }
    )

    assert is_binary_metric(sample["converted"])

    control = to_binary(sample.loc[sample["group"] == "control", "converted"])
    treatment = to_binary(sample.loc[sample["group"] == "treatment", "converted"])

    result = run_ztest(
        successes_a=int(control.sum()),
        n_a=len(control),
        successes_b=int(treatment.sum()),
        n_b=len(treatment),
        alternative="two-sided",
    )

    assert isinstance(result, dict)
    assert result["test_name"] == "Two-proportion z-test"
    assert isinstance(result["p_value"], float)
    assert {"prop_a", "prop_b", "absolute_lift", "decision"}.issubset(result)

    message = business_decision_message(result["p_value"], 0.05, "conversion-rate")
    assert isinstance(message, str)
    assert "conversion-rate" in message
