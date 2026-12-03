"""Statistical checks with known answers and dependent labels."""
import pytest

from pairforge.benchmark import (
    confusion,
    grouped_precision_interval,
    random_tail,
    wilson95,
)


def test_audit_statistics():
    lower, upper = wilson95(26, 40)
    assert (lower, upper) == pytest.approx((0.4950588, 0.7786547))
    assert random_tail(17, 20, 32, 64) == pytest.approx(0.000155514839)
    assert confusion([("bad", 0.2, True), ("good", 0.5, False)], 0.30)["f1"] == 1.0


def test_precision_resamples_whole_image_groups():
    groups = [[("bad-1", 0.2, True), ("good-1", 0.15, False)],
              [("bad-2", 0.1, True), ("good-2", 0.19, False)]]
    result = grouped_precision_interval(groups, 0.25, seed=42, trials=100)
    assert result == {"estimate_interval": [0.5, 0.5], "valid_resamples": 100, "resamples": 100}
    zero = grouped_precision_interval(groups, 0.05, seed=42, trials=100)
    assert zero["estimate_interval"] is None
