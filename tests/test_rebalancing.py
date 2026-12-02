import pandas as pd
import pytest

from src.portfolio import ASSET_CLASSES, allocation_drift


CURRENT = {
    "Global equities": 0.60,
    "High-quality bonds": 0.20,
    "Gold": 0.10,
    "Cash": 0.10,
}
TARGET = {
    "Global equities": 0.50,
    "High-quality bonds": 0.30,
    "Gold": 0.10,
    "Cash": 0.10,
}


def test_allocation_drift_reports_current_minus_target_in_asset_order():
    result = allocation_drift(CURRENT, TARGET)

    assert list(result.index) == ASSET_CLASSES
    assert result["Drift"].to_list() == pytest.approx([0.10, -0.10, 0, 0])
    assert result["Drift"].sum() == pytest.approx(0)


@pytest.mark.parametrize("bad_weights", [{}, {**CURRENT, "Cash": 0.2}])
def test_allocation_drift_validates_both_allocations(bad_weights):
    with pytest.raises(ValueError):
        allocation_drift(CURRENT, bad_weights)
