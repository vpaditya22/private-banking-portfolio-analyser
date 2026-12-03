import pandas as pd
import pytest

from src.portfolio import ASSET_CLASSES, allocation_drift, rebalance_trades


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


def test_rebalance_trades_calculates_dollar_buys_and_sells():
    result = rebalance_trades(CURRENT, TARGET, portfolio_value=1_000_000)

    assert result.loc["Global equities", "Trade amount"] == pytest.approx(-100_000)
    assert result.loc["Global equities", "Action"] == "Sell"
    assert result.loc["High-quality bonds", "Trade amount"] == pytest.approx(100_000)
    assert result.loc["High-quality bonds", "Action"] == "Buy"
    assert result["Trade amount"].sum() == pytest.approx(0)


def test_rebalance_trades_holds_allocations_within_drift_band():
    result = rebalance_trades(CURRENT, TARGET, 1_000_000, drift_threshold=0.11)

    assert (result["Trade amount"] == 0).all()
    assert (result["Action"] == "Hold").all()


@pytest.mark.parametrize("portfolio_value", [0, -1, float("nan"), float("inf"), True])
def test_rebalance_trades_rejects_invalid_portfolio_value(portfolio_value):
    with pytest.raises(ValueError, match="Portfolio value"):
        rebalance_trades(CURRENT, TARGET, portfolio_value)


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), True])
def test_rebalance_trades_rejects_invalid_drift_threshold(threshold):
    with pytest.raises(ValueError, match="Drift threshold"):
        rebalance_trades(CURRENT, TARGET, 1_000_000, drift_threshold=threshold)
