import numpy as np
import pandas as pd
import pytest

from src.portfolio import (
    ASSET_CLASSES,
    allocation_concentration_metrics,
    annual_return_summary,
    asset_tail_risk_summary,
    asset_drawdown_summary,
    asset_downside_risk_summary,
    asset_return_correlation_matrix,
    benchmark_relative_metrics,
    rolling_benchmark_metrics,
    rolling_sharpe_ratio,
    apply_one_period_shock,
    compare_stress_scenarios,
    drawdown_episode_summary,
    diversification_ratio,
    max_drawdown,
    max_drawdown_duration,
    historical_tail_risk,
    performance_metrics,
    portfolio_returns,
    portfolio_contributions,
    portfolio_wealth_path,
    rolling_risk_metrics,
    synthetic_monthly_returns,
    stress_path_analysis,
    tail_risk_sensitivity,
    validate_weights,
)

VALID = {
    "Global equities": 0.50,
    "High-quality bonds": 0.30,
    "Gold": 0.10,
    "Cash": 0.10,
}


def test_valid_weights():
    validate_weights(VALID)


def test_allocation_concentration_metrics_for_equal_weights():
    equal_weights = {asset: 0.25 for asset in ASSET_CLASSES}

    metrics = allocation_concentration_metrics(equal_weights)

    assert metrics["Herfindahl-Hirschman index"] == pytest.approx(0.25)
    assert metrics["Effective number of asset classes"] == pytest.approx(4.0)
    assert metrics["Largest asset class"] == "Global equities"
    assert metrics["Largest allocation"] == pytest.approx(0.25)


def test_allocation_concentration_metrics_for_unequal_weights():
    metrics = allocation_concentration_metrics(VALID)

    assert metrics["Herfindahl-Hirschman index"] == pytest.approx(0.36)
    assert metrics["Effective number of asset classes"] == pytest.approx(1 / 0.36)
    assert metrics["Largest asset class"] == "Global equities"
    assert metrics["Largest allocation"] == pytest.approx(0.50)


def test_allocation_concentration_metrics_reject_invalid_weights():
    invalid_weights = dict(VALID)
    invalid_weights["Cash"] = 0.05

    with pytest.raises(ValueError, match="sum to 100%"):
        allocation_concentration_metrics(invalid_weights)



def test_asset_return_correlation_matrix_is_symmetric_and_uses_asset_order():
    returns = pd.DataFrame({
        "Cash": [0.015, 0.025, 0.020, 0.030],
        "Gold": [0.020, 0.040, 0.060, 0.080],
        "Global equities": [0.010, 0.020, 0.030, 0.040],
        "High-quality bonds": [0.040, 0.030, 0.020, 0.010],
    })

    correlation = asset_return_correlation_matrix(returns)

    assert list(correlation.index) == ASSET_CLASSES
    assert list(correlation.columns) == ASSET_CLASSES
    pd.testing.assert_frame_equal(correlation, correlation.T)
    assert correlation.to_numpy().diagonal() == pytest.approx([1.0] * len(ASSET_CLASSES))
    assert correlation.loc["Global equities", "High-quality bonds"] == pytest.approx(-1.0)
    assert correlation.loc["Global equities", "Gold"] == pytest.approx(1.0)


def test_asset_return_correlation_matrix_rejects_missing_columns():
    returns = pd.DataFrame({"Global equities": [0.01, 0.02]})

    with pytest.raises(ValueError, match="Missing asset return columns"):
        asset_return_correlation_matrix(returns)


def test_asset_return_correlation_matrix_rejects_duplicate_asset_columns():
    returns = pd.DataFrame(
        [[0.01, 0.02, 0.03, 0.04, 0.05], [0.02, 0.03, 0.04, 0.05, 0.06]],
        columns=[
            "Global equities",
            "Global equities",
            "High-quality bonds",
            "Gold",
            "Cash",
        ],
    )

    with pytest.raises(ValueError, match="Duplicate asset return columns"):
        asset_return_correlation_matrix(returns)


def test_asset_return_correlation_matrix_requires_two_observations():
    returns = pd.DataFrame({asset: [0.01] for asset in ASSET_CLASSES})

    with pytest.raises(ValueError, match="At least two return observations"):
        asset_return_correlation_matrix(returns)


def test_asset_return_correlation_matrix_rejects_zero_variance_assets():
    returns = pd.DataFrame({asset: [0.01, 0.02, 0.03] for asset in ASSET_CLASSES})
    returns["Cash"] = 0.01

    with pytest.raises(ValueError, match="zero-variance asset classes: Cash"):
        asset_return_correlation_matrix(returns)


@pytest.mark.parametrize("bad_return", [float("nan"), float("inf"), -1.0])
def test_asset_return_correlation_matrix_rejects_invalid_returns(bad_return):
    returns = pd.DataFrame({asset: [0.01, 0.02, 0.03] for asset in ASSET_CLASSES})
    returns.loc[1, "Gold"] = bad_return

    with pytest.raises(ValueError, match="Periodic returns"):
        asset_return_correlation_matrix(returns)

def test_weights_must_sum_to_one():
    bad = dict(VALID)
    bad["Cash"] = 0.05
    with pytest.raises(ValueError):
        validate_weights(bad)


def test_negative_weights_rejected():
    bad = dict(VALID)
    bad["Gold"] = -0.1
    bad["Global equities"] = 0.7
    with pytest.raises(ValueError):
        validate_weights(bad)


def test_weights_reject_nan():
    bad = dict(VALID)
    bad["Gold"] = float("nan")
    with pytest.raises(ValueError):
        validate_weights(bad)


def test_weights_require_exact_asset_classes():
    with pytest.raises(ValueError):
        validate_weights({"Global equities": 1.0})


def test_synthetic_data_is_reproducible():
    pd.testing.assert_frame_equal(synthetic_monthly_returns(), synthetic_monthly_returns())


def test_synthetic_data_has_requested_length():
    assert len(synthetic_monthly_returns(months=24)) == 24


def test_synthetic_data_requires_at_least_two_months():
    with pytest.raises(ValueError):
        synthetic_monthly_returns(months=1)


def test_portfolio_returns_are_weighted_sum():
    df = pd.DataFrame({a: [0.10, 0.0] for a in ASSET_CLASSES})
    result = portfolio_returns(df, VALID)
    assert list(result.round(8)) == [0.10, 0.0]


def test_missing_asset_return_column_rejected():
    df = pd.DataFrame({"Global equities": [0.01]})
    with pytest.raises(ValueError):
        portfolio_returns(df, VALID)


@pytest.mark.parametrize("calculate", [portfolio_returns, portfolio_contributions])
def test_portfolio_calculations_require_dataframe_asset_returns(calculate):
    with pytest.raises(ValueError, match="pandas DataFrame"):
        calculate([[0.01, 0.02]], VALID)


def test_max_drawdown_negative_after_loss():
    returns = pd.Series([0.10, -0.20, 0.05])
    assert max_drawdown(returns) < 0


def test_max_drawdown_duration_counts_periods_until_recovery():
    assert max_drawdown_duration(pd.Series([0.10, -0.20, 0.05, 0.10])) == 3
    assert max_drawdown_duration(pd.Series([-0.10, 0.20])) == 1


def test_max_drawdown_duration_treats_near_exact_recovery_as_recovered():
    assert max_drawdown_duration(pd.Series([-0.10, 1 / 9])) == 1


def test_drawdown_episode_summary_reports_trough_recovery_and_duration():
    dates = pd.date_range("2026-01-31", periods=4, freq="ME")
    returns = pd.Series([0.10, -0.20, 0.15, 0.10], index=dates)

    result = drawdown_episode_summary(returns)

    assert len(result) == 1
    assert result.loc[0, "Peak date"] == dates[0]
    assert result.loc[0, "Trough date"] == dates[1]
    assert result.loc[0, "Recovery date"] == dates[3]
    assert result.loc[0, "Maximum drawdown"] == pytest.approx(-0.20)
    assert result.loc[0, "Underwater periods"] == 2
    assert result.loc[0, "Recovered"]


def test_drawdown_episode_summary_marks_unrecovered_initial_loss():
    dates = pd.date_range("2026-01-31", periods=2, freq="ME")

    result = drawdown_episode_summary(pd.Series([-0.10, 0.05], index=dates))

    assert pd.isna(result.loc[0, "Peak date"])
    assert pd.isna(result.loc[0, "Recovery date"])
    assert result.loc[0, "Underwater periods"] == 2
    assert not result.loc[0, "Recovered"]


def test_drawdown_episode_summary_returns_empty_when_no_drawdown_occurs():
    dates = pd.date_range("2026-01-31", periods=3, freq="ME")

    result = drawdown_episode_summary(pd.Series([0.01, 0.02, 0.03], index=dates))

    assert result.empty
    assert "Maximum drawdown" in result.columns


def test_drawdown_episode_summary_requires_ordered_datetime_index():
    dates = pd.to_datetime(["2026-02-28", "2026-01-31"])

    with pytest.raises(ValueError, match="unique, and in increasing order"):
        drawdown_episode_summary(pd.Series([-0.10, 0.05], index=dates))


def test_max_drawdown_duration_rejects_empty_returns():
    with pytest.raises(ValueError, match="At least one return observation"):
        max_drawdown_duration(pd.Series(dtype=float))


@pytest.mark.parametrize("returns", [[0.01, 0.02], pd.Series(["not-a-return"])])
def test_return_metrics_reject_unsupported_or_non_numeric_inputs(returns):
    with pytest.raises(ValueError, match="Periodic returns"):
        max_drawdown(returns)


@pytest.mark.parametrize(
    ("periodic_returns", "expected"),
    [
        ([-0.10, 0.05], -0.10),
        ([-0.10, 0.20], -0.10),
        ([0.10, -0.20], -0.20),
        ([0.05, 0.03], 0.0),
    ],
)
def test_max_drawdown_uses_initial_capital_as_high_water_mark(periodic_returns, expected):
    assert max_drawdown(pd.Series(periodic_returns)) == pytest.approx(expected)


def test_max_drawdown_remains_stable_when_compounded_wealth_overflows():
    returns = pd.Series([1e308, 1e308, -0.50])
    assert max_drawdown(returns) == pytest.approx(-0.50)


def test_rolling_risk_metrics_preserve_index_and_wait_for_full_window():
    index = pd.date_range("2025-01-31", periods=3, freq="ME")
    returns = pd.Series([0.10, -0.20, 0.05], index=index)

    result = rolling_risk_metrics(returns, window=2)

    assert result.index.equals(index)
    assert list(result.columns) == [
        "Rolling annualized volatility",
        "Rolling maximum drawdown",
        "Rolling maximum drawdown duration (periods)",
    ]
    assert result.iloc[0].isna().all()
    expected_volatility = pd.Series([0.10, -0.20]).std(ddof=1) * (12 ** 0.5)
    assert result.iloc[1]["Rolling annualized volatility"] == pytest.approx(expected_volatility)
    assert result.iloc[1]["Rolling maximum drawdown"] == pytest.approx(-0.20)
    assert result.iloc[2]["Rolling maximum drawdown"] == pytest.approx(-0.20)
    assert result.iloc[1]["Rolling maximum drawdown duration (periods)"] == 1
    assert result.iloc[2]["Rolling maximum drawdown duration (periods)"] == 2


def test_rolling_risk_metrics_returns_nan_when_history_is_shorter_than_window():
    result = rolling_risk_metrics(pd.Series([0.01, 0.02]), window=3)
    assert result.isna().all().all()


@pytest.mark.parametrize("window", [1, 0, -1, 1.5, True])
def test_rolling_risk_metrics_reject_invalid_window(window):
    with pytest.raises(ValueError, match="Rolling window"):
        rolling_risk_metrics(pd.Series([0.01, 0.02]), window=window)


def test_rolling_risk_metrics_reject_non_finite_returns():
    with pytest.raises(ValueError, match="Periodic returns must be finite"):
        rolling_risk_metrics(pd.Series([0.01, float("nan")]), window=2)


def test_rolling_risk_metrics_reject_empty_returns():
    with pytest.raises(ValueError, match="At least one return observation"):
        rolling_risk_metrics(pd.Series(dtype=float), window=2)



def test_historical_tail_risk_returns_positive_var_and_cvar_estimates():
    returns = pd.Series([-0.30, -0.20, -0.10, -0.05, 0.0, 0.10, 0.20, 0.30, 0.40, 0.50])

    result = historical_tail_risk(returns, confidence_level=0.80)

    assert result["Value at Risk"] == pytest.approx(0.12)
    assert result["Conditional Value at Risk"] == pytest.approx(0.25)
    assert result["Tail observations"] == 2
    assert result["Sample observations"] == 10


def test_historical_tail_risk_is_zero_when_sample_tail_has_no_losses():
    result = historical_tail_risk(pd.Series([0.01, 0.02, 0.03, 0.04]))

    assert result["Value at Risk"] == 0.0
    assert result["Conditional Value at Risk"] == 0.0


def test_historical_tail_risk_rejects_empty_returns():
    with pytest.raises(ValueError, match="At least one return observation"):
        historical_tail_risk(pd.Series(dtype=float))


def test_tail_risk_sensitivity_returns_increasing_confidence_estimates():
    returns = pd.Series([-0.18, -0.10, -0.04, 0.01, 0.03, 0.06, 0.09, 0.12])

    result = tail_risk_sensitivity(returns, (0.80, 0.90, 0.95))

    assert result.index.tolist() == [0.80, 0.90, 0.95]
    assert result["Historical VaR"].is_monotonic_increasing
    assert result["Historical CVaR"].is_monotonic_increasing


@pytest.mark.parametrize("levels", [(), (0.95, 0.95), (0, 0.95), (True, 0.95)])
def test_tail_risk_sensitivity_rejects_invalid_levels(levels):
    with pytest.raises(ValueError, match="Confidence levels"):
        tail_risk_sensitivity(pd.Series([-0.1, 0.02, 0.03]), levels)


@pytest.mark.parametrize("confidence_level", [0, 1, -0.1, 1.1, float("nan"), float("inf")])
def test_historical_tail_risk_rejects_invalid_confidence_level(confidence_level):
    with pytest.raises(ValueError, match="Confidence level"):
        historical_tail_risk(pd.Series([-0.02, 0.01, 0.03]), confidence_level)


@pytest.mark.parametrize("bad_return", [float("nan"), float("inf"), -1.0])
def test_historical_tail_risk_rejects_invalid_returns(bad_return):
    with pytest.raises(ValueError, match="Periodic returns"):
        historical_tail_risk(pd.Series([-0.02, bad_return, 0.03]))


def test_metrics_include_95_percent_historical_tail_risk():
    metrics = performance_metrics(pd.Series([-0.10, 0.02, 0.03, 0.01]))

    assert metrics["Historical VaR (95%)"] >= 0
    assert metrics["Historical CVaR (95%)"] >= metrics["Historical VaR (95%)"]
    assert metrics["Historical tail observations (95%)"] == 1


def test_stress_shock_weighted_sum():
    shocks = {a: 0.0 for a in ASSET_CLASSES}
    shocks["Global equities"] = -0.20
    assert apply_one_period_shock(VALID, shocks) == pytest.approx(-0.10)


def test_compare_stress_scenarios_orders_results_and_estimates_dollar_values():
    mild = {asset: 0.0 for asset in ASSET_CLASSES}
    severe = {asset: 0.0 for asset in ASSET_CLASSES}
    mild["Global equities"] = -0.10
    severe["Global equities"] = -0.30

    result = compare_stress_scenarios(
        VALID,
        {"Mild selloff": mild, "Severe selloff": severe},
        portfolio_value=1_000_000,
    )

    assert result.index.tolist() == ["Mild selloff", "Severe selloff"]
    assert result.loc["Mild selloff", "Portfolio impact"] == pytest.approx(-0.05)
    assert result.loc["Severe selloff", "Estimated change"] == pytest.approx(-150_000)
    assert result.loc["Severe selloff", "Value after shock"] == pytest.approx(850_000)


def test_compare_stress_scenarios_rejects_empty_scenario_set():
    with pytest.raises(ValueError, match="At least one named"):
        compare_stress_scenarios(VALID, {})


def test_stress_path_analysis_compounds_periods_and_tracks_drawdown():
    first = {asset: 0.0 for asset in ASSET_CLASSES}
    second = {asset: 0.0 for asset in ASSET_CLASSES}
    first["Global equities"] = -0.10
    second["High-quality bonds"] = 0.10

    result = stress_path_analysis(VALID, [first, second], starting_value=1_000)

    assert result["Portfolio value"].iloc[0] == pytest.approx(1_000)
    assert result["Portfolio value"].iloc[1] == pytest.approx(950)
    assert result["Portfolio value"].iloc[2] == pytest.approx(978.5)
    assert result["Drawdown"].iloc[1] == pytest.approx(-0.05)
    assert result["Drawdown"].iloc[2] == pytest.approx(-0.0215)


def test_stress_path_analysis_rejects_empty_paths():
    with pytest.raises(ValueError, match="At least one period"):
        stress_path_analysis(VALID, [])


def test_stress_shock_rejects_loss_below_100_percent():
    shocks = {a: 0.0 for a in ASSET_CLASSES}
    shocks["Gold"] = -1.01
    with pytest.raises(ValueError):
        apply_one_period_shock(VALID, shocks)


@pytest.mark.parametrize("bad_shock", [True, False, "not-a-return", None])
def test_stress_shock_rejects_non_numeric_or_boolean_values(bad_shock):
    shocks = {a: 0.0 for a in ASSET_CLASSES}
    shocks["Gold"] = bad_shock

    with pytest.raises(ValueError, match="Shock returns"):
        apply_one_period_shock(VALID, shocks)


def test_metrics_return_expected_keys():
    metrics = performance_metrics(pd.Series([0.01, -0.02, 0.015, 0.0]))
    assert {
        "Annualized return",
        "Annualized volatility",
        "Maximum drawdown",
        "Sharpe-style ratio",
        "Cumulative return",
    } <= set(metrics)


def test_metrics_reject_single_observation():
    with pytest.raises(ValueError):
        performance_metrics(pd.Series([0.01]))


@pytest.mark.parametrize("risk_free_rate", [float("nan"), float("inf"), float("-inf"), -1.0])
def test_metrics_reject_invalid_annual_risk_free_rate(risk_free_rate):
    with pytest.raises(ValueError, match="Annual risk-free rate"):
        performance_metrics(pd.Series([0.01, -0.02, 0.015, 0.0]), risk_free_rate)


@pytest.mark.parametrize("bad_returns", [
    [0.01, float("nan"), 0.02],
    [0.01, float("inf"), 0.02],
])
def test_max_drawdown_rejects_missing_or_non_finite_returns(bad_returns):
    with pytest.raises(ValueError, match="Periodic returns must be finite"):
        max_drawdown(pd.Series(bad_returns))


@pytest.mark.parametrize("bad_returns", [
    [0.01, float("nan"), 0.02],
    [0.01, float("inf"), 0.02],
])
def test_metrics_reject_missing_or_non_finite_returns(bad_returns):
    with pytest.raises(ValueError, match="Periodic returns must be finite"):
        performance_metrics(pd.Series(bad_returns))


def test_metrics_compound_cumulative_return():
    metrics = performance_metrics(pd.Series([0.10, 0.10]), annual_risk_free_rate=0.0)
    assert metrics["Cumulative return"] == pytest.approx(0.21)


def test_asset_drawdown_summary_ranks_asset_losses_and_durations():
    values = pd.DataFrame({
        "Global equities": [0.10, -0.20, 0.05, 0.10],
        "High-quality bonds": [0.01, -0.02, 0.01, 0.02],
        "Gold": [0.02, -0.10, 0.01, 0.01],
        "Cash": [0.001, 0.001, 0.001, 0.001],
    })

    result = asset_drawdown_summary(values)

    assert result.iloc[0]["Asset class"] == "Global equities"
    assert result.iloc[0]["Maximum drawdown"] == pytest.approx(-0.20)
    assert result.iloc[0]["Underwater months"] == 3


def test_asset_drawdown_summary_rejects_missing_asset_columns():
    with pytest.raises(ValueError, match="Missing asset return columns"):
        asset_drawdown_summary(pd.DataFrame({"Cash": [0.01, 0.02]}))


def test_asset_downside_risk_summary_ranks_downside_and_reports_sortino():
    values = pd.DataFrame({
        "Global equities": [-0.10, 0.04, -0.05, 0.03],
        "High-quality bonds": [-0.01, 0.02, -0.005, 0.01],
        "Gold": [-0.03, 0.01, -0.02, 0.02],
        "Cash": [0.002, 0.002, 0.002, 0.002],
    })

    result = asset_downside_risk_summary(values)

    assert result.iloc[0]["Asset class"] == "Global equities"
    assert result.iloc[0]["Annualized downside deviation"] > result.iloc[1]["Annualized downside deviation"]
    assert np.isnan(result.loc[result["Asset class"].eq("Cash"), "Sortino ratio"]).all()


def test_asset_downside_risk_summary_rejects_missing_asset_columns():
    with pytest.raises(ValueError, match="Missing asset return columns"):
        asset_downside_risk_summary(pd.DataFrame({"Cash": [0.01, 0.02]}))


def test_asset_tail_risk_summary_reports_var_and_cvar_for_every_asset():
    values = pd.DataFrame({
        "Global equities": [-0.10, 0.02, -0.04, 0.01],
        "High-quality bonds": [-0.01, 0.00, -0.02, 0.01],
        "Gold": [-0.03, 0.01, -0.05, 0.02],
        "Cash": [0.001, 0.001, 0.001, 0.001],
    })

    result = asset_tail_risk_summary(values, confidence_level=0.75)

    assert result.index.tolist() == ASSET_CLASSES
    assert (result["Conditional Value at Risk"] >= result["Value at Risk"]).all()
    assert result.loc["Global equities", "Conditional Value at Risk"] > result.loc["Cash", "Conditional Value at Risk"]


def test_asset_tail_risk_summary_rejects_missing_assets():
    with pytest.raises(ValueError, match="Missing asset return columns"):
        asset_tail_risk_summary(pd.DataFrame({"Gold": [0.01, 0.02]}))


def test_diversification_ratio_is_one_for_identical_asset_returns():
    source = pd.DataFrame({asset: [0.01, -0.02, 0.03] for asset in ASSET_CLASSES})

    assert diversification_ratio(source, VALID) == pytest.approx(1.0)


def test_diversification_ratio_increases_for_uncorrelated_equal_volatility_assets():
    values = np.array([
        [0.01, 0.00, 0.00, 0.00],
        [-0.01, 0.00, 0.00, 0.00],
        [0.00, 0.01, 0.00, 0.00],
        [0.00, -0.01, 0.00, 0.00],
        [0.00, 0.00, 0.01, 0.00],
        [0.00, 0.00, -0.01, 0.00],
        [0.00, 0.00, 0.00, 0.01],
        [0.00, 0.00, 0.00, -0.01],
    ])
    source = pd.DataFrame(values, columns=ASSET_CLASSES)
    equal = {asset: 0.25 for asset in ASSET_CLASSES}

    assert diversification_ratio(source, equal) == pytest.approx(2.0)


def test_diversification_ratio_requires_complete_return_data():
    with pytest.raises(ValueError, match="Missing asset return columns"):
        diversification_ratio(pd.DataFrame({"Gold": [0.01, 0.02]}), VALID)


def test_rolling_sharpe_ratio_matches_complete_window_calculation():
    returns = pd.Series([0.01, 0.02, -0.01])

    result = rolling_sharpe_ratio(returns, window=3, annual_risk_free_rate=0)

    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(12)
    assert result.iloc[:2].isna().all()
    assert result.iloc[2] == pytest.approx(expected)


def test_rolling_sharpe_ratio_is_undefined_for_zero_volatility():
    result = rolling_sharpe_ratio(pd.Series([0.01] * 3), window=3)

    assert np.isnan(result.iloc[-1])


def test_rolling_sharpe_ratio_rejects_short_window():
    with pytest.raises(ValueError, match="at least two periods"):
        rolling_sharpe_ratio(pd.Series([0.01]), window=1)


def test_rolling_benchmark_metrics_recovers_stable_beta_and_correlation():
    dates = pd.date_range("2026-01-31", periods=4, freq="ME")
    benchmark = pd.Series([0.01, 0.03, -0.02, 0.04], index=dates)
    portfolio = 2 * benchmark + 0.001

    result = rolling_benchmark_metrics(portfolio, benchmark, window=3)

    assert result.iloc[:2]["Rolling beta"].isna().all()
    assert result.iloc[2:]["Rolling beta"].tolist() == pytest.approx([2, 2])
    assert result.iloc[2:]["Rolling correlation"].tolist() == pytest.approx([1, 1])


def test_rolling_benchmark_metrics_leaves_beta_undefined_for_flat_benchmark():
    dates = pd.date_range("2026-01-31", periods=3, freq="ME")
    result = rolling_benchmark_metrics(
        pd.Series([0.01, 0.02, 0.01], index=dates),
        pd.Series([0.01, 0.01, 0.01], index=dates),
        window=2,
    )

    assert result["Rolling beta"].isna().all()


def test_rolling_benchmark_metrics_requires_a_full_overlapping_window():
    portfolio = pd.Series([0.01], index=pd.to_datetime(["2026-01-31"]))
    benchmark = portfolio.copy()

    with pytest.raises(ValueError, match="one full matching"):
        rolling_benchmark_metrics(portfolio, benchmark, window=2)


def test_benchmark_relative_metrics_calculates_active_return_and_tracking_error():
    dates = pd.date_range("2026-01-31", periods=2, freq="ME")
    portfolio = pd.Series([0.03, 0.0], index=dates)
    benchmark = pd.Series([0.01, 0.0], index=dates)

    result = benchmark_relative_metrics(portfolio, benchmark)

    assert result["Annualized active return"] == pytest.approx(0.12)
    assert result["Annualized tracking error"] == pytest.approx(np.std([0.02, 0.0], ddof=1) * np.sqrt(12))
    assert result["Cumulative relative return"] == pytest.approx(1.03 / 1.01 - 1)
    assert result["Matching observations"] == 2


def test_benchmark_relative_metrics_aligns_only_matching_dates():
    portfolio = pd.Series([0.02, 0.01], index=pd.to_datetime(["2026-01-31", "2026-02-28"]))
    benchmark = pd.Series([0.01, -0.01], index=pd.to_datetime(["2026-02-28", "2026-03-31"]))

    with pytest.raises(ValueError, match="two matching dated"):
        benchmark_relative_metrics(portfolio, benchmark)


def test_benchmark_relative_metrics_requires_valid_frequency():
    dates = pd.date_range("2026-01-31", periods=2, freq="ME")

    with pytest.raises(ValueError, match="positive integer"):
        benchmark_relative_metrics(pd.Series([0.01, 0.02], index=dates), pd.Series([0.0, 0.01], index=dates), 0)


def test_annual_return_summary_compounds_within_calendar_year():
    returns = pd.Series(
        [0.10, -0.10, 0.05],
        index=pd.to_datetime(["2025-01-31", "2025-02-28", "2026-01-31"]),
    )

    result = annual_return_summary(returns)

    assert result.index.tolist() == [2025, 2026]
    assert result.loc[2025, "Annual return"] == pytest.approx(-0.01)
    assert result.loc[2025, "Best month"] == pytest.approx(0.10)
    assert result.loc[2025, "Worst month"] == pytest.approx(-0.10)
    assert result.loc[2025, "Monthly observations"] == 2


def test_annual_return_summary_requires_datetime_index():
    with pytest.raises(ValueError, match="DatetimeIndex"):
        annual_return_summary(pd.Series([0.01, 0.02]))


def test_metrics_calculate_growth_in_log_space_for_large_valid_series():
    returns = pd.Series([0.10] * 120)

    metrics = performance_metrics(returns, annual_risk_free_rate=0.0)

    assert metrics["Annualized return"] == pytest.approx((1.10**12) - 1)
    assert metrics["Cumulative return"] == pytest.approx((1.10**120) - 1)


def test_metrics_reject_growth_that_cannot_be_represented_as_float():
    with pytest.raises(ValueError, match="exceeds the numeric range"):
        performance_metrics(pd.Series([1e308, 1e308]))


def test_metrics_reject_non_finite_volatility_from_extreme_valid_returns():
    returns = pd.Series([1e308, *([-0.9] * 12)])

    with pytest.raises(ValueError, match="Performance metric calculation exceeds"):
        performance_metrics(returns)


def test_sharpe_ratio_is_undefined_when_returns_have_zero_volatility():
    metrics = performance_metrics(
        pd.Series([0.02, 0.02, 0.02, 0.02]),
        annual_risk_free_rate=0.01,
    )

    assert metrics["Annualized volatility"] == 0.0
    assert np.isnan(metrics["Sharpe-style ratio"])


def test_allocation_summary_passes_annual_target_to_sortino_metrics():
    from src.portfolio import allocation_summary

    returns = pd.DataFrame({asset: [-0.02, 0.01, 0.03, -0.01] for asset in ASSET_CLASSES})
    result = allocation_summary(VALID, returns, annual_target_return=0.12)
    expected = performance_metrics(portfolio_returns(returns, VALID), annual_target_return=0.12)

    assert result["Annualized downside deviation"] == pytest.approx(
        expected["Annualized downside deviation"]
    )
    assert result["Sortino ratio"] == pytest.approx(expected["Sortino ratio"])


def test_portfolio_contributions_sum_to_portfolio_returns():
    df = pd.DataFrame({
        "Global equities": [0.10, -0.02],
        "High-quality bonds": [0.02, 0.01],
        "Gold": [0.04, 0.03],
        "Cash": [0.001, 0.001],
    })
    contributions = portfolio_contributions(df, VALID)
    expected = portfolio_returns(df, VALID)
    pd.testing.assert_series_equal(contributions.sum(axis=1).rename("Portfolio return"), expected)


def test_portfolio_contributions_reject_missing_asset_column():
    df = pd.DataFrame({"Global equities": [0.01]})
    with pytest.raises(ValueError, match="Missing asset return columns"):
        portfolio_contributions(df, VALID)


def test_portfolio_contributions_preserve_period_index_and_asset_order():
    index = pd.to_datetime(["2025-01-31", "2025-02-28"])
    df = pd.DataFrame({a: [0.01, 0.02] for a in ASSET_CLASSES}, index=index)
    contributions = portfolio_contributions(df, VALID)
    assert contributions.index.equals(index)
    assert list(contributions.columns) == ASSET_CLASSES


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_portfolio_contributions_reject_non_finite_returns(bad_value):
    df = pd.DataFrame({a: [0.01, 0.02] for a in ASSET_CLASSES})
    df.loc[1, "Gold"] = bad_value
    with pytest.raises(ValueError, match="Periodic returns must be finite"):
        portfolio_contributions(df, VALID)


def test_portfolio_wealth_path_includes_starting_capital_and_compounds_returns():
    returns = pd.Series(
        [0.10, -0.20],
        index=pd.to_datetime(["2025-01-31", "2025-02-28"]),
    )
    path = portfolio_wealth_path(returns, starting_value=1000)

    assert list(path) == pytest.approx([1000, 1100, 880])
    assert path.index.equals(pd.RangeIndex(3, name="Period"))
    assert path.name == "Portfolio value"


def test_portfolio_wealth_path_rejects_empty_returns():
    with pytest.raises(ValueError, match="At least one return observation"):
        portfolio_wealth_path(pd.Series(dtype=float))


@pytest.mark.parametrize("starting_value", [0, -100, float("nan"), float("inf"), float("-inf")])
def test_portfolio_wealth_path_rejects_invalid_starting_value(starting_value):
    with pytest.raises(ValueError, match="Starting portfolio value"):
        portfolio_wealth_path(pd.Series([0.01, 0.02]), starting_value)


@pytest.mark.parametrize("bad_return", [float("nan"), float("inf"), -1.0])
def test_portfolio_wealth_path_rejects_invalid_returns(bad_return):
    with pytest.raises(ValueError):
        portfolio_wealth_path(pd.Series([0.01, bad_return]))


def test_portfolio_wealth_path_rejects_compounding_overflow():
    with pytest.raises(ValueError, match="exceeds the numeric range"):
        portfolio_wealth_path(pd.Series([1e308, 1e308]))


def test_portfolio_wealth_path_rejects_starting_value_scaling_overflow():
    with pytest.raises(ValueError, match="exceeds the numeric range"):
        portfolio_wealth_path(pd.Series([1.0]), starting_value=1e308)
