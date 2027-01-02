"""Core calculations for the illustrative portfolio analyser."""
from __future__ import annotations

import numpy as np
import pandas as pd

ASSET_CLASSES = ["Global equities", "High-quality bonds", "Gold", "Cash"]

DEFAULT_WEIGHTS = {
    "Global equities": 0.50,
    "High-quality bonds": 0.30,
    "Gold": 0.10,
    "Cash": 0.10,
}

SAMPLE_ALLOCATIONS = {
    "Balanced illustrative": DEFAULT_WEIGHTS,
    "Growth illustrative": {
        "Global equities": 0.65,
        "High-quality bonds": 0.20,
        "Gold": 0.10,
        "Cash": 0.05,
    },
    "Capital-preservation illustrative": {
        "Global equities": 0.25,
        "High-quality bonds": 0.40,
        "Gold": 0.10,
        "Cash": 0.25,
    },
}


def validate_weights(weights: dict[str, float], tolerance: float = 1e-6) -> None:
    """Raise ValueError unless weights cover the asset classes and sum to 1."""
    if set(weights) != set(ASSET_CLASSES):
        raise ValueError(f"Weights must include exactly: {', '.join(ASSET_CLASSES)}")
    if isinstance(tolerance, (bool, np.bool_)):
        raise ValueError("Weight tolerance must be finite and non-negative.")
    try:
        tolerance_value = float(tolerance)
    except (TypeError, ValueError) as exc:
        raise ValueError("Weight tolerance must be finite and non-negative.") from exc
    if not np.isfinite(tolerance_value) or tolerance_value < 0:
        raise ValueError("Weight tolerance must be finite and non-negative.")

    numeric_weights = []
    for value in weights.values():
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("Weights must be numeric, finite, and non-negative.")
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Weights must be numeric, finite, and non-negative.") from exc
        if not np.isfinite(numeric_value) or numeric_value < 0:
            raise ValueError("Weights must be numeric, finite, and non-negative.")
        numeric_weights.append(numeric_value)
    if abs(sum(numeric_weights) - 1.0) > tolerance_value:
        raise ValueError("Portfolio weights must sum to 100%.")


def allocation_drift(
    current_weights: dict[str, float],
    target_weights: dict[str, float],
) -> pd.DataFrame:
    """Compare current and target allocations in percentage-point terms."""
    validate_weights(current_weights)
    validate_weights(target_weights)
    current = pd.Series(current_weights, dtype=float).reindex(ASSET_CLASSES)
    target = pd.Series(target_weights, dtype=float).reindex(ASSET_CLASSES)
    return pd.DataFrame(
        {
            "Current allocation": current,
            "Target allocation": target,
            "Drift": current - target,
        },
        index=pd.Index(ASSET_CLASSES, name="Asset class"),
    )


def rebalance_trades(
    current_weights: dict[str, float],
    target_weights: dict[str, float],
    portfolio_value: float,
    drift_threshold: float = 0.0,
) -> pd.DataFrame:
    """Estimate trades while holding asset classes within a drift tolerance."""
    drift = allocation_drift(current_weights, target_weights)
    if isinstance(portfolio_value, (bool, np.bool_)):
        raise ValueError("Portfolio value must be finite and greater than zero.")
    try:
        value = float(portfolio_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Portfolio value must be finite and greater than zero.") from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Portfolio value must be finite and greater than zero.")
    if isinstance(drift_threshold, (bool, np.bool_)):
        raise ValueError("Drift threshold must be finite and between 0 and 1.")
    try:
        threshold = float(drift_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("Drift threshold must be finite and between 0 and 1.") from exc
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Drift threshold must be finite and between 0 and 1.")

    current_value = drift["Current allocation"] * value
    target_value = drift["Target allocation"] * value
    trade_amount = target_value - current_value
    if drift["Drift"].abs().max() <= threshold:
        trade_amount = trade_amount * 0.0
    actions = np.where(trade_amount > 0, "Buy", np.where(trade_amount < 0, "Sell", "Hold"))
    return pd.DataFrame(
        {
            "Current value": current_value,
            "Target value": target_value,
            "Trade amount": trade_amount,
            "Action": actions,
        },
        index=pd.Index(ASSET_CLASSES, name="Asset class"),
    )


def estimate_rebalance_cost(trades: pd.DataFrame, cost_basis_points: float) -> pd.DataFrame:
    """Add a simple per-asset transaction-cost estimate to a rebalance plan."""
    if not isinstance(trades, pd.DataFrame) or "Trade amount" not in trades.columns:
        raise ValueError("Trades must be a DataFrame with a Trade amount column.")
    if isinstance(cost_basis_points, (bool, np.bool_)):
        raise ValueError("Transaction cost must be finite and non-negative basis points.")
    try:
        basis_points = float(cost_basis_points)
    except (TypeError, ValueError) as exc:
        raise ValueError("Transaction cost must be finite and non-negative basis points.") from exc
    if not np.isfinite(basis_points) or basis_points < 0:
        raise ValueError("Transaction cost must be finite and non-negative basis points.")
    try:
        trade_amounts = pd.to_numeric(trades["Trade amount"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Trade amounts must be finite numeric values.") from exc
    if not np.isfinite(trade_amounts.to_numpy(dtype=float)).all():
        raise ValueError("Trade amounts must be finite numeric values.")

    result = trades.copy()
    result["Estimated transaction cost"] = trade_amounts.abs() * basis_points / 10_000
    return result


def allocation_concentration_metrics(weights: dict[str, float]) -> dict[str, float | str]:
    """Summarize weight concentration without implying asset-class correlation.

    The Herfindahl-Hirschman index is the sum of squared portfolio weights.
    Its reciprocal is the effective number of equally weighted asset classes
    that would produce the same concentration.
    """
    validate_weights(weights)
    ordered_weights = np.array([float(weights[asset]) for asset in ASSET_CLASSES], dtype=float)
    concentration_index = float(np.square(ordered_weights).sum())
    largest_index = int(np.argmax(ordered_weights))
    return {
        "Herfindahl-Hirschman index": concentration_index,
        "Effective number of asset classes": 1.0 / concentration_index,
        "Largest asset class": ASSET_CLASSES[largest_index],
        "Largest allocation": float(ordered_weights[largest_index]),
    }



def asset_return_correlation_matrix(asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Return Pearson correlations for the required asset-class return series.

    All four asset classes must have at least two finite observations and
    non-zero sample variance. Correlation is descriptive, not a forecast.
    """
    if not isinstance(asset_returns, pd.DataFrame):
        raise ValueError("Asset returns must be provided as a pandas DataFrame.")

    duplicate_assets = [
        asset for asset in ASSET_CLASSES
        if int((asset_returns.columns == asset).sum()) > 1
    ]
    if duplicate_assets:
        raise ValueError(
            f"Duplicate asset return columns: {', '.join(duplicate_assets)}"
        )

    missing = set(ASSET_CLASSES) - set(asset_returns.columns)
    if missing:
        raise ValueError(f"Missing asset return columns: {', '.join(sorted(missing))}")

    clean = _validate_periodic_returns(asset_returns[ASSET_CLASSES])
    if len(clean) < 2:
        raise ValueError("At least two return observations are required for correlation.")

    zero_variance = clean.columns[clean.std(ddof=1).eq(0)].tolist()
    if zero_variance:
        raise ValueError(
            "Correlation is undefined for zero-variance asset classes: "
            f"{', '.join(zero_variance)}"
        )

    correlation = clean.corr(method="pearson").reindex(
        index=ASSET_CLASSES,
        columns=ASSET_CLASSES,
    )
    if not np.isfinite(correlation.to_numpy(dtype=float)).all():
        raise ValueError("Correlation matrix contains undefined values.")
    return correlation

def _validate_periodic_returns(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Reject invalid simple returns before they can distort portfolio metrics."""
    if not isinstance(returns, (pd.Series, pd.DataFrame)):
        raise ValueError("Periodic returns must be provided as a pandas Series or DataFrame.")
    try:
        numeric = returns.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Periodic returns must be numeric.") from exc
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Periodic returns must be finite; resolve missing or infinite observations first.")
    if (values <= -1).any():
        raise ValueError("Periodic returns must be greater than -100%.")
    return numeric


def synthetic_monthly_returns(months: int = 60, seed: int = 2026) -> pd.DataFrame:
    """Return deterministic illustrative monthly returns; not real market history."""
    if (
        isinstance(months, (bool, np.bool_))
        or not isinstance(months, (int, np.integer))
        or months < 2
    ):
        raise ValueError("Months must be an integer of at least two.")
    rng = np.random.default_rng(seed)
    params = {
        "Global equities": (0.0070, 0.045),
        "High-quality bonds": (0.0025, 0.015),
        "Gold": (0.0030, 0.035),
        "Cash": (0.0015, 0.0010),
    }
    data = {
        asset: rng.normal(mean, vol, months)
        for asset, (mean, vol) in params.items()
    }
    return pd.DataFrame(data, index=pd.date_range("2021-01-31", periods=months, freq="ME"))


def portfolio_returns(asset_returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    validate_weights(weights)
    if not isinstance(asset_returns, pd.DataFrame):
        raise ValueError("Asset returns must be provided as a pandas DataFrame.")
    duplicate_assets = [
        asset for asset in ASSET_CLASSES
        if int((asset_returns.columns == asset).sum()) > 1
    ]
    if duplicate_assets:
        raise ValueError(
            f"Duplicate asset return columns: {', '.join(duplicate_assets)}"
        )
    missing = set(ASSET_CLASSES) - set(asset_returns.columns)
    if missing:
        raise ValueError(f"Missing asset return columns: {', '.join(sorted(missing))}")
    clean_asset_returns = _validate_periodic_returns(asset_returns[ASSET_CLASSES])
    w = pd.Series(weights, dtype=float).reindex(clean_asset_returns.columns)
    return clean_asset_returns.mul(w, axis=1).sum(axis=1).rename("Portfolio return")


def benchmark_relative_metrics(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    periods_per_year: int = 12,
) -> dict[str, float | int]:
    """Compare dated portfolio and benchmark returns using active return statistics."""
    for name, series in (("Portfolio", portfolio_returns), ("Benchmark", benchmark_returns)):
        if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex):
            raise ValueError(f"{name} returns must be a pandas Series with a DatetimeIndex.")
        if series.index.hasnans or series.index.has_duplicates or not series.index.is_monotonic_increasing:
            raise ValueError(f"{name} return dates must be present, unique, and increasing.")
    if (
        isinstance(periods_per_year, (bool, np.bool_))
        or not isinstance(periods_per_year, (int, np.integer))
        or periods_per_year < 1
    ):
        raise ValueError("Periods per year must be a positive integer.")

    portfolio = _validate_periodic_returns(portfolio_returns).rename("portfolio")
    benchmark = _validate_periodic_returns(benchmark_returns).rename("benchmark")
    paired = pd.concat([portfolio, benchmark], axis=1, join="inner").dropna()
    if len(paired) < 2:
        raise ValueError("At least two matching dated return observations are required.")
    active = paired["portfolio"] - paired["benchmark"]
    active_return = float(active.mean() * periods_per_year)
    tracking_error = float(active.std(ddof=1) * np.sqrt(periods_per_year))
    information_ratio = active_return / tracking_error if tracking_error > 0 else float("nan")
    with np.errstate(over="ignore", invalid="ignore"):
        relative_growth = float(np.expm1(
            np.log1p(paired["portfolio"].to_numpy(dtype=float)).sum()
            - np.log1p(paired["benchmark"].to_numpy(dtype=float)).sum()
        ))
    if not np.isfinite(relative_growth):
        raise ValueError("Cumulative relative return exceeds the numeric range.")
    return {
        "Annualized active return": active_return,
        "Annualized tracking error": tracking_error,
        "Information ratio": float(information_ratio),
        "Cumulative relative return": relative_growth,
        "Matching observations": int(len(paired)),
    }


def rolling_benchmark_metrics(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    window: int = 12,
) -> pd.DataFrame:
    """Calculate trailing beta and correlation on aligned dated return windows."""
    for name, series in (("Portfolio", portfolio_returns), ("Benchmark", benchmark_returns)):
        if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex):
            raise ValueError(f"{name} returns must be a pandas Series with a DatetimeIndex.")
        if series.index.hasnans or series.index.has_duplicates or not series.index.is_monotonic_increasing:
            raise ValueError(f"{name} return dates must be present, unique, and increasing.")
    if isinstance(window, (bool, np.bool_)) or not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("Rolling window must be an integer of at least two periods.")
    paired = pd.concat([
        _validate_periodic_returns(portfolio_returns).rename("portfolio"),
        _validate_periodic_returns(benchmark_returns).rename("benchmark"),
    ], axis=1, join="inner").dropna()
    if len(paired) < window:
        raise ValueError("At least one full matching return window is required.")
    covariance = paired["portfolio"].rolling(window, min_periods=window).cov(paired["benchmark"])
    variance = paired["benchmark"].rolling(window, min_periods=window).var(ddof=1)
    beta = covariance.div(variance.where(variance.gt(0)))
    correlation = paired["portfolio"].rolling(window, min_periods=window).corr(paired["benchmark"])
    return pd.DataFrame({"Rolling beta": beta, "Rolling correlation": correlation}, index=paired.index)


def rolling_sharpe_ratio(
    returns: pd.Series,
    window: int = 12,
    annual_risk_free_rate: float = 0.03,
) -> pd.Series:
    """Calculate a trailing annualized Sharpe-style ratio for complete windows."""
    if isinstance(window, (bool, np.bool_)) or not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("Rolling window must be an integer of at least two periods.")
    if isinstance(annual_risk_free_rate, (bool, np.bool_)):
        raise ValueError("Annual risk-free rate must be finite and greater than -100%.")
    try:
        rate = float(annual_risk_free_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError("Annual risk-free rate must be finite and greater than -100%.") from exc
    if not np.isfinite(rate) or rate <= -1:
        raise ValueError("Annual risk-free rate must be finite and greater than -100%.")
    clean = _validate_periodic_returns(returns)
    if clean.empty:
        raise ValueError("At least one return observation is required.")
    monthly_rf = (1 + rate) ** (1 / 12) - 1
    excess = clean - monthly_rf
    rolling_mean = excess.rolling(window, min_periods=window).mean()
    rolling_volatility = clean.rolling(window, min_periods=window).std(ddof=1)
    result = rolling_mean.div(rolling_volatility.where(rolling_volatility.gt(0))) * np.sqrt(12)
    return result.rename("Rolling Sharpe-style ratio")


def annual_return_summary(returns: pd.Series) -> pd.DataFrame:
    """Compound dated periodic returns into calendar-year summaries."""
    if not isinstance(returns, pd.Series) or not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("Returns must be a pandas Series with a DatetimeIndex.")
    clean = _validate_periodic_returns(returns)
    if clean.empty:
        raise ValueError("At least one return observation is required.")
    if clean.index.hasnans:
        raise ValueError("Return dates must not be missing.")

    rows = []
    for year, values in clean.groupby(clean.index.year, sort=True):
        numeric = values.to_numpy(dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            annual_return = float(np.expm1(np.log1p(numeric).sum()))
        if not np.isfinite(annual_return):
            raise ValueError("Annual return calculation exceeds the numeric range.")
        rows.append({
            "Year": int(year),
            "Annual return": annual_return,
            "Best month": float(values.max()),
            "Worst month": float(values.min()),
            "Monthly observations": int(len(values)),
        })
    return pd.DataFrame(rows).set_index("Year")


def _max_drawdown_from_values(values: np.ndarray) -> float:
    """Calculate drawdown from a NumPy array without compounding overflow."""
    log_wealth = np.cumsum(np.log1p(values))
    high_water_marks = np.maximum.accumulate(np.concatenate(([0.0], log_wealth)))[1:]
    drawdowns = np.expm1(log_wealth - high_water_marks)
    return float(drawdowns.min())


def max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown, including losses from initial capital."""
    clean = _validate_periodic_returns(returns)
    if clean.empty:
        raise ValueError("At least one return observation is required.")
    return _max_drawdown_from_values(clean.to_numpy(dtype=float))


def max_drawdown_duration(returns: pd.Series) -> int:
    """Return the longest consecutive run of periods below a prior wealth peak."""
    clean = _validate_periodic_returns(returns)
    if clean.empty:
        raise ValueError("At least one return observation is required.")

    return _max_drawdown_duration_from_values(clean.to_numpy(dtype=float))


def drawdown_episode_summary(returns: pd.Series) -> pd.DataFrame:
    """Describe each dated peak-to-recovery drawdown episode in a return series."""
    if not isinstance(returns, pd.Series) or not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("Returns must be a pandas Series with a DatetimeIndex.")
    if returns.index.hasnans or not returns.index.is_monotonic_increasing or returns.index.has_duplicates:
        raise ValueError("Return dates must be present, unique, and in increasing order.")
    clean = _validate_periodic_returns(returns)
    if clean.empty:
        raise ValueError("At least one return observation is required.")

    log_wealth = np.concatenate(([0.0], np.cumsum(np.log1p(clean.to_numpy(dtype=float)))))
    high_water = np.maximum.accumulate(log_wealth)
    drawdown = np.expm1(log_wealth - high_water)
    tolerance = np.finfo(float).eps * np.maximum(1.0, np.abs(high_water)) * 8
    underwater = log_wealth < high_water - tolerance
    rows = []
    peak_position = 0
    episode_peak = None
    trough_position = None
    worst_drawdown = 0.0

    def add_episode(end_position: int, recovered: bool) -> None:
        rows.append({
            "Peak date": clean.index[peak_position - 1] if peak_position else pd.NaT,
            "Trough date": clean.index[trough_position - 1],
            "Recovery date": clean.index[end_position - 1] if recovered else pd.NaT,
            "Maximum drawdown": worst_drawdown,
            "Underwater periods": end_position - peak_position - int(recovered),
            "Recovered": recovered,
        })

    for position in range(1, len(log_wealth)):
        if underwater[position]:
            if episode_peak is None:
                episode_peak = peak_position
                trough_position = position
                worst_drawdown = float(drawdown[position])
            elif drawdown[position] < worst_drawdown:
                trough_position = position
                worst_drawdown = float(drawdown[position])
        elif episode_peak is not None:
            add_episode(position, recovered=True)
            episode_peak = None
            trough_position = None
            worst_drawdown = 0.0
            peak_position = position
        else:
            peak_position = position

    if episode_peak is not None:
        add_episode(len(log_wealth) - 1, recovered=False)

    return pd.DataFrame(rows, columns=[
        "Peak date",
        "Trough date",
        "Recovery date",
        "Maximum drawdown",
        "Underwater periods",
        "Recovered",
    ])


def _max_drawdown_duration_from_values(values: np.ndarray) -> int:
    """Calculate maximum underwater duration from a NumPy return window."""
    log_wealth = np.concatenate(([0.0], np.cumsum(np.log1p(values))))
    high_water_marks = np.maximum.accumulate(log_wealth)
    tolerance = np.finfo(float).eps * np.maximum(1.0, np.abs(high_water_marks)) * 8
    underwater = log_wealth < high_water_marks - tolerance
    longest = current = 0
    for is_underwater in underwater[1:]:
        current = current + 1 if is_underwater else 0
        longest = max(longest, current)
    return longest


def rolling_risk_metrics(returns: pd.Series, window: int = 12) -> pd.DataFrame:
    """Calculate trailing annualized volatility, drawdown, and its duration.

    The first window - 1 rows contain NaN because a complete lookback
    period is not yet available. Drawdown includes the initial capital baseline
    at the start of each rolling window.
    """
    if (
        isinstance(window, (bool, np.bool_))
        or not isinstance(window, (int, np.integer))
        or window < 2
    ):
        raise ValueError("Rolling window must be an integer of at least two periods.")

    clean = _validate_periodic_returns(returns)
    if clean.empty:
        raise ValueError("At least one return observation is required.")

    rolling_volatility = clean.rolling(window=window, min_periods=window).std(ddof=1) * np.sqrt(12)
    rolling_drawdown = clean.rolling(window=window, min_periods=window).apply(
        _max_drawdown_from_values,
        raw=True,
    )
    rolling_duration = clean.rolling(window=window, min_periods=window).apply(
        _max_drawdown_duration_from_values,
        raw=True,
    )
    return pd.DataFrame(
        {
            "Rolling annualized volatility": rolling_volatility,
            "Rolling maximum drawdown": rolling_drawdown,
            "Rolling maximum drawdown duration (periods)": rolling_duration,
        },
        index=clean.index,
    )



def historical_tail_risk(
    returns: pd.Series,
    confidence_level: float = 0.95,
) -> dict[str, float | int]:
    """Estimate empirical historical VaR and CVaR as positive loss fractions.

    VaR is the loss threshold at the selected confidence level. CVaR is the
    average loss among observations at or below the corresponding return
    quantile. Both are descriptive sample estimates, not forecasts.
    """
    clean = _validate_periodic_returns(returns)
    if clean.empty:
        raise ValueError("At least one return observation is required.")

    try:
        confidence = float(confidence_level)
    except (TypeError, ValueError) as exc:
        raise ValueError("Confidence level must be finite and between 0 and 1.") from exc
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("Confidence level must be finite and between 0 and 1.")

    values = clean.to_numpy(dtype=float)
    return_threshold = float(np.quantile(values, 1.0 - confidence, method="linear"))
    tail_returns = values[values <= return_threshold]
    tail_mean = float(np.mean(tail_returns))
    if not np.isfinite(return_threshold) or not np.isfinite(tail_mean):
        raise ValueError("Historical tail-risk calculation exceeds the numeric range.")

    return {
        "Value at Risk": max(0.0, -return_threshold),
        "Conditional Value at Risk": max(0.0, -tail_mean),
        "Tail observations": int(len(tail_returns)),
        "Sample observations": int(len(values)),
    }


def asset_tail_risk_summary(
    asset_returns: pd.DataFrame,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    """Compare historical VaR and CVaR across the portfolio's asset classes."""
    if not isinstance(asset_returns, pd.DataFrame):
        raise ValueError("Asset returns must be provided as a pandas DataFrame.")
    missing = set(ASSET_CLASSES) - set(asset_returns.columns)
    if missing:
        raise ValueError(f"Missing asset return columns: {', '.join(sorted(missing))}")
    clean = _validate_periodic_returns(asset_returns[ASSET_CLASSES])
    rows = []
    for asset in ASSET_CLASSES:
        estimate = historical_tail_risk(clean[asset], confidence_level)
        rows.append({"Asset class": asset, **estimate})
    return pd.DataFrame(rows).set_index("Asset class")


def asset_drawdown_summary(asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Compare maximum historical drawdown and recovery duration by asset class."""
    if not isinstance(asset_returns, pd.DataFrame):
        raise ValueError("Asset returns must be provided as a pandas DataFrame.")
    missing = set(ASSET_CLASSES) - set(asset_returns.columns)
    if missing:
        raise ValueError(f"Missing asset return columns: {', '.join(sorted(missing))}")
    clean = _validate_periodic_returns(asset_returns[ASSET_CLASSES])
    if clean.empty:
        raise ValueError("At least one return observation is required for asset drawdowns.")
    rows = []
    for asset in ASSET_CLASSES:
        returns = clean[asset]
        rows.append({
            "Asset class": asset,
            "Maximum drawdown": max_drawdown(returns),
            "Underwater months": max_drawdown_duration(returns),
        })
    return pd.DataFrame(rows).sort_values(
        ["Maximum drawdown", "Asset class"]
    ).reset_index(drop=True)


def asset_downside_risk_summary(
    asset_returns: pd.DataFrame,
    annual_target_return: float = 0.0,
) -> pd.DataFrame:
    """Compare annualized downside deviation and Sortino-style ratios by asset."""
    if not isinstance(asset_returns, pd.DataFrame):
        raise ValueError("Asset returns must be provided as a pandas DataFrame.")
    missing = set(ASSET_CLASSES) - set(asset_returns.columns)
    if missing:
        raise ValueError(f"Missing asset return columns: {', '.join(sorted(missing))}")
    clean = _validate_periodic_returns(asset_returns[ASSET_CLASSES])
    if clean.empty:
        raise ValueError("At least one return observation is required for asset downside risk.")
    rows = []
    for asset in ASSET_CLASSES:
        metrics = downside_risk_metrics(clean[asset], annual_target_return)
        rows.append({"Asset class": asset, **metrics})
    return pd.DataFrame(rows).sort_values(
        ["Annualized downside deviation", "Asset class"], ascending=[False, True]
    ).reset_index(drop=True)


def tail_risk_sensitivity(
    returns: pd.Series,
    confidence_levels: tuple[float, ...] = (0.90, 0.95, 0.99),
) -> pd.DataFrame:
    """Compare empirical VaR and CVaR estimates across confidence levels."""
    clean = _validate_periodic_returns(returns)
    if clean.empty:
        raise ValueError("At least one return observation is required.")
    if not isinstance(confidence_levels, (tuple, list)) or not confidence_levels:
        raise ValueError("Confidence levels must be a non-empty list or tuple.")
    normalized_levels = []
    for level in confidence_levels:
        if isinstance(level, (bool, np.bool_)):
            raise ValueError("Confidence levels must be finite and between 0 and 1.")
        try:
            confidence = float(level)
        except (TypeError, ValueError) as exc:
            raise ValueError("Confidence levels must be finite and between 0 and 1.") from exc
        if not np.isfinite(confidence) or not 0 < confidence < 1:
            raise ValueError("Confidence levels must be finite and between 0 and 1.")
        if confidence in normalized_levels:
            raise ValueError("Confidence levels must be unique.")
        normalized_levels.append(confidence)

    rows = []
    for confidence in normalized_levels:
        estimate = historical_tail_risk(clean, confidence)
        rows.append({
            "Confidence level": confidence,
            "Historical VaR": estimate["Value at Risk"],
            "Historical CVaR": estimate["Conditional Value at Risk"],
            "Tail observations": estimate["Tail observations"],
        })
    return pd.DataFrame(rows).set_index("Confidence level")


def downside_risk_metrics(
    returns: pd.Series,
    annual_target_return: float = 0.0,
) -> dict[str, float]:
    """Calculate annualized downside deviation and a Sortino-style ratio.

    The annual target is converted to an effective monthly target. Downside
    deviation is the root-mean-square of all monthly shortfalls below that
    target, annualized by sqrt(12). The ratio numerator is arithmetic annualized
    excess return. If no observations fall below target, the ratio is NaN
    because downside deviation is zero and the ratio is undefined.
    """
    clean = _validate_periodic_returns(returns)
    if clean.empty:
        raise ValueError("At least one return observation is required.")

    if isinstance(annual_target_return, (bool, np.bool_)):
        raise ValueError("Annual target return must be finite and greater than -100%.")
    try:
        target = float(annual_target_return)
    except (TypeError, ValueError) as exc:
        raise ValueError("Annual target return must be finite and greater than -100%.") from exc
    if not np.isfinite(target) or target <= -1:
        raise ValueError("Annual target return must be finite and greater than -100%.")

    monthly_target = (1.0 + target) ** (1.0 / 12.0) - 1.0
    values = clean.to_numpy(dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        shortfalls = np.minimum(values - monthly_target, 0.0)
        downside_deviation = float(np.sqrt(np.mean(np.square(shortfalls))) * np.sqrt(12.0))
        annualized_excess_return = float((np.mean(values) - monthly_target) * 12.0)
    if not np.isfinite(downside_deviation) or not np.isfinite(annualized_excess_return):
        raise ValueError("Downside-risk calculation exceeds the numeric range.")

    sortino = (
        annualized_excess_return / downside_deviation
        if downside_deviation > 0
        else float("nan")
    )
    return {
        "Annualized downside deviation": downside_deviation,
        "Sortino ratio": float(sortino),
    }


def performance_metrics(
    returns: pd.Series,
    annual_risk_free_rate: float = 0.03,
    annual_target_return: float = 0.0,
) -> dict[str, float]:
    """Compute historical-style summary metrics from a periodic return series."""
    clean = _validate_periodic_returns(returns)
    if len(clean) < 2:
        raise ValueError("At least two return observations are required.")
    if isinstance(annual_risk_free_rate, (bool, np.bool_)):
        raise ValueError("Annual risk-free rate must be finite and greater than -100%.")
    try:
        annual_risk_free_rate = float(annual_risk_free_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError("Annual risk-free rate must be finite and greater than -100%.") from exc
    if not np.isfinite(annual_risk_free_rate) or annual_risk_free_rate <= -1:
        raise ValueError("Annual risk-free rate must be finite and greater than -100%.")
    periods_per_year = 12
    log_growth = float(np.log1p(clean.to_numpy(dtype=float)).sum())
    annualized_log_growth = log_growth * (periods_per_year / len(clean))
    max_log = float(np.log(np.finfo(float).max))
    if log_growth > max_log or annualized_log_growth > max_log:
        raise ValueError("Annualized return calculation exceeds the numeric range.")
    annualized_return = float(np.expm1(annualized_log_growth))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        periodic_volatility = float(clean.std(ddof=1))
        annualized_volatility = float(periodic_volatility * np.sqrt(periods_per_year))
        monthly_rf = (1 + annual_risk_free_rate) ** (1 / periods_per_year) - 1
        excess = clean - monthly_rf
        sharpe = (
            float((excess.mean() / periodic_volatility) * np.sqrt(periods_per_year))
            if periodic_volatility > 0
            else float("nan")
        )
    if not np.isfinite([periodic_volatility, annualized_volatility]).all() or (
        not np.isnan(sharpe) and not np.isfinite(sharpe)
    ):
        raise ValueError("Performance metric calculation exceeds the numeric range.")
    tail_risk = historical_tail_risk(clean, confidence_level=0.95)
    downside_risk = downside_risk_metrics(clean, annual_target_return=annual_target_return)
    return {
        "Annualized return": float(annualized_return),
        "Annualized volatility": annualized_volatility,
        "Maximum drawdown": max_drawdown(clean),
        "Maximum drawdown duration (periods)": max_drawdown_duration(clean),
        "Sharpe-style ratio": sharpe,
        "Cumulative return": float(np.expm1(log_growth)),
        "Historical VaR (95%)": tail_risk["Value at Risk"],
        "Historical CVaR (95%)": tail_risk["Conditional Value at Risk"],
        "Historical tail observations (95%)": tail_risk["Tail observations"],
        "Annualized downside deviation": downside_risk["Annualized downside deviation"],
        "Sortino ratio": downside_risk["Sortino ratio"],
    }


def apply_one_period_shock(weights: dict[str, float], shocks: dict[str, float]) -> float:
    """Compute illustrative one-period portfolio impact from asset-class shocks."""
    validate_weights(weights)
    if set(shocks) != set(ASSET_CLASSES):
        raise ValueError(f"Shocks must include exactly: {', '.join(ASSET_CLASSES)}")
    numeric_shocks = {}
    for asset in ASSET_CLASSES:
        value = shocks[asset]
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("Shock returns must be numeric, finite, and cannot be below -100%.")
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Shock returns must be numeric, finite, and cannot be below -100%."
            ) from exc
        if not np.isfinite(numeric_value) or numeric_value < -1:
            raise ValueError("Shock returns must be numeric, finite, and cannot be below -100%.")
        numeric_shocks[asset] = numeric_value
    return float(sum(float(weights[a]) * numeric_shocks[a] for a in ASSET_CLASSES))


def compare_stress_scenarios(
    weights: dict[str, float],
    scenarios: dict[str, dict[str, float]],
    portfolio_value: float | None = None,
) -> pd.DataFrame:
    """Compare named one-period stress cases for one portfolio allocation."""
    if not isinstance(scenarios, dict) or not scenarios:
        raise ValueError("At least one named stress scenario is required.")
    if any(not isinstance(name, str) or not name.strip() for name in scenarios):
        raise ValueError("Stress scenario names must be non-empty strings.")
    impacts = {
        name.strip(): apply_one_period_shock(weights, shocks)
        for name, shocks in scenarios.items()
    }
    result = pd.DataFrame.from_dict(impacts, orient="index", columns=["Portfolio impact"])
    result.index.name = "Stress scenario"
    if portfolio_value is not None:
        if isinstance(portfolio_value, (bool, np.bool_)):
            raise ValueError("Portfolio value must be finite and greater than zero.")
        try:
            value = float(portfolio_value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Portfolio value must be finite and greater than zero.") from exc
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Portfolio value must be finite and greater than zero.")
        result["Estimated change"] = result["Portfolio impact"] * value
        result["Value after shock"] = value + result["Estimated change"]
    return result


def stress_path_analysis(
    weights: dict[str, float],
    shocks_by_period: list[dict[str, float]],
    starting_value: float = 1.0,
) -> pd.DataFrame:
    """Compound an ordered sequence of asset shocks and track portfolio drawdown."""
    if not isinstance(shocks_by_period, list) or not shocks_by_period:
        raise ValueError("At least one period of stress shocks is required.")
    returns = [apply_one_period_shock(weights, shocks) for shocks in shocks_by_period]
    wealth = portfolio_wealth_path(pd.Series(returns), starting_value=starting_value)
    drawdown = wealth / wealth.cummax() - 1
    return pd.DataFrame(
        {
            "Period return": [np.nan, *returns],
            "Portfolio value": wealth.to_numpy(dtype=float),
            "Drawdown": drawdown.to_numpy(dtype=float),
        },
        index=pd.Index(range(len(wealth)), name="Period"),
    )


def allocation_summary(
    weights: dict[str, float],
    asset_returns: pd.DataFrame,
    annual_rf: float = 0.03,
    annual_target_return: float = 0.0,
) -> dict[str, float]:
    return performance_metrics(
        portfolio_returns(asset_returns, weights),
        annual_rf,
        annual_target_return,
    )

def portfolio_contributions(asset_returns: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Return each asset class's weighted periodic contribution to portfolio return.

    The contribution columns sum to the portfolio return for each period. Values
    are decimal returns (for example, 0.01 means one percentage point).
    """
    validate_weights(weights)
    if not isinstance(asset_returns, pd.DataFrame):
        raise ValueError("Asset returns must be provided as a pandas DataFrame.")
    duplicate_assets = [
        asset for asset in ASSET_CLASSES
        if int((asset_returns.columns == asset).sum()) > 1
    ]
    if duplicate_assets:
        raise ValueError(
            f"Duplicate asset return columns: {', '.join(duplicate_assets)}"
        )
    missing = set(ASSET_CLASSES) - set(asset_returns.columns)
    if missing:
        raise ValueError(f"Missing asset return columns: {', '.join(sorted(missing))}")
    clean_asset_returns = _validate_periodic_returns(asset_returns[ASSET_CLASSES])
    weight_series = pd.Series(weights, dtype=float).reindex(ASSET_CLASSES)
    contributions = clean_asset_returns.mul(weight_series, axis=1)
    contributions.columns.name = "Asset class"
    return contributions

def portfolio_risk_contributions(
    asset_returns: pd.DataFrame,
    weights: dict[str, float],
    periods_per_year: int = 12,
) -> pd.DataFrame:
    """Decompose annualized portfolio volatility into asset-class contributions.

    Uses the Euler decomposition of portfolio standard deviation. Component
    contributions add to total annualized volatility; negative components are
    possible and indicate that an asset reduced risk through sample covariance.
    """
    validate_weights(weights)
    if not isinstance(asset_returns, pd.DataFrame):
        raise ValueError("Asset returns must be provided as a pandas DataFrame.")
    if (
        isinstance(periods_per_year, (bool, np.bool_))
        or not isinstance(periods_per_year, (int, np.integer))
        or periods_per_year < 1
    ):
        raise ValueError("Periods per year must be a positive integer.")

    duplicate_assets = [
        asset for asset in ASSET_CLASSES
        if int((asset_returns.columns == asset).sum()) > 1
    ]
    if duplicate_assets:
        raise ValueError(
            f"Duplicate asset return columns: {', '.join(duplicate_assets)}"
        )
    missing = set(ASSET_CLASSES) - set(asset_returns.columns)
    if missing:
        raise ValueError(f"Missing asset return columns: {', '.join(sorted(missing))}")

    clean = _validate_periodic_returns(asset_returns[ASSET_CLASSES])
    if len(clean) < 2:
        raise ValueError("At least two return observations are required for risk contributions.")

    covariance = clean.cov().to_numpy(dtype=float)
    weight_vector = np.array([float(weights[asset]) for asset in ASSET_CLASSES])
    portfolio_variance = float(weight_vector @ covariance @ weight_vector)
    if not np.isfinite(portfolio_variance) or portfolio_variance <= 0:
        raise ValueError("Portfolio volatility must be positive and finite for risk contributions.")

    annualization = float(np.sqrt(periods_per_year))
    periodic_volatility = float(np.sqrt(portfolio_variance))
    annualized_volatility = periodic_volatility * annualization
    marginal = (covariance @ weight_vector) / periodic_volatility * annualization
    component = weight_vector * marginal
    share = component / annualized_volatility
    if not np.isfinite(np.concatenate((marginal, component, share))).all():
        raise ValueError("Risk contribution calculation exceeds the numeric range.")

    return pd.DataFrame(
        {
            "Portfolio weight": weight_vector,
            "Marginal contribution to annualized volatility": marginal,
            "Component contribution to annualized volatility": component,
            "Share of total volatility": share,
        },
        index=pd.Index(ASSET_CLASSES, name="Asset class"),
    )


def diversification_ratio(asset_returns: pd.DataFrame, weights: dict[str, float]) -> float:
    """Compare weighted standalone volatility with total portfolio volatility."""
    validate_weights(weights)
    if not isinstance(asset_returns, pd.DataFrame):
        raise ValueError("Asset returns must be provided as a pandas DataFrame.")
    missing = set(ASSET_CLASSES) - set(asset_returns.columns)
    if missing:
        raise ValueError(f"Missing asset return columns: {', '.join(sorted(missing))}")
    clean = _validate_periodic_returns(asset_returns[ASSET_CLASSES])
    if len(clean) < 2:
        raise ValueError("At least two return observations are required for diversification ratio.")
    standalone = clean.std(ddof=1).reindex(ASSET_CLASSES).to_numpy(dtype=float)
    weight_vector = np.array([float(weights[asset]) for asset in ASSET_CLASSES])
    weighted_standalone = float(weight_vector @ standalone)
    covariance = clean.cov().to_numpy(dtype=float)
    portfolio_variance = float(weight_vector @ covariance @ weight_vector)
    if not np.isfinite(portfolio_variance) or portfolio_variance <= 0:
        raise ValueError("Portfolio volatility must be positive and finite for diversification ratio.")
    ratio = weighted_standalone / np.sqrt(portfolio_variance)
    if not np.isfinite(ratio):
        raise ValueError("Diversification ratio calculation exceeds the numeric range.")
    return float(ratio)


def portfolio_wealth_path(returns: pd.Series, starting_value: float = 1.0) -> pd.Series:
    """Return starting capital followed by each period's compounded portfolio value.

    The first element is the initial value before any return is applied. Subsequent
    elements are end-of-period values, so the output always has one more point than
    the input return series.
    """
    clean = _validate_periodic_returns(returns)
    if clean.empty:
        raise ValueError("At least one return observation is required.")

    try:
        initial_value = float(starting_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Starting portfolio value must be finite and greater than zero.") from exc
    if not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError("Starting portfolio value must be finite and greater than zero.")

    # Finite inputs can still overflow when compounded or scaled by starting capital.
    with np.errstate(over="ignore", invalid="ignore"):
        period_growth = (1.0 + clean).cumprod().to_numpy(dtype=float)
        values = initial_value * np.concatenate(([1.0], period_growth))
    if not np.isfinite(values).all():
        raise ValueError("Portfolio wealth path exceeds the numeric range; reduce returns or starting value.")

    return pd.Series(
        values,
        index=pd.RangeIndex(len(values), name="Period"),
        name="Portfolio value",
    )
