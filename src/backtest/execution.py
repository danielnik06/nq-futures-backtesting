"""Execution and exit logic shared by all strategy models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from src.config import BacktestConfig, RiskConfig
from src.models.schemas import Direction, Signal


ExitReason = Literal["stop", "target", "time_stop", "session_close", "end_of_data"]


@dataclass(frozen=True)
class FillResult:
    """Result of executing or exiting a trade."""

    price: float
    reason: ExitReason | str
    timestamp: pd.Timestamp


def apply_entry_slippage(price: float, direction: Direction, risk: RiskConfig) -> float:
    """Apply directional entry slippage."""

    if direction == "long":
        return price + risk.slippage_points_per_side
    return price - risk.slippage_points_per_side


def apply_exit_slippage(price: float, direction: Direction, risk: RiskConfig) -> float:
    """Apply directional exit slippage."""

    if direction == "long":
        return price - risk.slippage_points_per_side
    return price + risk.slippage_points_per_side


def validate_signal(signal: Signal, backtest: BacktestConfig) -> str | None:
    """Return a skipped reason if the signal cannot be executed."""

    if signal.direction not in {"long", "short"}:
        return "invalid_direction"

    risk_points = abs(signal.entry_price - signal.stop_price)
    if risk_points < backtest.min_stop_distance_points:
        return "stop_too_close"
    if risk_points > backtest.max_stop_distance_points:
        return "stop_too_wide"

    if signal.direction == "long" and not signal.stop_price < signal.entry_price < signal.target_price:
        return "invalid_long_prices"

    if signal.direction == "short" and not signal.target_price < signal.entry_price < signal.stop_price:
        return "invalid_short_prices"

    return None


def resolve_stop_target_hit(
    bar: pd.Series,
    signal: Signal,
    timestamp: pd.Timestamp,
    backtest: BacktestConfig,
) -> FillResult | None:
    """Resolve stop/target hits inside one OHLC bar."""

    high = float(bar["high"])
    low = float(bar["low"])

    if signal.direction == "long":
        hit_stop = low <= signal.stop_price
        hit_target = high >= signal.target_price
    else:
        hit_stop = high >= signal.stop_price
        hit_target = low <= signal.target_price

    if hit_stop and hit_target:
        if backtest.stop_target_same_bar_policy == "target_first":
            return FillResult(signal.target_price, "target", timestamp)
        return FillResult(signal.stop_price, "stop", timestamp)

    if hit_stop:
        return FillResult(signal.stop_price, "stop", timestamp)

    if hit_target:
        return FillResult(signal.target_price, "target", timestamp)

    return None
