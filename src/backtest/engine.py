"""Bar-by-bar backtest runner."""

from __future__ import annotations

import pandas as pd

from src.backtest.execution import apply_entry_slippage, apply_exit_slippage, resolve_stop_target_hit, validate_signal
from src.config import AppConfig, DEFAULT_CONFIG
from src.models.schemas import Signal, TRADE_COLUMNS, TradeRecord
from src.utils import bar_close_timestamp


def run_backtest(
    bars: pd.DataFrame,
    signals: list[Signal],
    config: AppConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """Run a deterministic one-trade-at-a-time backtest for standardized signals."""

    trades: list[TradeRecord] = []
    if not signals:
        return pd.DataFrame(columns=TRADE_COLUMNS)

    bars = bars.sort_index()
    sorted_signals = sorted(signals, key=lambda signal: signal.timestamp)
    blocked_until: pd.Timestamp | None = None

    for signal in sorted_signals:
        skipped_reason = validate_signal(signal, config.backtest)
        if skipped_reason is not None:
            trades.append(_skipped_trade(signal, skipped_reason))
            continue

        if blocked_until is not None and signal.timestamp <= blocked_until and config.risk.one_trade_at_a_time:
            trades.append(_skipped_trade(signal, "trade_already_open"))
            continue

        if config.backtest.require_entry_before_cutoff and not _entry_allowed(signal.timestamp, config):
            trades.append(_skipped_trade(signal, "entry_after_cutoff"))
            continue

        if signal.timestamp not in bars.index:
            trades.append(_skipped_trade(signal, "timestamp_not_in_bars"))
            continue

        entry_time = signal.timestamp
        entry_price = apply_entry_slippage(signal.entry_price, signal.direction, config.risk)
        entry_position = bars.index.get_loc(signal.timestamp)
        if isinstance(entry_position, slice):
            entry_position = entry_position.stop - 1
        future_bars = bars.iloc[int(entry_position) + 1 :]
        exit_recorded = False

        for timestamp, bar in future_bars.iterrows():
            bars_held = _bars_between(entry_time, timestamp, config)
            exit_fill = resolve_stop_target_hit(bar, signal, timestamp, config.backtest)
            is_hard_flat = _bar_closes_at_or_after(timestamp, config.market.hard_flat_time, config)

            if exit_fill is None and bars_held >= config.backtest.time_stop_bars:
                exit_fill = _market_close_fill(bar, signal, timestamp, "time_stop")

            if exit_fill is None and config.backtest.force_exit_at_hard_flat and is_hard_flat:
                exit_fill = _market_close_fill(bar, signal, timestamp, "session_close")

            if exit_fill is None:
                continue

            exit_price = apply_exit_slippage(exit_fill.price, signal.direction, config.risk)
            trades.append(
                _completed_trade(
                    signal=signal,
                    entry_time=entry_time,
                    exit_time=timestamp,
                    entry_price=entry_price,
                    exit_price=exit_price,
                    exit_reason=exit_fill.reason,
                    bars_held=bars_held,
                    config=config,
                )
            )
            blocked_until = timestamp
            exit_recorded = True
            break

        if not exit_recorded:
            final_timestamp = bars.index[-1]
            final_bar = bars.iloc[-1]
            final_price = apply_exit_slippage(float(final_bar["close"]), signal.direction, config.risk)
            trades.append(
                _completed_trade(
                    signal=signal,
                    entry_time=entry_time,
                    exit_time=final_timestamp,
                    entry_price=entry_price,
                    exit_price=final_price,
                    exit_reason="end_of_data",
                    bars_held=_bars_between(entry_time, final_timestamp, config),
                    config=config,
                )
            )
            blocked_until = final_timestamp

    return pd.DataFrame([trade.__dict__ for trade in trades], columns=TRADE_COLUMNS)


def _market_close_fill(bar: pd.Series, signal: Signal, timestamp: pd.Timestamp, reason: str):
    from src.backtest.execution import FillResult

    return FillResult(float(bar["close"]), reason, timestamp)


def _entry_allowed(timestamp: pd.Timestamp, config: AppConfig) -> bool:
    entry_close = bar_close_timestamp(timestamp, config.market.bar_interval_minutes)
    entry_clock = entry_close.strftime("%H:%M")
    if config.market.entry_cutoff_inclusive:
        return entry_clock <= config.market.entry_cutoff
    return entry_clock < config.market.entry_cutoff


def _bar_closes_at_or_after(timestamp: pd.Timestamp, cutoff: str, config: AppConfig) -> bool:
    close_time = bar_close_timestamp(timestamp, config.market.bar_interval_minutes)
    return close_time.strftime("%H:%M") >= cutoff


def _bars_between(entry_time: pd.Timestamp, current_time: pd.Timestamp, config: AppConfig) -> int:
    elapsed = current_time - entry_time
    return max(0, int(elapsed / pd.Timedelta(minutes=config.market.bar_interval_minutes)))


def _skipped_trade(signal: Signal, reason: str) -> TradeRecord:
    return TradeRecord(
        date=str(signal.timestamp.date()),
        entry_time=None,
        exit_time=None,
        model_name=signal.model_name,
        direction=signal.direction,
        trigger_details=signal.setup_name,
        entry_price=signal.entry_price,
        stop_price=signal.stop_price,
        target_price=signal.target_price,
        exit_price=None,
        exit_reason=None,
        bars_held=0,
        gross_points=0.0,
        net_points=0.0,
        pnl_dollars=0.0,
        r_multiple=None,
        skipped_reason=reason,
        metadata=signal.metadata,
    )


def _completed_trade(
    signal: Signal,
    entry_time: pd.Timestamp,
    exit_time: pd.Timestamp,
    entry_price: float,
    exit_price: float,
    exit_reason: str,
    bars_held: int,
    config: AppConfig,
) -> TradeRecord:
    direction_multiplier = 1 if signal.direction == "long" else -1
    gross_points = (exit_price - entry_price) * direction_multiplier
    commission_points = config.risk.commission_round_turn / config.risk.nq_point_value
    net_points = gross_points - commission_points
    risk_points = abs(entry_price - signal.stop_price)
    pnl_dollars = net_points * config.risk.nq_point_value * config.risk.contracts
    r_multiple = net_points / risk_points if risk_points else None

    return TradeRecord(
        date=str(entry_time.date()),
        entry_time=entry_time,
        exit_time=exit_time,
        model_name=signal.model_name,
        direction=signal.direction,
        trigger_details=signal.setup_name,
        entry_price=entry_price,
        stop_price=signal.stop_price,
        target_price=signal.target_price,
        exit_price=exit_price,
        exit_reason=exit_reason,
        bars_held=bars_held,
        gross_points=gross_points,
        net_points=net_points,
        pnl_dollars=pnl_dollars,
        r_multiple=r_multiple,
        skipped_reason=None,
        metadata=signal.metadata,
    )
