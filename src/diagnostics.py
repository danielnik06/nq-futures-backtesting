"""Diagnostics for understanding model behavior before rule changes."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.backtest.engine import run_backtest
from src.backtest.metrics import summarize_trades
from src.config import AppConfig, DEFAULT_CONFIG
from src.models import ict_model, sd_model
from src.models.common import (
    SessionCache,
    calculate_liquidity_levels,
    calculate_sr_levels,
    clean_bars,
    close_before_cutoff,
    first_blocking_price,
    timestamp_for,
)
from src.models.schemas import Signal, signals_to_frame


def combine_trades_and_signals(trades: pd.DataFrame, signals: list[Signal]) -> pd.DataFrame:
    """Join trade outcomes to signal metadata by row order."""

    signal_frame = signals_to_frame(signals).reset_index(drop=True)
    trade_frame = trades.reset_index(drop=True).copy()
    metadata = pd.json_normalize(signal_frame["metadata"]).add_prefix("meta_")
    signal_core = signal_frame.drop(columns=["metadata"]).add_prefix("signal_")
    return pd.concat([trade_frame, signal_core, metadata], axis=1)


def save_trade_diagnostics(
    model_name: str,
    trades: pd.DataFrame,
    signals: list[Signal],
    output_dir: str | Path,
) -> pd.DataFrame:
    """Save trade-level diagnostic tables for one model."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    combined = combine_trades_and_signals(trades, signals)
    combined.to_csv(destination / f"{model_name}_trade_review.csv", index=False)

    executed = combined[combined["skipped_reason"].isna()].copy()
    if executed.empty:
        return combined

    _summary_by(executed, ["exit_reason"]).to_csv(destination / f"{model_name}_by_exit_reason.csv", index=False)
    _summary_by(executed, ["direction"]).to_csv(destination / f"{model_name}_by_direction.csv", index=False)
    _summary_by(executed, ["signal_setup_name"]).to_csv(destination / f"{model_name}_by_setup.csv", index=False)

    if "meta_blocking_price" in executed.columns:
        executed["had_target_override"] = executed["meta_blocking_price"].notna()
        _summary_by(executed, ["had_target_override"]).to_csv(
            destination / f"{model_name}_by_target_override.csv",
            index=False,
        )

    if "entry_time" in executed.columns:
        entry_times = pd.to_datetime(executed["entry_time"], utc=True, errors="coerce")
        executed["entry_15m_bucket"] = entry_times.dt.floor("15min").dt.strftime("%H:%M")
        _summary_by(executed, ["entry_15m_bucket"]).to_csv(destination / f"{model_name}_by_entry_time.csv", index=False)

    executed.sort_values("pnl_dollars").head(25).to_csv(destination / f"{model_name}_worst_25.csv", index=False)
    executed.sort_values("pnl_dollars", ascending=False).head(25).to_csv(
        destination / f"{model_name}_best_25.csv",
        index=False,
    )
    return combined


def slippage_sensitivity(
    bars: pd.DataFrame,
    model_signals: dict[str, list[Signal]],
    config: AppConfig = DEFAULT_CONFIG,
    slippage_values: Iterable[float] = (0.0, 0.5, 1.0, 2.0),
) -> pd.DataFrame:
    """Backtest fixed signal sets under different slippage assumptions."""

    rows = []
    for slippage in slippage_values:
        risk = replace(config.risk, slippage_points_per_side=float(slippage))
        test_config = replace(config, risk=risk)
        for model_name, signals in model_signals.items():
            trades = run_backtest(bars, signals, test_config)
            summary = summarize_trades(trades)
            rows.append({"slippage_points_per_side": slippage, "model_name": model_name, **summary})
    return pd.DataFrame(rows)


def supply_demand_funnel(
    df: pd.DataFrame,
    config: AppConfig = DEFAULT_CONFIG,
    params: sd_model.SupplyDemandParams = sd_model.SupplyDemandParams(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return day-level and summary diagnostics for S&D zone generation/trading."""

    bars = clean_bars(df)
    cache = SessionCache.build(bars, config.market)
    rows = []

    for day in cache.trading_days:
        active_zones = sd_model._initial_daily_zones(day, params, cache)
        session = cache.ny_am(day)
        if session.empty:
            continue

        sr_levels = [
            level
            for level in calculate_sr_levels(bars, day, config.market, include_opening_range=True, cache=cache)
            if level.label not in {"PMH", "PML"}
        ]

        sd_model._initialize_zone_location(active_zones, session.iloc[0])
        first_touch_time = timestamp_for(day, params.valid_touch_start, config.market)
        skip_until_idx = 0

        row = {
            "date": str(day),
            "pre_session_active_zones": len(active_zones),
            "started_inside_zone": sum(1 for zone in active_zones if zone.inside),
            "intraday_zones_added": 0,
            "zones_invalidated": 0,
            "zone_touches": 0,
            "confirmations": 0,
            "failed_confirmations": 0,
            "invalid_stop_distance": 0,
            "target_too_close": 0,
            "trades": 0,
        }

        invalidated_ids: set[str] = set()
        known_zone_ids = {zone.zone_id for zone in active_zones}

        for idx in range(len(session)):
            timestamp = session.index[idx]
            bar = session.iloc[idx]

            sd_model._invalidate_zones(active_zones, bar)
            for zone in active_zones:
                if zone.invalidated and zone.zone_id not in invalidated_ids:
                    invalidated_ids.add(zone.zone_id)
                    row["zones_invalidated"] += 1

            sd_model._update_zone_departure(active_zones, bar)

            if idx < skip_until_idx or timestamp < first_touch_time or idx >= len(session) - 1:
                _track_new_sd_zones(active_zones, session, idx, params, known_zone_ids, row)
                continue

            confirm_time = session.index[idx + 1]
            if not close_before_cutoff(confirm_time, config.market):
                _track_new_sd_zones(active_zones, session, idx, params, known_zone_ids, row)
                continue

            touched_zone = sd_model._select_touched_zone(active_zones, bar)
            if touched_zone is None:
                _track_new_sd_zones(active_zones, session, idx, params, known_zone_ids, row)
                continue

            row["zone_touches"] += 1
            touched_zone.inside = True
            skip_until_idx = idx + 2

            confirm_bar = session.iloc[idx + 1]
            direction = sd_model._direction_for_zone(touched_zone)
            if not sd_model._confirmed(direction, bar, confirm_bar):
                row["failed_confirmations"] += 1
                _track_new_sd_zones(active_zones, session, idx, params, known_zone_ids, row)
                continue

            row["confirmations"] += 1
            entry_price = float(confirm_bar["close"])
            stop_price = sd_model._stop_price(touched_zone, params, direction=direction, entry_price=entry_price)
            stop_distance = abs(entry_price - stop_price)
            if not params.min_stop_points <= stop_distance <= params.max_stop_points:
                row["invalid_stop_distance"] += 1
                _track_new_sd_zones(active_zones, session, idx, params, known_zone_ids, row)
                continue

            target_price = sd_model._target_price(direction, entry_price, stop_distance, params)
            blocking_price = first_blocking_price(
                entry_price,
                target_price,
                sd_model._blocking_prices(active_zones, sr_levels, touched_zone),
            )
            if blocking_price is not None and abs(blocking_price - entry_price) < params.min_target_r * stop_distance:
                row["target_too_close"] += 1
                _track_new_sd_zones(active_zones, session, idx, params, known_zone_ids, row)
                continue

            touched_zone.traded = True
            row["trades"] += 1
            _track_new_sd_zones(active_zones, session, idx, params, known_zone_ids, row)

        rows.append(row)

    day_frame = pd.DataFrame(rows)
    summary = _funnel_summary(day_frame)
    return day_frame, summary


def ict_funnel(
    df: pd.DataFrame,
    config: AppConfig = DEFAULT_CONFIG,
    params: ict_model.ICTParams = ict_model.ICTParams(),
    precomputed: ict_model.ICTPrecomputed | None = None,
    progress_interval_days: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return day-level and summary diagnostics for the ICT state machine."""

    context = precomputed or ict_model.build_ict_precomputed(df, config, params)
    bars = context.bars
    cache = context.cache

    rows = []
    all_days = cache.trading_days
    started_at = time.perf_counter()
    for day_idx, day in enumerate(all_days):
        ict_model._print_progress("ICT funnel", day_idx, len(all_days), started_at, progress_interval_days)

        levels = context.liquidity_levels_by_day.get(day, [])
        bias_result = (
            ict_model._determine_daily_bias(day, levels, cache, params, context.swings)
            if len(levels) >= 4
            else None
        )
        bias = bias_result.bias if bias_result is not None else None
        session = cache.ny_am(day)

        row = {
            "date": str(day),
            "has_liquidity_levels": len(levels) >= 4,
            "bias": bias,
            "bias_time": bias_result.timestamp if bias_result is not None else pd.NaT,
            "has_bias": bias is not None,
            "aligned_sweeps": 0,
            "htf_taps": 0,
            "htf_tap_timeouts": 0,
            "cisd_events": 0,
            "cisd_timeouts": 0,
            "ifvgs_found": 0,
            "ifvg_missing_after_cisd": 0,
            "ifvg_taps": 0,
            "ifvg_timeouts": 0,
            "invalid_stop_distance": 0,
            "target_too_close": 0,
            "signals": 0,
        }

        if bias is None or session.empty:
            rows.append(row)
            continue

        session_swings = ict_model._known_swing_frame(context.swings.reindex(session.index))
        sequence = ict_model.ICTSequence()
        lookback_start = context.lookback_start_by_day[day]
        htf_candidates = context.htf_candidates_by_day[day]

        for idx in range(len(session)):
            timestamp = session.index[idx]
            bar = session.iloc[idx]
            if not close_before_cutoff(timestamp, config.market):
                break

            if timestamp <= bias_result.timestamp:
                continue

            if sequence.state == "LOOKING_FOR_SWEEP":
                sweep = ict_model._find_intraday_sweep(session, session_swings, idx, levels, bias, params)
                if sweep is not None:
                    row["aligned_sweeps"] += 1
                    sequence = ict_model.ICTSequence(state="LOOKING_FOR_HTF_TAP", sweep=sweep)
                continue

            if sequence.state == "LOOKING_FOR_HTF_TAP":
                assert sequence.sweep is not None
                if idx - sequence.sweep.index > params.htf_tap_timeout_bars:
                    row["htf_tap_timeouts"] += 1
                    sequence = ict_model.ICTSequence()
                    continue

                active_fvgs = ict_model._active_htf_fvgs(
                    htf_candidates,
                    timestamp,
                    lookback_start,
                    context.htf_invalidation_times,
                    params,
                )
                tapped = ict_model._find_htf_tap(active_fvgs, bar, bias)
                if tapped is not None:
                    row["htf_taps"] += 1
                    sequence.state = "LOOKING_FOR_CISD"
                    sequence.htf_fvg = tapped
                    sequence.htf_tap_time = timestamp
                    sequence.htf_tap_index = idx
                continue

            if sequence.state == "LOOKING_FOR_CISD":
                assert sequence.sweep is not None
                assert sequence.htf_tap_index is not None
                if idx - sequence.htf_tap_index > params.cisd_timeout_bars:
                    row["cisd_timeouts"] += 1
                    sequence = ict_model.ICTSequence(state="LOOKING_FOR_HTF_TAP", sweep=sequence.sweep)
                    continue

                if ict_model._is_cisd(session, session_swings, idx, sequence.sweep.index, bias, params):
                    row["cisd_events"] += 1
                    ifvg = ict_model._find_inverted_fvg(
                        context.all_one_min_fvgs,
                        sequence.sweep.timestamp,
                        timestamp,
                        bar,
                        bias,
                    )
                    if ifvg is None:
                        row["ifvg_missing_after_cisd"] += 1
                        sequence = ict_model.ICTSequence()
                        continue

                    row["ifvgs_found"] += 1
                    sequence.cisd_time = timestamp
                    sequence.cisd_index = idx
                    sequence.ifvg = ifvg

                    if params.entry_mode == "cisd_close":
                        direction = "short" if bias == "bearish" else "long"
                        entry_price = float(bar["close"])
                        stop_price = ict_model._stop_price(ifvg, direction, params)
                        stop_distance = abs(entry_price - stop_price)
                        if not params.min_stop_points <= stop_distance <= params.max_stop_points:
                            row["invalid_stop_distance"] += 1
                            sequence = ict_model.ICTSequence()
                            continue

                        _, _, target_too_close = ict_model._target_with_optional_blocking(
                            direction,
                            entry_price,
                            stop_distance,
                            timestamp,
                            levels,
                            htf_candidates,
                            lookback_start,
                            context.htf_invalidation_times,
                            params,
                        )
                        if target_too_close:
                            row["target_too_close"] += 1
                            sequence = ict_model.ICTSequence()
                            continue

                        row["signals"] += 1
                        sequence = ict_model.ICTSequence()
                        continue

                    sequence.state = "LOOKING_FOR_IFVG"
                continue

            if sequence.state == "LOOKING_FOR_IFVG":
                assert sequence.sweep is not None
                assert sequence.htf_fvg is not None
                assert sequence.cisd_index is not None
                assert sequence.ifvg is not None

                if idx - sequence.cisd_index > params.ifvg_timeout_bars:
                    row["ifvg_timeouts"] += 1
                    sequence = ict_model.ICTSequence()
                    continue

                direction = "short" if bias == "bearish" else "long"
                if not ict_model._ifvg_tapped(sequence.ifvg, bar, direction):
                    continue

                row["ifvg_taps"] += 1
                entry_price = float(bar["close"])
                stop_price = ict_model._stop_price(sequence.ifvg, direction, params)
                stop_distance = abs(entry_price - stop_price)
                if not params.min_stop_points <= stop_distance <= params.max_stop_points:
                    row["invalid_stop_distance"] += 1
                    sequence = ict_model.ICTSequence()
                    continue

                _, _, target_too_close = ict_model._target_with_optional_blocking(
                    direction,
                    entry_price,
                    stop_distance,
                    timestamp,
                    levels,
                    htf_candidates,
                    lookback_start,
                    context.htf_invalidation_times,
                    params,
                )
                if target_too_close:
                    row["target_too_close"] += 1
                    sequence = ict_model.ICTSequence()
                    continue

                row["signals"] += 1
                sequence = ict_model.ICTSequence()

        rows.append(row)

    day_frame = pd.DataFrame(rows)
    summary = _funnel_summary(day_frame)
    return day_frame, summary


def plot_trade_examples(
    bars: pd.DataFrame,
    combined_trade_log: pd.DataFrame,
    model_name: str,
    output_dir: str | Path,
    max_plots: int = 12,
    minutes_before: int = 30,
    minutes_after: int = 20,
) -> None:
    """Save close-line trade review charts for a model."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = Path(output_dir) / f"{model_name}_charts"
    destination.mkdir(parents=True, exist_ok=True)

    executed = combined_trade_log[combined_trade_log["skipped_reason"].isna()].copy()
    if executed.empty:
        return

    review_set = pd.concat(
        [
            executed.sort_values("pnl_dollars").head(max_plots // 2),
            executed.sort_values("pnl_dollars", ascending=False).head(max_plots - max_plots // 2),
        ]
    ).drop_duplicates(subset=["entry_time", "exit_time", "model_name", "direction"])

    for plot_idx, (_, trade) in enumerate(review_set.iterrows(), start=1):
        entry_time = pd.Timestamp(trade["entry_time"])
        exit_time = pd.Timestamp(trade["exit_time"])
        start = entry_time - pd.Timedelta(minutes=minutes_before)
        end = exit_time + pd.Timedelta(minutes=minutes_after)
        window = bars[(bars.index >= start) & (bars.index <= end)]
        if window.empty:
            continue

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(window.index, window["close"], color="#1f2937", linewidth=1.2, label="Close")
        ax.vlines(window.index, window["low"], window["high"], color="#9ca3af", linewidth=0.5, alpha=0.6)
        ax.axhline(float(trade["entry_price"]), color="#2563eb", linestyle="-", linewidth=1, label="Entry")
        ax.axhline(float(trade["stop_price"]), color="#dc2626", linestyle="--", linewidth=1, label="Stop")
        ax.axhline(float(trade["target_price"]), color="#16a34a", linestyle="--", linewidth=1, label="Target")
        ax.scatter([entry_time], [float(trade["entry_price"])], color="#2563eb", s=35, zorder=3)
        ax.scatter([exit_time], [float(trade["exit_price"])], color="#f97316", s=35, zorder=3, label="Exit")
        ax.set_title(
            f"{model_name} {trade['date']} {trade['direction']} "
            f"{trade['exit_reason']} R={float(trade['r_multiple']):.2f}"
        )
        ax.set_xlabel("Time")
        ax.set_ylabel("NQ price")
        ax.legend(loc="best")
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(destination / f"{plot_idx:02d}_{trade['date']}_{trade['exit_reason']}.png", dpi=140)
        plt.close(fig)


def _track_new_sd_zones(
    active_zones,
    session: pd.DataFrame,
    idx: int,
    params: sd_model.SupplyDemandParams,
    known_zone_ids: set[str],
    row: dict[str, object],
) -> None:
    before = len(active_zones)
    sd_model._add_intraday_zones(active_zones, session, idx, params)
    for zone in active_zones[before:]:
        if zone.zone_id not in known_zone_ids:
            known_zone_ids.add(zone.zone_id)
            row["intraday_zones_added"] += 1


def _summary_by(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    """Create a compact grouped performance summary."""

    return (
        frame.groupby(group_columns, dropna=False)
        .agg(
            trades=("pnl_dollars", "size"),
            net_pnl=("pnl_dollars", "sum"),
            average_trade=("pnl_dollars", "mean"),
            win_rate=("pnl_dollars", lambda values: float((values > 0).mean())),
            average_r=("r_multiple", "mean"),
            median_r=("r_multiple", "median"),
        )
        .reset_index()
        .sort_values("net_pnl")
    )


def _funnel_summary(day_frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize numeric funnel columns across all days."""

    if day_frame.empty:
        return pd.DataFrame(columns=["metric", "value"])

    rows = [{"metric": "trading_days", "value": len(day_frame)}]
    for column in day_frame.columns:
        if column == "date":
            continue
        if pd.api.types.is_bool_dtype(day_frame[column]):
            rows.append({"metric": column, "value": int(day_frame[column].sum())})
        elif pd.api.types.is_numeric_dtype(day_frame[column]):
            rows.append({"metric": column, "value": float(day_frame[column].sum())})
        elif column == "bias":
            for bias_value, count in day_frame[column].value_counts(dropna=False).items():
                label = "no_bias" if pd.isna(bias_value) else f"bias_{bias_value}"
                rows.append({"metric": label, "value": int(count)})
    return pd.DataFrame(rows)
