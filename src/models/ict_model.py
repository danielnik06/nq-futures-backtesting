"""ICT 2022-inspired model signal generation."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Literal

import pandas as pd

from src.config import AppConfig, DEFAULT_CONFIG
from src.models.common import (
    FVG,
    Level,
    SessionCache,
    calculate_liquidity_levels,
    clean_bars,
    close_before_cutoff,
    detect_fvgs,
    detect_swings,
    first_blocking_price,
    timestamp_for,
)
from src.models.schemas import Direction, Signal


MODEL_NAME = "ict_2022_inspired"
CISD_ENTRY_MODEL_NAME = "ict_cisd_entry"

Bias = Literal["bullish", "bearish"]
EntryMode = Literal["ifvg_tap", "cisd_close"]
State = Literal["LOOKING_FOR_SWEEP", "LOOKING_FOR_HTF_TAP", "LOOKING_FOR_CISD", "LOOKING_FOR_IFVG"]


@dataclass(frozen=True)
class ICTParams:
    """Configurable parameters for the ICT 2022-inspired model."""

    sweep_buffer_points: float = 2.0
    htf_fvg_minutes: int = 15
    htf_fvg_lookback_trading_days: int = 5
    htf_min_gap_points: float = 4.0
    htf_max_gap_points: float = 40.0
    htf_min_body_points: float = 8.0
    htf_min_body_fraction: float = 0.60
    one_min_min_gap_points: float = 2.0
    one_min_max_gap_points: float = 20.0
    one_min_min_body_points: float = 4.0
    one_min_min_body_fraction: float = 0.50
    cisd_min_body_points: float = 8.0
    cisd_min_body_fraction: float = 0.60
    htf_tap_timeout_bars: int = 30
    cisd_timeout_bars: int = 20
    ifvg_timeout_bars: int = 10
    stop_buffer_points: float = 4.0
    min_stop_points: float = 8.0
    max_stop_points: float = 40.0
    target_r: float = 2.0
    min_target_r: float = 1.0
    entry_mode: EntryMode = "ifvg_tap"
    enable_target_blocking: bool = True
    model_name: str = MODEL_NAME


def cisd_entry_params() -> ICTParams:
    """Return the named CISD-close entry variant parameters."""

    return ICTParams(
        entry_mode="cisd_close",
        enable_target_blocking=False,
        model_name=CISD_ENTRY_MODEL_NAME,
    )


@dataclass
class SweepEvent:
    """Liquidity sweep state."""

    timestamp: pd.Timestamp
    index: int
    level_label: str
    level_price: float
    sweep_type: Literal["buy_side", "sell_side"]


@dataclass(frozen=True)
class BiasResult:
    """Daily ICT bias and the timestamp when it became known."""

    bias: Bias
    timestamp: pd.Timestamp


@dataclass
class ICTSequence:
    """State machine values for one ICT setup sequence."""

    state: State = "LOOKING_FOR_SWEEP"
    sweep: SweepEvent | None = None
    htf_fvg: FVG | None = None
    htf_tap_time: pd.Timestamp | None = None
    htf_tap_index: int | None = None
    cisd_time: pd.Timestamp | None = None
    cisd_index: int | None = None
    ifvg: FVG | None = None


@dataclass(frozen=True)
class ICTPrecomputed:
    """Reusable precomputed market structure for ICT signals and diagnostics."""

    bars: pd.DataFrame
    cache: SessionCache
    swings: pd.DataFrame
    all_fifteen: pd.DataFrame
    all_htf_fvgs: list[FVG]
    all_one_min_fvgs: list[FVG]
    htf_invalidation_times: dict[str, pd.Timestamp | None]
    liquidity_levels_by_day: dict[object, list[Level]]
    lookback_start_by_day: dict[object, pd.Timestamp]
    htf_candidates_by_day: dict[object, list[FVG]]


def build_ict_precomputed(
    df: pd.DataFrame,
    config: AppConfig = DEFAULT_CONFIG,
    params: ICTParams = ICTParams(),
) -> ICTPrecomputed:
    """Precompute dataset-wide structures used by the ICT model."""

    bars = clean_bars(df)
    cache = SessionCache.build(bars, config.market)
    swings = detect_swings(bars)
    all_fifteen = _aggregate_15m(bars)
    all_htf_fvgs = sorted(
        detect_fvgs(
            all_fifteen,
            source="15m",
            min_gap=params.htf_min_gap_points,
            max_gap=params.htf_max_gap_points,
            min_body=params.htf_min_body_points,
            min_body_fraction=params.htf_min_body_fraction,
        ),
        key=lambda fvg: fvg.end_time,
        reverse=True,
    )
    all_one_min_fvgs = detect_fvgs(
        bars,
        source="1m",
        min_gap=params.one_min_min_gap_points,
        max_gap=params.one_min_max_gap_points,
        min_body=params.one_min_min_body_points,
        min_body_fraction=params.one_min_min_body_fraction,
    )
    htf_invalidation_times = _compute_fvg_invalidation_times(
        all_htf_fvgs,
        all_fifteen,
        params.htf_fvg_minutes,
    )

    liquidity_levels_by_day: dict[object, list[Level]] = {}
    lookback_start_by_day: dict[object, pd.Timestamp] = {}
    htf_candidates_by_day: dict[object, list[FVG]] = {}
    all_days = cache.trading_days
    interval = pd.Timedelta(minutes=params.htf_fvg_minutes)

    for day_idx, day in enumerate(all_days):
        liquidity_levels_by_day[day] = calculate_liquidity_levels(bars, day, config.market, cache=cache)
        lookback_start = _lookback_start_time(day_idx, all_days, config, params)
        lookback_start_by_day[day] = lookback_start

        session = cache.ny_am(day)
        if session.empty:
            htf_candidates_by_day[day] = []
            continue

        session_start = session.index[0]
        session_end = session.index[-1]
        htf_candidates_by_day[day] = [
            fvg
            for fvg in all_htf_fvgs
            if fvg.end_time >= lookback_start
            and fvg.end_time + interval <= session_end
            and (
                htf_invalidation_times.get(fvg.fvg_id) is None
                or htf_invalidation_times[fvg.fvg_id] > session_start
            )
        ]

    return ICTPrecomputed(
        bars=bars,
        cache=cache,
        swings=swings,
        all_fifteen=all_fifteen,
        all_htf_fvgs=all_htf_fvgs,
        all_one_min_fvgs=all_one_min_fvgs,
        htf_invalidation_times=htf_invalidation_times,
        liquidity_levels_by_day=liquidity_levels_by_day,
        lookback_start_by_day=lookback_start_by_day,
        htf_candidates_by_day=htf_candidates_by_day,
    )


def generate_signals(
    df: pd.DataFrame,
    config: AppConfig = DEFAULT_CONFIG,
    params: ICTParams = ICTParams(),
    precomputed: ICTPrecomputed | None = None,
    progress_interval_days: int = 0,
) -> list[Signal]:
    """Generate ICT 2022-inspired trade candidates from 1-minute bars."""

    context = precomputed or build_ict_precomputed(df, config, params)
    bars = context.bars
    cache = context.cache
    all_days = cache.trading_days

    signals: list[Signal] = []
    started_at = time.perf_counter()
    for day_idx, day in enumerate(all_days):
        _print_progress("ICT signals", day_idx, len(all_days), started_at, progress_interval_days)

        levels = context.liquidity_levels_by_day.get(day, [])
        if len(levels) < 4:
            continue

        bias_result = _determine_daily_bias(day, levels, cache, params, context.swings)
        if bias_result is None:
            continue
        bias = bias_result.bias

        session = cache.ny_am(day)
        if session.empty:
            continue

        session_swings = _known_swing_frame(context.swings.reindex(session.index))
        sequence = ICTSequence()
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
                sweep = _find_intraday_sweep(session, session_swings, idx, levels, bias, params)
                if sweep is not None:
                    sequence = ICTSequence(state="LOOKING_FOR_HTF_TAP", sweep=sweep)
                continue

            if sequence.state == "LOOKING_FOR_HTF_TAP":
                assert sequence.sweep is not None
                if idx - sequence.sweep.index > params.htf_tap_timeout_bars:
                    sequence = ICTSequence()
                    continue

                active_fvgs = _active_htf_fvgs(
                    htf_candidates,
                    timestamp,
                    lookback_start,
                    context.htf_invalidation_times,
                    params,
                )
                tapped = _find_htf_tap(active_fvgs, bar, bias)
                if tapped is not None:
                    sequence.state = "LOOKING_FOR_CISD"
                    sequence.htf_fvg = tapped
                    sequence.htf_tap_time = timestamp
                    sequence.htf_tap_index = idx
                continue

            if sequence.state == "LOOKING_FOR_CISD":
                assert sequence.sweep is not None
                assert sequence.htf_tap_index is not None
                if idx - sequence.htf_tap_index > params.cisd_timeout_bars:
                    sequence = ICTSequence(state="LOOKING_FOR_HTF_TAP", sweep=sequence.sweep)
                    continue

                if _is_cisd(session, session_swings, idx, sequence.sweep.index, bias, params):
                    ifvg = _find_inverted_fvg(context.all_one_min_fvgs, sequence.sweep.timestamp, timestamp, bar, bias)
                    if ifvg is None:
                        sequence = ICTSequence()
                        continue
                    sequence.cisd_time = timestamp
                    sequence.cisd_index = idx
                    sequence.ifvg = ifvg

                    if params.entry_mode == "cisd_close":
                        assert sequence.htf_fvg is not None
                        assert sequence.htf_tap_time is not None
                        direction: Direction = "short" if bias == "bearish" else "long"
                        entry_price = float(bar["close"])
                        stop_price = _stop_price(ifvg, direction, params)
                        stop_distance = abs(entry_price - stop_price)
                        if not params.min_stop_points <= stop_distance <= params.max_stop_points:
                            sequence = ICTSequence()
                            continue

                        target_price, blocking_price, target_too_close = _target_with_optional_blocking(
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
                            sequence = ICTSequence()
                            continue

                        signals.append(
                            _build_signal(
                                timestamp=timestamp,
                                day=day,
                                bias=bias,
                                bias_time=bias_result.timestamp,
                                sequence=sequence,
                                ifvg=ifvg,
                                entry_price=entry_price,
                                stop_price=stop_price,
                                target_price=target_price,
                                stop_distance=stop_distance,
                                blocking_price=blocking_price,
                                params=params,
                                setup_name="liquidity_sweep_htf_fvg_cisd_close",
                            )
                        )
                        sequence = ICTSequence()
                        continue

                    sequence.state = "LOOKING_FOR_IFVG"
                continue

            if sequence.state == "LOOKING_FOR_IFVG":
                assert sequence.sweep is not None
                assert sequence.htf_fvg is not None
                assert sequence.htf_tap_time is not None
                assert sequence.cisd_index is not None
                assert sequence.cisd_time is not None
                assert sequence.ifvg is not None

                if idx - sequence.cisd_index > params.ifvg_timeout_bars:
                    sequence = ICTSequence()
                    continue

                direction = "short" if bias == "bearish" else "long"
                if not _ifvg_tapped(sequence.ifvg, bar, direction):
                    continue

                entry_price = float(bar["close"])
                stop_price = _stop_price(sequence.ifvg, direction, params)
                stop_distance = abs(entry_price - stop_price)
                if not params.min_stop_points <= stop_distance <= params.max_stop_points:
                    sequence = ICTSequence()
                    continue

                target_price, blocking_price, target_too_close = _target_with_optional_blocking(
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
                    sequence = ICTSequence()
                    continue

                signals.append(
                    _build_signal(
                        timestamp=timestamp,
                        day=day,
                        bias=bias,
                        bias_time=bias_result.timestamp,
                        sequence=sequence,
                        ifvg=sequence.ifvg,
                        entry_price=entry_price,
                        stop_price=stop_price,
                        target_price=target_price,
                        stop_distance=stop_distance,
                        blocking_price=blocking_price,
                        params=params,
                        setup_name="liquidity_sweep_htf_fvg_cisd_ifvg",
                    )
                )
                sequence = ICTSequence()

    return signals


def generate_cisd_entry_signals(
    df: pd.DataFrame,
    config: AppConfig = DEFAULT_CONFIG,
) -> list[Signal]:
    """Generate signals for the named ICT CISD-close entry variant."""

    return generate_signals(df, config, params=cisd_entry_params())


def _build_signal(
    timestamp: pd.Timestamp,
    day,
    bias: Bias,
    bias_time: pd.Timestamp,
    sequence: ICTSequence,
    ifvg: FVG,
    entry_price: float,
    stop_price: float,
    target_price: float,
    stop_distance: float,
    blocking_price: float | None,
    params: ICTParams,
    setup_name: str,
) -> Signal:
    """Create a standardized ICT signal from a completed setup sequence."""

    assert sequence.sweep is not None
    assert sequence.htf_fvg is not None
    assert sequence.htf_tap_time is not None
    assert sequence.cisd_time is not None

    direction: Direction = "short" if bias == "bearish" else "long"
    return Signal(
        timestamp=timestamp,
        model_name=params.model_name,
        direction=direction,
        entry_price=entry_price,
        stop_price=stop_price,
        target_price=target_price,
        setup_name=setup_name,
        metadata={
            "date": str(day),
            "bias": bias,
            "bias_time": bias_time,
            "sweep_time": sequence.sweep.timestamp,
            "sweep_level": sequence.sweep.level_label,
            "sweep_level_price": sequence.sweep.level_price,
            "htf_fvg_tap_time": sequence.htf_tap_time,
            "htf_fvg_id": sequence.htf_fvg.fvg_id,
            "htf_fvg_type": sequence.htf_fvg.fvg_type,
            "htf_fvg_proximal": sequence.htf_fvg.proximal,
            "htf_fvg_distal": sequence.htf_fvg.distal,
            "cisd_time": sequence.cisd_time,
            "ifvg_id": ifvg.fvg_id,
            "ifvg_type": ifvg.fvg_type,
            "ifvg_proximal": ifvg.proximal,
            "ifvg_distal": ifvg.distal,
            "stop_distance": stop_distance,
            "target_r": abs(target_price - entry_price) / stop_distance,
            "blocking_price": blocking_price,
            "entry_mode": params.entry_mode,
        },
    )


def _target_with_optional_blocking(
    direction: Direction,
    entry_price: float,
    stop_distance: float,
    timestamp: pd.Timestamp,
    levels: list[Level],
    htf_candidates: list[FVG],
    lookback_start: pd.Timestamp,
    htf_invalidation_times: dict[str, pd.Timestamp | None],
    params: ICTParams,
) -> tuple[float, float | None, bool]:
    """Return target, blocking price, and whether the target is too close."""

    target_price = _target_price(direction, entry_price, stop_distance, params)
    blocking_price: float | None = None
    if not params.enable_target_blocking:
        return target_price, blocking_price, False

    active_fvgs = _active_htf_fvgs(
        htf_candidates,
        timestamp,
        lookback_start,
        htf_invalidation_times,
        params,
    )
    blocking_price = first_blocking_price(
        entry_price,
        target_price,
        [fvg.proximal for fvg in active_fvgs] + [level.price for level in levels],
    )
    if blocking_price is not None and abs(blocking_price - entry_price) < params.min_target_r * stop_distance:
        return target_price, blocking_price, True
    if blocking_price is not None:
        target_price = blocking_price
    return target_price, blocking_price, False


def _aggregate_15m(bars: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 1-minute bars into synthetic 15-minute bars."""

    aggregated = bars.resample("15min", label="left", closed="left", origin="start_day").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    return aggregated.dropna(subset=["open", "high", "low", "close"])


def _known_swing_frame(swings: pd.DataFrame) -> pd.DataFrame:
    """Add the latest confirmed swing prices known at each row."""

    output = swings.copy()
    positions = pd.Series(range(len(output)), index=output.index, dtype="float64")
    output["known_swing_high"] = output["high"].where(output["swing_high"]).shift(2).ffill()
    output["known_swing_low"] = output["low"].where(output["swing_low"]).shift(2).ffill()
    output["known_swing_high_pos"] = positions.where(output["swing_high"]).shift(2).ffill()
    output["known_swing_low_pos"] = positions.where(output["swing_low"]).shift(2).ffill()
    return output


def _print_progress(
    label: str,
    day_idx: int,
    total_days: int,
    started_at: float,
    interval_days: int,
) -> None:
    """Print elapsed progress every N trading days."""

    if interval_days <= 0 or day_idx == 0 or day_idx % interval_days != 0:
        return

    elapsed = time.perf_counter() - started_at
    print(f"[{label}] {day_idx}/{total_days} trading days processed in {elapsed:.1f}s", flush=True)


def _determine_daily_bias(
    day,
    levels: list[Level],
    cache: SessionCache,
    params: ICTParams,
    all_swings: pd.DataFrame | None = None,
) -> BiasResult | None:
    """Determine daily bias using sweeps and BOS completed before 10:00.

    ONH/ONL are evaluated as running overnight levels to avoid using the final
    overnight high/low before those levels would have been known. After 09:30,
    the completed overnight high/low are known and used as static liquidity.
    """

    prior_day = cache.previous_rth_date(day)
    if prior_day is None:
        return None

    prior_rth = cache.rth(prior_day)
    overnight = cache.overnight(day)
    session = cache.ny_am(day)
    bias_cutoff = timestamp_for(day, "10:00", cache.market)
    early_session = session[session.index < bias_cutoff]
    scan = pd.concat([prior_rth, overnight, early_session]).sort_index()
    if len(scan) < 10:
        return None

    pdh = _level_price(levels, "PDH")
    pdl = _level_price(levels, "PDL")
    onh = _level_price(levels, "ONH")
    onl = _level_price(levels, "ONL")
    if pdh is None or pdl is None or onh is None or onl is None:
        return None

    if all_swings is None:
        scan_swings = _known_swing_frame(detect_swings(scan))
    else:
        scan_swings = _known_swing_frame(all_swings.reindex(scan.index))
    running_onh = overnight["high"].cummax().shift(1)
    running_onl = overnight["low"].cummin().shift(1)
    events: list[BiasResult] = []
    earliest_event_time: pd.Timestamp | None = None
    session_open = timestamp_for(day, "09:30", cache.market)

    for idx in range(1, len(scan) - 1):
        timestamp = scan.index[idx]
        if timestamp >= bias_cutoff:
            break
        if earliest_event_time is not None and timestamp >= earliest_event_time:
            break

        bar = scan.iloc[idx]
        next_bar = scan.iloc[idx + 1]
        if timestamp < session_open:
            if timestamp not in running_onh.index:
                continue
            known_onh = running_onh.loc[timestamp]
            known_onl = running_onl.loc[timestamp]
            if pd.isna(known_onh) or pd.isna(known_onl):
                continue
            buy_levels = {"PDH": pdh, "running_ONH": float(known_onh)}
            sell_levels = {"PDL": pdl, "running_ONL": float(known_onl)}
        else:
            buy_levels = {"PDH": pdh, "ONH": onh}
            sell_levels = {"PDL": pdl, "ONL": onl}

        buy_level = _confirmed_buy_side_sweep(
            bar,
            next_bar,
            buy_levels,
            params,
        )
        if buy_level is not None:
            bos_idx = _first_bos_after_sweep(scan, scan_swings, idx + 1, "bearish", bias_cutoff)
            if bos_idx is not None:
                event = BiasResult("bearish", scan.index[bos_idx])
                events.append(event)
                if earliest_event_time is None or event.timestamp < earliest_event_time:
                    earliest_event_time = event.timestamp

        sell_level = _confirmed_sell_side_sweep(
            bar,
            next_bar,
            sell_levels,
            params,
        )
        if sell_level is not None:
            bos_idx = _first_bos_after_sweep(scan, scan_swings, idx + 1, "bullish", bias_cutoff)
            if bos_idx is not None:
                event = BiasResult("bullish", scan.index[bos_idx])
                events.append(event)
                if earliest_event_time is None or event.timestamp < earliest_event_time:
                    earliest_event_time = event.timestamp

    if not events:
        return None

    first_timestamp = min(event.timestamp for event in events)
    first_events = [event for event in events if event.timestamp == first_timestamp]
    if len({event.bias for event in first_events}) > 1:
        return None

    return first_events[0]


def _confirmed_buy_side_sweep(
    bar: pd.Series,
    next_bar: pd.Series,
    levels: dict[str, float],
    params: ICTParams,
) -> tuple[str, float] | None:
    """Detect a buy-side sweep confirmed by same or next bar close."""

    for label, price in levels.items():
        if float(bar["high"]) >= price + params.sweep_buffer_points and (
            float(bar["close"]) < price or float(next_bar["close"]) < price
        ):
            return label, price
    return None


def _confirmed_sell_side_sweep(
    bar: pd.Series,
    next_bar: pd.Series,
    levels: dict[str, float],
    params: ICTParams,
) -> tuple[str, float] | None:
    """Detect a sell-side sweep confirmed by same or next bar close."""

    for label, price in levels.items():
        if float(bar["low"]) <= price - params.sweep_buffer_points and (
            float(bar["close"]) > price or float(next_bar["close"]) > price
        ):
            return label, price
    return None


def _first_bos_after_sweep(
    bars: pd.DataFrame,
    swings: pd.DataFrame,
    confirmed_idx: int,
    bias: Bias,
    cutoff: pd.Timestamp,
) -> int | None:
    """Return the index of the first BOS after a confirmed sweep."""

    for idx in range(confirmed_idx + 1, len(bars)):
        if bars.index[idx] >= cutoff:
            break

        bar = bars.iloc[idx]
        if bias == "bearish":
            swing_pos = swings["known_swing_low_pos"].iloc[idx]
            swing_price = swings["known_swing_low"].iloc[idx]
            if pd.notna(swing_pos) and swing_pos > confirmed_idx and float(bar["close"]) < float(swing_price):
                return idx
        else:
            swing_pos = swings["known_swing_high_pos"].iloc[idx]
            swing_price = swings["known_swing_high"].iloc[idx]
            if pd.notna(swing_pos) and swing_pos > confirmed_idx and float(bar["close"]) > float(swing_price):
                return idx
    return None


def _find_intraday_sweep(
    session: pd.DataFrame,
    swings: pd.DataFrame,
    idx: int,
    levels: list[Level],
    bias: Bias,
    params: ICTParams,
) -> SweepEvent | None:
    """Find a session sweep aligned with daily bias."""

    bar = session.iloc[idx]
    static_levels = {level.label: level.price for level in levels}
    known_swings = swings.iloc[: max(0, idx - 1)]

    if bias == "bearish":
        buy_side_levels = dict(static_levels)
        for swing_time, swing in known_swings[known_swings["swing_high"]].iterrows():
            buy_side_levels[f"intraday_swing_high_{swing_time.isoformat()}"] = float(swing["high"])
        for label, price in buy_side_levels.items():
            if float(bar["high"]) >= price + params.sweep_buffer_points and float(bar["close"]) < price:
                return SweepEvent(session.index[idx], idx, label, price, "buy_side")
    else:
        sell_side_levels = dict(static_levels)
        for swing_time, swing in known_swings[known_swings["swing_low"]].iterrows():
            sell_side_levels[f"intraday_swing_low_{swing_time.isoformat()}"] = float(swing["low"])
        for label, price in sell_side_levels.items():
            if float(bar["low"]) <= price - params.sweep_buffer_points and float(bar["close"]) > price:
                return SweepEvent(session.index[idx], idx, label, price, "sell_side")

    return None


def _lookback_start_time(
    day_idx: int,
    all_days: list,
    config: AppConfig,
    params: ICTParams,
) -> pd.Timestamp:
    """Return the first timestamp allowed by the HTF FVG lookback."""

    earliest_idx = max(0, day_idx - params.htf_fvg_lookback_trading_days)
    return timestamp_for(all_days[earliest_idx], "00:00", config.market)


def _active_htf_fvgs(
    fvgs: list[FVG],
    current_time: pd.Timestamp,
    earliest_time: pd.Timestamp,
    invalidation_times: dict[str, pd.Timestamp | None],
    params: ICTParams,
) -> list[FVG]:
    """Return HTF FVGs known and unfilled at the current time."""

    active: list[FVG] = []
    for fvg in fvgs:
        if fvg.end_time < earliest_time:
            continue
        if fvg.end_time + pd.Timedelta(minutes=params.htf_fvg_minutes) > current_time:
            continue
        invalidated_at = invalidation_times.get(fvg.fvg_id)
        if invalidated_at is None or invalidated_at > current_time:
            active.append(fvg)
    return active


def _compute_fvg_invalidation_times(
    fvgs: list[FVG],
    fifteen_bars: pd.DataFrame,
    interval_minutes: int,
) -> dict[str, pd.Timestamp | None]:
    """Precompute first completed 15m close that invalidates each FVG."""

    invalidation_times: dict[str, pd.Timestamp | None] = {}
    interval = pd.Timedelta(minutes=interval_minutes)

    for fvg in fvgs:
        later = fifteen_bars[fifteen_bars.index > fvg.end_time]
        lower_edge = min(fvg.proximal, fvg.distal)
        upper_edge = max(fvg.proximal, fvg.distal)

        if fvg.fvg_type == "bullish":
            invalidating = later[later["close"] < lower_edge]
        else:
            invalidating = later[later["close"] > upper_edge]

        if invalidating.empty:
            invalidation_times[fvg.fvg_id] = None
        else:
            invalidation_times[fvg.fvg_id] = invalidating.index[0] + interval

    return invalidation_times


def _find_htf_tap(fvgs: list[FVG], bar: pd.Series, bias: Bias) -> FVG | None:
    """Find the first active HTF FVG tap aligned with bias."""

    for fvg in fvgs:
        if bias == "bearish" and float(bar["high"]) >= fvg.proximal:
            return fvg
        if bias == "bullish" and float(bar["low"]) <= fvg.proximal:
            return fvg
    return None


def _is_cisd(
    session: pd.DataFrame,
    swings: pd.DataFrame,
    idx: int,
    sweep_idx: int,
    bias: Bias,
    params: ICTParams,
) -> bool:
    """Check CISD displacement close beyond the most recent known swing."""

    bar = session.iloc[idx]
    body = abs(float(bar["close"] - bar["open"]))
    candle_range = float(bar["high"] - bar["low"])
    if candle_range <= 0 or body < params.cisd_min_body_points or body / candle_range < params.cisd_min_body_fraction:
        return False

    if bias == "bearish":
        if float(bar["close"]) >= float(bar["open"]):
            return False
        swing_pos = swings["known_swing_low_pos"].iloc[idx]
        swing_price = swings["known_swing_low"].iloc[idx]
        return pd.notna(swing_pos) and swing_pos > sweep_idx and float(bar["close"]) < float(swing_price)

    if float(bar["close"]) <= float(bar["open"]):
        return False
    swing_pos = swings["known_swing_high_pos"].iloc[idx]
    swing_price = swings["known_swing_high"].iloc[idx]
    return pd.notna(swing_pos) and swing_pos > sweep_idx and float(bar["close"]) > float(swing_price)


def _find_inverted_fvg(
    fvgs: list[FVG],
    sweep_time: pd.Timestamp,
    cisd_time: pd.Timestamp,
    cisd_bar: pd.Series,
    bias: Bias,
) -> FVG | None:
    """Find the first 1m FVG inverted by the CISD displacement."""

    if bias == "bearish":
        for fvg in fvgs:
            if fvg.middle_time < sweep_time:
                continue
            if fvg.middle_time > cisd_time:
                break
            if (
                fvg.end_time <= cisd_time
                and fvg.fvg_type == "bullish"
                and float(cisd_bar["close"]) < min(fvg.proximal, fvg.distal)
            ):
                return fvg
    else:
        for fvg in fvgs:
            if fvg.middle_time < sweep_time:
                continue
            if fvg.middle_time > cisd_time:
                break
            if (
                fvg.end_time <= cisd_time
                and fvg.fvg_type == "bearish"
                and float(cisd_bar["close"]) > max(fvg.proximal, fvg.distal)
            ):
                return fvg

    return None


def _ifvg_tapped(ifvg: FVG, bar: pd.Series, direction: Direction) -> bool:
    """Check entry tap into an inverted FVG."""

    if direction == "short":
        return float(bar["high"]) >= ifvg.proximal
    return float(bar["low"]) <= ifvg.proximal


def _stop_price(ifvg: FVG, direction: Direction, params: ICTParams) -> float:
    """Calculate fixed IFVG stop."""

    if direction == "short":
        return max(ifvg.proximal, ifvg.distal) + params.stop_buffer_points
    return min(ifvg.proximal, ifvg.distal) - params.stop_buffer_points


def _target_price(direction: Direction, entry_price: float, stop_distance: float, params: ICTParams) -> float:
    """Calculate fixed-R target."""

    if direction == "short":
        return entry_price - params.target_r * stop_distance
    return entry_price + params.target_r * stop_distance


def _level_price(levels: list[Level], label: str) -> float | None:
    """Find a named level price."""

    for level in levels:
        if level.label == label:
            return level.price
    return None
