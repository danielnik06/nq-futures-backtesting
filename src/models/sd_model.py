"""Supply and demand model signal generation."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.config import AppConfig, DEFAULT_CONFIG
from src.models.common import (
    SessionCache,
    Zone,
    calculate_sr_levels,
    clean_bars,
    close_before_cutoff,
    first_blocking_price,
    timestamp_for,
)
from src.models.schemas import Direction, Signal
from src.utils import bar_close_timestamp


MODEL_NAME = "supply_demand"


@dataclass(frozen=True)
class SupplyDemandParams:
    """Configurable parameters for the supply/demand entry model."""

    impulse_min_body_points: float = 10.0
    impulse_min_body_fraction: float = 0.60
    base_max_body_points: float = 10.0
    max_base_candles: int = 3
    min_zone_thickness: float = 4.0
    max_zone_thickness: float = 20.0
    overlap_distance_points: float = 4.0
    stop_buffer_points: float = 4.0
    min_stop_points: float = 8.0
    max_stop_points: float = 40.0
    target_r: float = 2.0
    min_target_r: float = 1.0
    valid_touch_start: str = "09:35"
    enable_target_blocking: bool = True
    allowed_patterns: tuple[str, ...] | None = None
    fixed_stop_points: float | None = None


def experiment_2_params() -> SupplyDemandParams:
    """Return the S&D Experiment 2 configuration."""

    return SupplyDemandParams(
        enable_target_blocking=False,
        allowed_patterns=("RBR", "DBR"),
    )


SOURCE_PRIORITY = {"RTH": 1, "Globex": 2, "Intraday": 3}
PATTERNS = {
    ("bearish", "bearish"): ("DBD", "supply"),
    ("bullish", "bullish"): ("RBR", "demand"),
    ("bullish", "bearish"): ("RBD", "supply"),
    ("bearish", "bullish"): ("DBR", "demand"),
}


def generate_signals(
    df: pd.DataFrame,
    config: AppConfig = DEFAULT_CONFIG,
    params: SupplyDemandParams = SupplyDemandParams(),
) -> list[Signal]:
    """Generate supply/demand trade candidates from 1-minute bars."""

    bars = clean_bars(df)
    cache = SessionCache.build(bars, config.market)
    signals: list[Signal] = []

    for day in cache.trading_days:
        active_zones = _initial_daily_zones(day, params, cache)
        session = cache.ny_am(day)
        if session.empty:
            continue

        sr_levels = [
            level
            for level in calculate_sr_levels(bars, day, config.market, include_opening_range=True, cache=cache)
            if level.label not in {"PMH", "PML"}
        ]

        _initialize_zone_location(active_zones, session.iloc[0])
        first_touch_time = timestamp_for(day, params.valid_touch_start, config.market)
        skip_until_idx = 0

        for idx in range(len(session)):
            timestamp = session.index[idx]
            bar = session.iloc[idx]

            _invalidate_zones(active_zones, bar)
            _update_zone_departure(active_zones, bar)

            if idx < skip_until_idx or timestamp < first_touch_time or idx >= len(session) - 1:
                _add_intraday_zones(active_zones, session, idx, params)
                continue

            confirm_time = session.index[idx + 1]
            if not close_before_cutoff(confirm_time, config.market):
                _add_intraday_zones(active_zones, session, idx, params)
                continue

            touched_zone = _select_touched_zone(active_zones, bar)
            if touched_zone is None:
                _add_intraday_zones(active_zones, session, idx, params)
                continue

            touched_zone.inside = True
            skip_until_idx = idx + 2

            confirm_bar = session.iloc[idx + 1]
            direction = _direction_for_zone(touched_zone)
            if not _confirmed(direction, bar, confirm_bar):
                _add_intraday_zones(active_zones, session, idx, params)
                continue

            entry_price = float(confirm_bar["close"])
            stop_price = _stop_price(touched_zone, params, direction=direction, entry_price=entry_price)
            stop_distance = abs(entry_price - stop_price)
            if not params.min_stop_points <= stop_distance <= params.max_stop_points:
                _add_intraday_zones(active_zones, session, idx, params)
                continue

            target_price = _target_price(direction, entry_price, stop_distance, params)
            blocking_price = None
            if params.enable_target_blocking:
                blocking_price = first_blocking_price(
                    entry_price,
                    target_price,
                    _blocking_prices(active_zones, sr_levels, touched_zone),
                )
                if blocking_price is not None:
                    if abs(blocking_price - entry_price) < params.min_target_r * stop_distance:
                        _add_intraday_zones(active_zones, session, idx, params)
                        continue
                    target_price = blocking_price

            touched_zone.traded = True
            signals.append(
                Signal(
                    timestamp=confirm_time,
                    model_name=MODEL_NAME,
                    direction=direction,
                    entry_price=entry_price,
                    stop_price=stop_price,
                    target_price=target_price,
                    setup_name=touched_zone.pattern,
                    metadata={
                        "date": str(day),
                        "pattern": touched_zone.pattern,
                        "zone_id": touched_zone.zone_id,
                        "zone_source": touched_zone.source,
                        "zone_type": touched_zone.zone_type,
                        "zone_proximal": touched_zone.proximal,
                        "zone_distal": touched_zone.distal,
                        "zone_thickness": touched_zone.thickness,
                        "zone_formed_time": touched_zone.formed_time,
                        "touch_time": timestamp,
                        "confirmation_time": confirm_time,
                        "stop_distance": stop_distance,
                        "target_r": abs(target_price - entry_price) / stop_distance,
                        "blocking_price": blocking_price,
                    },
                )
            )

            _add_intraday_zones(active_zones, session, idx, params)

    return signals


def _initial_daily_zones(
    day,
    params: SupplyDemandParams,
    cache: SessionCache,
) -> list[Zone]:
    """Build the pre-session zone inventory."""

    prior_day = cache.previous_rth_date(day)
    if prior_day is None:
        return []

    prior_rth = cache.rth(prior_day)
    globex = cache.overnight(day)
    zones = _detect_zones(prior_rth, "RTH", params) + _detect_zones(globex, "Globex", params)
    pre_open_bars = pd.concat([prior_rth, globex]).sort_index()
    zones = [zone for zone in zones if not _was_invalidated_after_formation(zone, pre_open_bars)]
    for zone in zones:
        if not zone.tradeable and _departed_after_formation(zone, pre_open_bars):
            zone.tradeable = True
    return _merge_zones(zones, params)


def _detect_zones(bars: pd.DataFrame, source: str, params: SupplyDemandParams) -> list[Zone]:
    """Detect all valid zones in a historical bar window."""

    zones: list[Zone] = []
    for end_idx in range(2, len(bars)):
        zones.extend(_detect_zones_ending_at(bars, end_idx, source, params))
    return zones


def _detect_zones_ending_at(
    bars: pd.DataFrame,
    end_idx: int,
    source: str,
    params: SupplyDemandParams,
) -> list[Zone]:
    """Detect zones whose leg-out candle is at `end_idx`."""

    if end_idx >= len(bars):
        return []

    leg_out = bars.iloc[end_idx]
    leg_out_direction = _impulse_direction(leg_out, params)
    if leg_out_direction is None:
        return []

    zones: list[Zone] = []
    for base_count in range(1, params.max_base_candles + 1):
        leg_in_idx = end_idx - base_count - 1
        if leg_in_idx < 0:
            continue

        base_bars = bars.iloc[leg_in_idx + 1 : end_idx]
        if len(base_bars) != base_count or not _are_base_candles(base_bars, params):
            continue

        leg_in_direction = _impulse_direction(bars.iloc[leg_in_idx], params)
        if leg_in_direction is None:
            continue

        pattern_key = (leg_in_direction, leg_out_direction)
        if pattern_key not in PATTERNS:
            continue

        pattern, zone_type = PATTERNS[pattern_key]
        if params.allowed_patterns is not None and pattern not in params.allowed_patterns:
            continue

        zone = _build_zone(base_bars, bars.index[end_idx], source, pattern, zone_type, params)
        if zone is not None:
            zone.tradeable = _close_left_zone(zone, leg_out)
            zones.append(zone)

    return zones


def _build_zone(
    base_bars: pd.DataFrame,
    formed_time: pd.Timestamp,
    source: str,
    pattern: str,
    zone_type: str,
    params: SupplyDemandParams,
) -> Zone | None:
    """Create a zone from base candles."""

    body_low = pd.concat([base_bars["open"], base_bars["close"]], axis=1).min(axis=1)
    body_high = pd.concat([base_bars["open"], base_bars["close"]], axis=1).max(axis=1)

    if zone_type == "supply":
        proximal = float(body_low.min())
        distal = float(base_bars["high"].max())
    else:
        proximal = float(body_high.max())
        distal = float(base_bars["low"].min())

    thickness = abs(distal - proximal)
    if not params.min_zone_thickness <= thickness <= params.max_zone_thickness:
        return None

    return Zone(
        zone_id=f"{source}_{formed_time.isoformat()}_{pattern}_{proximal:.2f}_{distal:.2f}",
        zone_type=zone_type,
        pattern=pattern,
        source=source,
        priority=SOURCE_PRIORITY[source],
        proximal=proximal,
        distal=distal,
        formed_time=formed_time,
        active_time=bar_close_timestamp(formed_time),
        tradeable=True,
    )


def _impulse_direction(bar: pd.Series, params: SupplyDemandParams) -> str | None:
    """Return bullish/bearish when a candle qualifies as an impulse leg."""

    body = abs(float(bar["close"] - bar["open"]))
    candle_range = float(bar["high"] - bar["low"])
    if candle_range <= 0 or body < params.impulse_min_body_points:
        return None
    if body / candle_range < params.impulse_min_body_fraction:
        return None
    if float(bar["close"]) > float(bar["open"]):
        return "bullish"
    if float(bar["close"]) < float(bar["open"]):
        return "bearish"
    return None


def _are_base_candles(bars: pd.DataFrame, params: SupplyDemandParams) -> bool:
    """Return True when all candles qualify as base candles."""

    return bool((bars["close"].sub(bars["open"]).abs() < params.base_max_body_points).all())


def _merge_zones(zones: list[Zone], params: SupplyDemandParams) -> list[Zone]:
    """Merge overlapping zones by priority, then precision."""

    survivors: list[Zone] = []
    for candidate in sorted(zones, key=lambda zone: (zone.priority, zone.thickness, zone.formed_time)):
        if any(abs(candidate.proximal - survivor.proximal) <= params.overlap_distance_points for survivor in survivors):
            continue
        survivors.append(candidate)
    return survivors


def _was_invalidated_after_formation(zone: Zone, bars: pd.DataFrame) -> bool:
    """Return True if any later bar closes beyond the zone distal."""

    later = bars[bars.index > zone.formed_time]
    if zone.zone_type == "supply":
        return bool((later["close"] > zone.distal).any())
    return bool((later["close"] < zone.distal).any())


def _departed_after_formation(zone: Zone, bars: pd.DataFrame) -> bool:
    """Return True if any later bar moved away from the zone."""

    later = bars[bars.index > zone.formed_time]
    if zone.zone_type == "supply":
        return bool((later["high"] < zone.proximal).any())
    return bool((later["low"] > zone.proximal).any())


def _close_left_zone(zone: Zone, bar: pd.Series) -> bool:
    """Return True when a bar closes on the departure side of a zone."""

    if zone.zone_type == "supply":
        return float(bar["close"]) < zone.proximal
    return float(bar["close"]) > zone.proximal


def _initialize_zone_location(zones: list[Zone], open_bar: pd.Series) -> None:
    """Mark zones that start the session with price already inside."""

    for zone in zones:
        if _bar_inside_zone(zone, open_bar):
            zone.inside = True
            zone.tradeable = False


def _invalidate_zones(zones: list[Zone], bar: pd.Series) -> None:
    """Permanently invalidate zones closed beyond distal."""

    for zone in zones:
        if zone.invalidated:
            continue
        if zone.zone_type == "supply" and float(bar["close"]) > zone.distal:
            zone.invalidated = True
        elif zone.zone_type == "demand" and float(bar["close"]) < zone.distal:
            zone.invalidated = True


def _update_zone_departure(zones: list[Zone], bar: pd.Series) -> None:
    """Update inside/tradeable state after price leaves a zone."""

    for zone in zones:
        if zone.invalidated or zone.traded:
            continue

        has_left = _has_left_zone(zone, bar)
        if not zone.tradeable and has_left:
            zone.tradeable = True
            zone.inside = False
        elif zone.inside and has_left:
            zone.inside = False


def _select_touched_zone(zones: list[Zone], bar: pd.Series) -> Zone | None:
    """Return the highest-priority touched active zone."""

    candidates = [
        zone
        for zone in zones
        if not zone.invalidated
        and not zone.traded
        and zone.tradeable
        and not zone.inside
        and _touches_zone(zone, bar)
    ]
    if not candidates:
        return None
    return sorted(candidates, key=lambda zone: (zone.priority, zone.thickness, zone.formed_time))[0]


def _touches_zone(zone: Zone, bar: pd.Series) -> bool:
    """Check proximal-edge touch from the correct side."""

    open_price = float(bar["open"])
    if zone.zone_type == "supply":
        if open_price > zone.distal:
            zone.invalidated = True
            return False
        return open_price < zone.proximal and float(bar["high"]) >= zone.proximal

    if open_price < zone.distal:
        zone.invalidated = True
        return False
    return open_price > zone.proximal and float(bar["low"]) <= zone.proximal


def _has_left_zone(zone: Zone, bar: pd.Series) -> bool:
    """Return True when price is fully back outside on the approach side."""

    if zone.zone_type == "supply":
        return float(bar["high"]) < zone.proximal
    return float(bar["low"]) > zone.proximal


def _bar_inside_zone(zone: Zone, bar: pd.Series) -> bool:
    """Return True when a bar overlaps a zone."""

    high = float(bar["high"])
    low = float(bar["low"])
    upper = max(zone.proximal, zone.distal)
    lower = min(zone.proximal, zone.distal)
    return high >= lower and low <= upper


def _confirmed(direction: Direction, touch_bar: pd.Series, confirm_bar: pd.Series) -> bool:
    """Check immediate next-bar confirmation."""

    if direction == "short":
        return float(confirm_bar["close"]) < float(touch_bar["low"])
    return float(confirm_bar["close"]) > float(touch_bar["high"])


def _direction_for_zone(zone: Zone) -> Direction:
    """Map zone type to trade direction."""

    return "short" if zone.zone_type == "supply" else "long"


def _stop_price(
    zone: Zone,
    params: SupplyDemandParams,
    direction: Direction | None = None,
    entry_price: float | None = None,
) -> float:
    """Calculate fixed structural stop."""

    if params.fixed_stop_points is not None:
        if direction is None or entry_price is None:
            raise ValueError("direction and entry_price are required when fixed_stop_points is set.")
        if direction == "short":
            return entry_price + params.fixed_stop_points
        return entry_price - params.fixed_stop_points

    if zone.zone_type == "supply":
        return zone.distal + params.stop_buffer_points
    return zone.distal - params.stop_buffer_points


def _target_price(
    direction: Direction,
    entry_price: float,
    stop_distance: float,
    params: SupplyDemandParams,
) -> float:
    """Calculate fixed-R target."""

    if direction == "short":
        return entry_price - params.target_r * stop_distance
    return entry_price + params.target_r * stop_distance


def _blocking_prices(active_zones: list[Zone], sr_levels, touched_zone: Zone) -> list[float]:
    """Collect target-blocking zone proximals and S&R levels."""

    prices = [
        zone.proximal
        for zone in active_zones
        if zone.zone_id != touched_zone.zone_id and not zone.invalidated and not zone.traded
    ]
    prices.extend(level.price for level in sr_levels)
    return prices


def _add_intraday_zones(
    active_zones: list[Zone],
    session: pd.DataFrame,
    idx: int,
    params: SupplyDemandParams,
) -> None:
    """Add zones born from completed same-session bars."""

    if idx < 2:
        return

    new_zones = _detect_zones_ending_at(session, idx, "Intraday", params)
    for zone in new_zones:
        if _zone_overlaps_existing(zone, active_zones, params):
            continue
        active_zones.append(zone)


def _zone_overlaps_existing(candidate: Zone, active_zones: list[Zone], params: SupplyDemandParams) -> bool:
    """Return True when a higher or equal-priority zone already occupies the area."""

    for existing in active_zones:
        if existing.invalidated:
            continue
        if abs(candidate.proximal - existing.proximal) > params.overlap_distance_points:
            continue
        if (existing.priority, existing.thickness) <= (candidate.priority, candidate.thickness):
            return True
    return False
