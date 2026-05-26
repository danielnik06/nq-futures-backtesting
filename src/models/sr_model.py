"""Support and resistance model signal generation."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.config import AppConfig, DEFAULT_CONFIG
from src.models.common import (
    Level,
    SessionCache,
    calculate_sr_levels,
    clean_bars,
    close_before_cutoff,
    first_blocking_price,
    timestamp_for,
)
from src.models.schemas import Direction, Signal


MODEL_NAME = "support_resistance"


@dataclass(frozen=True)
class SupportResistanceParams:
    """Configurable parameters for the S&R entry model."""

    touch_buffer_points: float = 4.0
    stop_buffer_points: float = 4.0
    min_stop_points: float = 8.0
    max_stop_points: float = 40.0
    target_r: float = 2.0
    min_target_r: float = 1.0
    valid_touch_start: str = "09:35"
    include_round_levels: bool = True
    enable_target_blocking: bool = True
    allowed_level_labels: tuple[str, ...] | None = None
    allowed_directions_by_level: dict[str, tuple[Direction, ...]] | None = None


def test_g_params() -> SupportResistanceParams:
    """Return the named Test G S&R variant configuration."""

    return SupportResistanceParams(
        allowed_level_labels=("PDH", "PDL", "ONH", "ONL", "ORH"),
        allowed_directions_by_level={
            "ORH": ("long",),
            "ONL": ("long",),
            "PDL": ("long",),
            "PDH": ("short",),
            "ONH": ("short",),
        },
    )


def generate_signals(
    df: pd.DataFrame,
    config: AppConfig = DEFAULT_CONFIG,
    params: SupportResistanceParams = SupportResistanceParams(),
) -> list[Signal]:
    """Generate support/resistance trade candidates from 1-minute bars."""

    bars = clean_bars(df)
    cache = SessionCache.build(bars, config.market)
    signals: list[Signal] = []

    for day in cache.trading_days:
        levels = calculate_sr_levels(bars, day, config.market, include_opening_range=True, cache=cache)
        if not params.include_round_levels:
            levels = [level for level in levels if level.label != "Round"]
        if params.allowed_level_labels is not None:
            allowed = set(params.allowed_level_labels)
            levels = [level for level in levels if level.label in allowed]
        if not levels:
            continue

        session = cache.ny_am(day)
        if session.empty:
            continue

        used_level_ids: set[tuple[str, float]] = set()
        first_touch_time = timestamp_for(day, params.valid_touch_start, config.market)
        skip_until_idx = 0

        for idx in range(len(session) - 1):
            if idx < skip_until_idx:
                continue

            touch_time = session.index[idx]
            if touch_time < first_touch_time:
                continue

            confirm_time = session.index[idx + 1]
            if not close_before_cutoff(confirm_time, config.market):
                continue

            touch_bar = session.iloc[idx]
            touch = _find_touch(touch_bar, levels, used_level_ids, params)
            if touch is None:
                continue

            level, direction = touch
            used_level_ids.add(_level_id(level))
            skip_until_idx = idx + 2

            confirm_bar = session.iloc[idx + 1]
            if not _confirmed(direction, touch_bar, confirm_bar):
                continue

            entry_price = float(confirm_bar["close"])
            stop_price = _stop_price(direction, touch_bar, params)
            stop_distance = abs(entry_price - stop_price)
            if not params.min_stop_points <= stop_distance <= params.max_stop_points:
                continue

            target_price = _target_price(direction, entry_price, stop_distance, params)
            blocking_price = None
            if params.enable_target_blocking:
                blocking_price = first_blocking_price(
                    entry_price=entry_price,
                    target_price=target_price,
                    blocking_prices=[
                        other.price
                        for other in levels
                        if _level_id(other) not in used_level_ids
                    ],
                )
                if blocking_price is not None:
                    if abs(blocking_price - entry_price) < params.min_target_r * stop_distance:
                        continue
                    target_price = blocking_price

            signals.append(
                Signal(
                    timestamp=confirm_time,
                    model_name=MODEL_NAME,
                    direction=direction,
                    entry_price=entry_price,
                    stop_price=stop_price,
                    target_price=target_price,
                    setup_name=f"{level.label}_rejection",
                    metadata={
                        "date": str(day),
                        "level_touched": level.label,
                        "level_price": level.price,
                        "level_priority": level.priority,
                        "level_source": level.source,
                        "touch_time": touch_time,
                        "touch_high": float(touch_bar["high"]),
                        "touch_low": float(touch_bar["low"]),
                        "confirmation_time": confirm_time,
                        "stop_distance": stop_distance,
                        "target_r": abs(target_price - entry_price) / stop_distance,
                        "blocking_price": None,
                    },
                )
            )

    return signals


def _find_touch(
    bar: pd.Series,
    levels: list[Level],
    used_level_ids: set[tuple[str, float]],
    params: SupportResistanceParams,
) -> tuple[Level, Direction] | None:
    """Return the highest-priority level touched by a bar."""

    for level in sorted(levels, key=lambda item: (item.priority, item.price)):
        if _level_id(level) in used_level_ids:
            continue

        open_price = float(bar["open"])
        close_price = float(bar["close"])
        high = float(bar["high"])
        low = float(bar["low"])
        lower_bound = level.price - params.touch_buffer_points
        upper_bound = level.price + params.touch_buffer_points

        resistance_touch = lower_bound <= high <= upper_bound and open_price <= upper_bound
        support_touch = lower_bound <= low <= upper_bound and open_price >= lower_bound

        if resistance_touch and support_touch:
            if open_price < level.price or close_price < level.price:
                if _direction_allowed(level, "short", params):
                    return level, "short"
            if open_price > level.price or close_price > level.price:
                if _direction_allowed(level, "long", params):
                    return level, "long"
            continue

        if resistance_touch and _direction_allowed(level, "short", params):
            return level, "short"
        if support_touch and _direction_allowed(level, "long", params):
            return level, "long"

    return None


def _confirmed(direction: Direction, touch_bar: pd.Series, confirm_bar: pd.Series) -> bool:
    """Check the one-bar rejection confirmation."""

    if direction == "short":
        return float(confirm_bar["close"]) < float(touch_bar["low"])
    return float(confirm_bar["close"]) > float(touch_bar["high"])


def _stop_price(direction: Direction, touch_bar: pd.Series, params: SupportResistanceParams) -> float:
    """Calculate fixed stop price from the touch bar."""

    if direction == "short":
        return float(touch_bar["high"]) + params.stop_buffer_points
    return float(touch_bar["low"]) - params.stop_buffer_points


def _target_price(
    direction: Direction,
    entry_price: float,
    stop_distance: float,
    params: SupportResistanceParams,
) -> float:
    """Calculate the initial fixed-R target."""

    if direction == "short":
        return entry_price - params.target_r * stop_distance
    return entry_price + params.target_r * stop_distance


def _level_id(level: Level) -> tuple[str, float]:
    """Stable identity for daily level reuse checks."""

    return level.label, round(level.price, 4)


def _direction_allowed(level: Level, direction: Direction, params: SupportResistanceParams) -> bool:
    """Return True when a level is allowed to produce a direction."""

    if params.allowed_directions_by_level is None:
        return True
    return direction in params.allowed_directions_by_level.get(level.label, ())
