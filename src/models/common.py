"""Shared market-structure helpers for model signal generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable, Literal

import pandas as pd

from src.config import DEFAULT_CONFIG, MarketConfig
from src.data_loader import OHLCV_COLUMNS
from src.utils import bar_close_timestamp, parse_hhmm, require_columns


ZoneType = Literal["supply", "demand"]
FVGType = Literal["bullish", "bearish"]


@dataclass(frozen=True)
class Level:
    """A single price level used by model logic."""

    label: str
    price: float
    priority: int
    source: str


@dataclass
class Zone:
    """Supply/demand zone state."""

    zone_id: str
    zone_type: ZoneType
    pattern: str
    source: str
    priority: int
    proximal: float
    distal: float
    formed_time: pd.Timestamp
    active_time: pd.Timestamp
    traded: bool = False
    invalidated: bool = False
    inside: bool = False
    tradeable: bool = True

    @property
    def thickness(self) -> float:
        """Absolute zone thickness in points."""

        return abs(self.distal - self.proximal)


@dataclass(frozen=True)
class FVG:
    """Fair value gap structure."""

    fvg_id: str
    fvg_type: FVGType
    proximal: float
    distal: float
    midpoint: float
    start_time: pd.Timestamp
    middle_time: pd.Timestamp
    end_time: pd.Timestamp
    source: str

    @property
    def size(self) -> float:
        """Absolute gap size in points."""

        return abs(self.distal - self.proximal)


@dataclass
class SessionCache:
    """Pre-sliced session windows for faster model generation."""

    bars: pd.DataFrame
    market: MarketConfig
    by_date: dict[date, pd.DataFrame]
    rth_dates: list[date]
    trading_days: list[date]

    @classmethod
    def build(cls, bars: pd.DataFrame, market: MarketConfig = DEFAULT_CONFIG.market) -> "SessionCache":
        """Build a cache from timezone-aware 1-minute bars."""

        by_date = {day: group for day, group in bars.groupby(bars.index.date, sort=True)}
        rth_dates = [day for day in by_date if not _rth_from_day_frame(by_date[day], day, market).empty]
        trading_day_values = [day for day in by_date if not _ny_am_from_day_frame(by_date[day], day, market).empty]
        return cls(
            bars=bars,
            market=market,
            by_date=by_date,
            rth_dates=sorted(rth_dates),
            trading_days=sorted(trading_day_values),
        )

    def rth(self, day: date) -> pd.DataFrame:
        """Return cached RTH bars for a date."""

        return _rth_from_day_frame(self.by_date.get(day, self.bars.iloc[0:0]), day, self.market)

    def ny_am(self, day: date) -> pd.DataFrame:
        """Return cached NY AM bars for a date."""

        return _ny_am_from_day_frame(self.by_date.get(day, self.bars.iloc[0:0]), day, self.market)

    def premarket(self, day: date) -> pd.DataFrame:
        """Return cached premarket bars for a date."""

        return _premarket_from_day_frame(self.by_date.get(day, self.bars.iloc[0:0]), day, self.market)

    def opening_range(self, day: date) -> pd.DataFrame:
        """Return cached opening-range bars for a date."""

        return _opening_from_day_frame(self.by_date.get(day, self.bars.iloc[0:0]), day, self.market)

    def overnight(self, day: date) -> pd.DataFrame:
        """Return cached overnight bars for a date."""

        previous = self.by_date.get(day - timedelta(days=1), self.bars.iloc[0:0])
        current = self.by_date.get(day, self.bars.iloc[0:0])
        previous_part = previous[previous.index >= timestamp_for(day - timedelta(days=1), "16:00", self.market)]
        current_part = current[current.index < timestamp_for(day, "09:30", self.market)]
        return pd.concat([previous_part, current_part]).sort_index()

    def previous_rth_date(self, day: date) -> date | None:
        """Return the previous date with RTH bars."""

        prior_dates = [candidate for candidate in self.rth_dates if candidate < day]
        return prior_dates[-1] if prior_dates else None


def clean_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and sort model input bars."""

    require_columns(df, OHLCV_COLUMNS, "model input")
    output = df.copy().sort_index()
    output.attrs = {}
    if not isinstance(output.index, pd.DatetimeIndex):
        raise TypeError("Model input must use a DatetimeIndex.")
    if output.index.tz is None:
        raise ValueError("Model input DatetimeIndex must be timezone-aware.")
    return output


def timestamp_for(day: date, hhmm: str, market: MarketConfig) -> pd.Timestamp:
    """Build a timezone-aware timestamp for a local market date/time."""

    parsed = parse_hhmm(hhmm)
    return pd.Timestamp.combine(day, parsed).tz_localize(market.exchange_timezone)


def _rth_from_day_frame(day_frame: pd.DataFrame, day: date, market: MarketConfig) -> pd.DataFrame:
    start = timestamp_for(day, "09:30", market)
    end = timestamp_for(day, "16:00", market)
    return day_frame[(day_frame.index >= start) & (day_frame.index < end)]


def _ny_am_from_day_frame(day_frame: pd.DataFrame, day: date, market: MarketConfig) -> pd.DataFrame:
    start = timestamp_for(day, market.focus_session_start, market)
    end = timestamp_for(day, market.hard_flat_time, market)
    return day_frame[(day_frame.index >= start) & (day_frame.index <= end)]


def _premarket_from_day_frame(day_frame: pd.DataFrame, day: date, market: MarketConfig) -> pd.DataFrame:
    start = timestamp_for(day, "04:00", market)
    end = timestamp_for(day, "09:30", market)
    return day_frame[(day_frame.index >= start) & (day_frame.index < end)]


def _opening_from_day_frame(day_frame: pd.DataFrame, day: date, market: MarketConfig) -> pd.DataFrame:
    start = timestamp_for(day, "09:30", market)
    end = timestamp_for(day, "09:35", market)
    return day_frame[(day_frame.index >= start) & (day_frame.index < end)]


def window(
    df: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    include_end: bool = False,
) -> pd.DataFrame:
    """Slice bars by timestamp boundaries."""

    if include_end:
        return df[(df.index >= start) & (df.index <= end)].copy()
    return df[(df.index >= start) & (df.index < end)].copy()


def rth_session(df: pd.DataFrame, day: date, market: MarketConfig = DEFAULT_CONFIG.market) -> pd.DataFrame:
    """Return RTH bars for a date: 09:30 <= timestamp < 16:00."""

    start = timestamp_for(day, "09:30", market)
    end = timestamp_for(day, "16:00", market)
    return window(df, start, end)


def ny_am_session(df: pd.DataFrame, day: date, market: MarketConfig = DEFAULT_CONFIG.market) -> pd.DataFrame:
    """Return the model trading window for a date."""

    start = timestamp_for(day, market.focus_session_start, market)
    end = timestamp_for(day, market.hard_flat_time, market)
    return window(df, start, end, include_end=True)


def overnight_session(df: pd.DataFrame, day: date, market: MarketConfig = DEFAULT_CONFIG.market) -> pd.DataFrame:
    """Return 16:00 previous calendar day through the 09:29 bar."""

    start = timestamp_for(day - timedelta(days=1), "16:00", market)
    end = timestamp_for(day, "09:30", market)
    return window(df, start, end)


def premarket_session(df: pd.DataFrame, day: date, market: MarketConfig = DEFAULT_CONFIG.market) -> pd.DataFrame:
    """Return 04:00 through the 09:29 bar for a date."""

    start = timestamp_for(day, "04:00", market)
    end = timestamp_for(day, "09:30", market)
    return window(df, start, end)


def opening_range(df: pd.DataFrame, day: date, market: MarketConfig = DEFAULT_CONFIG.market) -> pd.DataFrame:
    """Return the 09:30 through 09:34 opening-range bars."""

    start = timestamp_for(day, "09:30", market)
    end = timestamp_for(day, "09:35", market)
    return window(df, start, end)


def trading_dates(df: pd.DataFrame, market: MarketConfig = DEFAULT_CONFIG.market) -> list[date]:
    """Return dates that have at least one NY AM bar."""

    days = sorted({ts.date() for ts in df.index})
    return [day for day in days if not ny_am_session(df, day, market).empty]


def previous_rth_date(
    df: pd.DataFrame,
    day: date,
    market: MarketConfig = DEFAULT_CONFIG.market,
) -> date | None:
    """Find the previous date with RTH bars."""

    for candidate in sorted({ts.date() for ts in df.index if ts.date() < day}, reverse=True):
        if not rth_session(df, candidate, market).empty:
            return candidate
    return None


def close_before_cutoff(timestamp: pd.Timestamp, market: MarketConfig) -> bool:
    """Return True when a start-labeled bar closes before the entry cutoff."""

    return bar_close_timestamp(timestamp, market.bar_interval_minutes).strftime("%H:%M") < market.entry_cutoff


def calculate_sr_levels(
    df: pd.DataFrame,
    day: date,
    market: MarketConfig = DEFAULT_CONFIG.market,
    include_opening_range: bool = True,
    cache: SessionCache | None = None,
) -> list[Level]:
    """Calculate merged daily S&R levels for a date."""

    prior_day = cache.previous_rth_date(day) if cache is not None else previous_rth_date(df, day, market)
    if prior_day is None:
        return []

    if cache is not None:
        prior_rth = cache.rth(prior_day)
        overnight = cache.overnight(day)
        premarket = cache.premarket(day)
    else:
        prior_rth = rth_session(df, prior_day, market)
        overnight = overnight_session(df, day, market)
        premarket = premarket_session(df, day, market)

    levels: list[Level] = [
        Level("PDH", float(prior_rth["high"].max()), 1, "prior_rth"),
        Level("PDL", float(prior_rth["low"].min()), 2, "prior_rth"),
    ]

    if not overnight.empty:
        levels.extend(
            [
                Level("ONH", float(overnight["high"].max()), 3, "overnight"),
                Level("ONL", float(overnight["low"].min()), 4, "overnight"),
            ]
        )

    if not premarket.empty:
        levels.extend(
            [
                Level("PMH", float(premarket["high"].max()), 5, "premarket"),
                Level("PML", float(premarket["low"].min()), 6, "premarket"),
            ]
        )

    if include_opening_range:
        opening = cache.opening_range(day) if cache is not None else opening_range(df, day, market)
        if len(opening) >= 5:
            levels.extend(
                [
                    Level("ORH", float(opening["high"].max()), 7, "opening_range"),
                    Level("ORL", float(opening["low"].min()), 8, "opening_range"),
                ]
            )

    prior_close = float(prior_rth["close"].iloc[-1])
    round_start = math.floor((prior_close - 200.0) / 25.0) * 25.0
    round_end = math.ceil((prior_close + 200.0) / 25.0) * 25.0
    price = round_start
    while price <= round_end:
        levels.append(Level("Round", float(price), 9, "round"))
        price += 25.0

    return merge_levels(levels)


def calculate_liquidity_levels(
    df: pd.DataFrame,
    day: date,
    market: MarketConfig = DEFAULT_CONFIG.market,
    cache: SessionCache | None = None,
) -> list[Level]:
    """Calculate PDH/PDL/ONH/ONL liquidity levels."""

    return [
        level
        for level in calculate_sr_levels(df, day, market, include_opening_range=False, cache=cache)
        if level.label in {"PDH", "PDL", "ONH", "ONL"}
    ]


def merge_levels(levels: Iterable[Level], merge_distance: float = 4.0) -> list[Level]:
    """Merge nearby levels, keeping the higher-priority source."""

    sorted_levels = sorted(levels, key=lambda level: (level.priority, level.price))
    survivors: list[Level] = []
    for candidate in sorted_levels:
        if any(abs(candidate.price - survivor.price) <= merge_distance for survivor in survivors):
            continue
        survivors.append(candidate)
    return survivors


def first_blocking_price(
    entry_price: float,
    target_price: float,
    blocking_prices: Iterable[float],
) -> float | None:
    """Return the nearest blocking price between entry and target."""

    prices = [float(price) for price in blocking_prices if pd.notna(price)]
    if target_price > entry_price:
        candidates = [price for price in prices if entry_price < price <= target_price]
        return min(candidates, default=None)
    candidates = [price for price in prices if target_price <= price < entry_price]
    return max(candidates, default=None)


def detect_swings(df: pd.DataFrame, lookback: int = 2) -> pd.DataFrame:
    """Annotate 5-bar swing highs and lows without using incomplete patterns."""

    output = df.copy()
    highs = output["high"]
    lows = output["low"]
    swing_high = pd.Series(True, index=output.index)
    swing_low = pd.Series(True, index=output.index)

    for shift in range(-lookback, lookback + 1):
        if shift == 0:
            continue
        swing_high &= highs > highs.shift(shift)
        swing_low &= lows < lows.shift(shift)

    output["swing_high"] = swing_high.fillna(False)
    output["swing_low"] = swing_low.fillna(False)
    return output


def detect_fvgs(
    df: pd.DataFrame,
    source: str,
    min_gap: float,
    max_gap: float,
    min_body: float,
    min_body_fraction: float,
) -> list[FVG]:
    """Detect completed three-bar fair value gaps."""

    if len(df) < 3:
        return []

    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)
    next_high = df["high"].shift(-1)
    next_low = df["low"].shift(-1)
    candle_range = df["high"] - df["low"]
    body = (df["close"] - df["open"]).abs()
    body_ok = (candle_range > 0) & (body >= min_body) & ((body / candle_range) >= min_body_fraction)

    bullish_gap = prev_high < next_low
    bearish_gap = prev_low > next_high
    proximal = prev_high.where(bullish_gap, prev_low)
    distal = next_low.where(bullish_gap, next_high)
    gap_size = (distal - proximal).abs()
    valid = body_ok & (bullish_gap | bearish_gap) & (gap_size >= min_gap) & (gap_size <= max_gap)

    fvgs: list[FVG] = []
    for position, is_valid in enumerate(valid.fillna(False).to_numpy()):
        if not is_valid or position <= 0 or position >= len(df) - 1:
            continue

        middle_time = df.index[position]
        if bool(bullish_gap.iloc[position]):
            fvg_proximal = float(prev_high.iloc[position])
            fvg_distal = float(next_low.iloc[position])
            fvg_type: FVGType = "bullish"
        else:
            fvg_proximal = float(prev_low.iloc[position])
            fvg_distal = float(next_high.iloc[position])
            fvg_type = "bearish"

        fvgs.append(
            FVG(
                fvg_id=f"{source}_{middle_time.isoformat()}_{fvg_type}",
                fvg_type=fvg_type,
                proximal=fvg_proximal,
                distal=fvg_distal,
                midpoint=(fvg_proximal + fvg_distal) / 2.0,
                start_time=df.index[position - 1],
                middle_time=middle_time,
                end_time=df.index[position + 1],
                source=source,
            )
        )
    return fvgs
