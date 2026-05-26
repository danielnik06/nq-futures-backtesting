"""Shared utility functions for validation, time handling, and file setup."""

from __future__ import annotations

from pathlib import Path
from datetime import time
from typing import Iterable

import pandas as pd


def ensure_directories(paths: Iterable[Path]) -> None:
    """Create project directories if they do not already exist."""

    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def require_columns(df: pd.DataFrame, required_columns: Iterable[str], context: str) -> None:
    """Raise a clear error when a DataFrame is missing required columns."""

    missing = sorted(set(required_columns).difference(df.columns))
    if missing:
        raise ValueError(f"{context} is missing required columns: {missing}")


def ensure_datetime_index(
    df: pd.DataFrame,
    timezone: str,
    timestamp_column: str | None = None,
) -> pd.DataFrame:
    """Return a copy with a timezone-aware DatetimeIndex."""

    output = df.copy()

    if timestamp_column is not None:
        require_columns(output, [timestamp_column], "timestamp conversion")
        index = pd.DatetimeIndex(pd.to_datetime(output.pop(timestamp_column), errors="coerce"))
    else:
        index = pd.DatetimeIndex(pd.to_datetime(output.index, errors="coerce"))

    if index.isna().any():
        raise ValueError("Timestamp conversion produced NaT values.")

    if index.tz is None:
        index = index.tz_localize(timezone)
    else:
        index = index.tz_convert(timezone)

    output.index = index
    output.index.name = "timestamp"
    return output.sort_index()


def time_between(index: pd.DatetimeIndex, start: str, end: str, inclusive: str = "both") -> pd.Series:
    """Build a boolean mask for intraday time filtering."""

    mask = pd.Series(False, index=index)
    positions = index.indexer_between_time(start, end, inclusive=inclusive)
    mask.iloc[positions] = True
    return mask


def parse_hhmm(value: str) -> time:
    """Parse a HH:MM string into a Python time object."""

    hour, minute = value.split(":", maxsplit=1)
    return time(hour=int(hour), minute=int(minute))


def session_dates(index: pd.DatetimeIndex, session_roll_time: str = "16:00") -> pd.Series:
    """Assign each bar to the trading date whose session it belongs to."""

    roll_time = parse_hhmm(session_roll_time)
    shifted_dates = []
    for timestamp in index:
        local_date = timestamp.date()
        if timestamp.time() >= roll_time:
            local_date = (timestamp + pd.Timedelta(days=1)).date()
        shifted_dates.append(local_date)
    return pd.Series(shifted_dates, index=index, name="session_date")


def bar_close_timestamp(timestamp: pd.Timestamp, interval_minutes: int = 1) -> pd.Timestamp:
    """Return the close timestamp for a start-labeled OHLCV bar."""

    return timestamp + pd.Timedelta(minutes=interval_minutes)
