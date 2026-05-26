"""Reusable indicator and feature functions."""

from __future__ import annotations

import pandas as pd

from src.data_loader import OHLCV_COLUMNS
from src.utils import require_columns


def add_true_range(df: pd.DataFrame, column_name: str = "true_range") -> pd.DataFrame:
    """Add true range without using future bars."""

    require_columns(df, ["high", "low", "close"], "true range input")
    output = df.copy()
    previous_close = output["close"].shift(1)
    ranges = pd.concat(
        [
            output["high"] - output["low"],
            (output["high"] - previous_close).abs(),
            (output["low"] - previous_close).abs(),
        ],
        axis=1,
    )
    output[column_name] = ranges.max(axis=1)
    return output


def add_atr(df: pd.DataFrame, window: int = 14, column_name: str = "atr") -> pd.DataFrame:
    """Add an ATR column computed from trailing true range."""

    output = add_true_range(df)
    output[column_name] = output["true_range"].rolling(window=window, min_periods=window).mean()
    return output


def add_vwap(df: pd.DataFrame, column_name: str = "vwap") -> pd.DataFrame:
    """Add intraday VWAP using only bars seen so far in each session."""

    require_columns(df, OHLCV_COLUMNS, "VWAP input")
    output = df.copy()
    typical_price = (output["high"] + output["low"] + output["close"]) / 3.0
    session = output.index.date
    cumulative_pv = (typical_price * output["volume"]).groupby(session).cumsum()
    cumulative_volume = output["volume"].groupby(session).cumsum()
    output[column_name] = cumulative_pv / cumulative_volume.replace(0, pd.NA)
    return output

