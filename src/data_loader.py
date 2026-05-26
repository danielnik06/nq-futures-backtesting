"""Data loading and validation utilities for OHLCV futures data."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import MarketConfig
from src.utils import ensure_datetime_index, require_columns, session_dates


OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
OPTIONAL_COLUMNS = ["symbol", "instrument_id", "session_date"]


def load_ohlcv_csv(path: str | Path, market: MarketConfig) -> pd.DataFrame:
    """Load 1-minute OHLCV data from CSV and normalize its schema."""

    df = pd.read_csv(path)
    return normalize_ohlcv(df, market)


def load_ohlcv_parquet(path: str | Path, market: MarketConfig) -> pd.DataFrame:
    """Load 1-minute OHLCV data from Parquet and normalize its schema."""

    df = pd.read_parquet(path)
    return normalize_ohlcv(df, market)


def load_databento_parent_csv(path: str | Path, market: MarketConfig) -> pd.DataFrame:
    """Load a Databento parent-symbol export and select one outright per session.

    Batch exports requested with `symbols=["NQ.FUT"]` contain multiple outright
    contracts and spreads at the same timestamps. This loader removes spread
    rows, assigns each bar to an Eastern trading session, and keeps the highest
    total-volume outright for that session.
    """

    df = pd.read_csv(path)
    normalized = normalize_ohlcv(df, market, allow_duplicate_timestamps=True)
    require_columns(normalized, ["symbol"], "Databento parent export")
    outrights = normalized[~normalized["symbol"].astype(str).str.contains("-", regex=False)].copy()
    outrights["session_date"] = session_dates(outrights.index, market.session_roll_time).values
    return select_session_dominant_contract(outrights)


def normalize_ohlcv(
    df: pd.DataFrame,
    market: MarketConfig,
    allow_duplicate_timestamps: bool = False,
) -> pd.DataFrame:
    """Normalize raw OHLCV data into the internal research schema."""

    output = df.copy()
    output.columns = [str(column).lower() for column in output.columns]

    timestamp_column = _find_timestamp_column(output)
    output = ensure_datetime_index(
        output,
        timezone=str(market.exchange_timezone),
        timestamp_column=timestamp_column,
    )

    require_columns(output, OHLCV_COLUMNS, "OHLCV data")
    keep_columns = OHLCV_COLUMNS + [column for column in OPTIONAL_COLUMNS if column in output.columns]
    output = output[keep_columns]
    output = output.dropna(subset=OHLCV_COLUMNS)

    for column in OHLCV_COLUMNS:
        output[column] = pd.to_numeric(output[column], errors="coerce")

    output = output.dropna(subset=OHLCV_COLUMNS)
    duplicate_count = int(output.index.duplicated().sum())
    if duplicate_count and not allow_duplicate_timestamps:
        if "symbol" in output.columns and output["symbol"].nunique(dropna=True) > 1:
            raise ValueError(
                "OHLCV data contains duplicate timestamps across symbols. "
                "Use load_databento_parent_csv() or filter to one contract first."
            )
        output = output[~output.index.duplicated(keep="last")]
    return output.sort_index()


def select_session_dominant_contract(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the highest-volume outright contract for each trading session."""

    require_columns(df, ["symbol", "session_date", "volume"], "contract selection input")
    volume_by_symbol = df.groupby(["session_date", "symbol"], observed=True)["volume"].sum()
    selected = volume_by_symbol.groupby(level="session_date").idxmax().map(lambda key: key[1])
    selected_by_session = selected.to_dict()

    output = df[df["symbol"] == df["session_date"].map(selected_by_session)].copy()
    output = output[~output.index.duplicated(keep="last")]
    output.attrs["contract_selection"] = "highest_session_volume_outright"
    output.attrs["selected_contracts"] = selected_by_session
    return output.sort_index()


def load_databento_conditions(path: str | Path) -> pd.DataFrame:
    """Load Databento batch condition metadata as a DataFrame."""

    records = json.loads(Path(path).read_text())
    conditions = pd.DataFrame(records)
    if conditions.empty:
        return conditions
    conditions["date"] = pd.to_datetime(conditions["date"]).dt.date
    return conditions


def filter_regular_session(df: pd.DataFrame, market: MarketConfig) -> pd.DataFrame:
    """Return bars inside the configured focus session."""

    return df.between_time(market.focus_session_start, market.hard_flat_time, inclusive="both").copy()


def _find_timestamp_column(df: pd.DataFrame) -> str | None:
    """Find a known timestamp column or use the existing index."""

    for column in ("timestamp", "ts_event", "datetime", "date_time"):
        if column in df.columns:
            return column
    return None
