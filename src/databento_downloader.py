"""Databento Historical API workflow helpers.

The downloader keeps API access separate from research logic:

1. Estimate cost before a pull.
2. Download raw DBN once.
3. Convert raw DBN to raw Parquet for inspection/reuse.
4. Normalize into the project OHLCV schema and save processed Parquet.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import AppConfig, DatabentoConfig, DEFAULT_CONFIG
from src.data_loader import normalize_ohlcv
from src.utils import ensure_directories


@dataclass(frozen=True)
class DatabentoArtifacts:
    """Local files created by a Databento historical pull."""

    dbn_path: Path
    raw_parquet_path: Path
    processed_parquet_path: Path


def build_artifact_paths(
    start: str,
    end: str,
    config: AppConfig = DEFAULT_CONFIG,
) -> DatabentoArtifacts:
    """Return deterministic cache paths for one Databento request."""

    db_config = config.databento
    safe_dataset = db_config.dataset.lower().replace(".", "-")
    safe_symbol = db_config.symbol.replace(".", "_")
    safe_schema = db_config.schema.replace("-", "_")
    stem = f"{safe_dataset}_{safe_symbol}_{safe_schema}_{start}_{end}".replace(":", "")

    return DatabentoArtifacts(
        dbn_path=config.paths.raw_data_dir / "databento" / f"{stem}{db_config.dbn_suffix}",
        raw_parquet_path=config.paths.raw_data_dir / "databento" / f"{stem}.raw.parquet",
        processed_parquet_path=config.paths.processed_data_dir / f"{stem}.processed.parquet",
    )


def estimate_cost(
    start: str,
    end: str,
    config: DatabentoConfig = DEFAULT_CONFIG.databento,
) -> float:
    """Estimate Databento cost without downloading data."""

    import databento as db

    client = db.Historical(key=_api_key(config))
    return float(
        client.metadata.get_cost(
            dataset=config.dataset,
            symbols=[config.symbol],
            schema=config.schema,
            start=start,
            end=end,
            stype_in=config.stype_in,
        )
    )


def download_raw_dbn(
    start: str,
    end: str,
    config: AppConfig = DEFAULT_CONFIG,
    overwrite: bool = False,
) -> Path:
    """Download raw Databento DBN data if it is not already cached."""

    import databento as db

    artifacts = build_artifact_paths(start, end, config)
    ensure_directories([artifacts.dbn_path.parent])

    if artifacts.dbn_path.exists() and not overwrite:
        return artifacts.dbn_path

    client = db.Historical(key=_api_key(config.databento))
    client.timeseries.get_range(
        dataset=config.databento.dataset,
        symbols=[config.databento.symbol],
        schema=config.databento.schema,
        start=start,
        end=end,
        stype_in=config.databento.stype_in,
        path=artifacts.dbn_path,
    )
    return artifacts.dbn_path


def convert_dbn_to_raw_parquet(
    dbn_path: str | Path,
    parquet_path: str | Path,
    overwrite: bool = False,
) -> Path:
    """Convert a cached DBN file to raw Parquet."""

    import databento as db

    dbn_path = Path(dbn_path)
    parquet_path = Path(parquet_path)
    ensure_directories([parquet_path.parent])

    if parquet_path.exists() and not overwrite:
        return parquet_path

    store = db.DBNStore.from_file(dbn_path)
    store.to_parquet(parquet_path, price_type="float", pretty_ts=True, map_symbols=True)
    return parquet_path


def normalize_raw_parquet(
    raw_parquet_path: str | Path,
    processed_parquet_path: str | Path,
    config: AppConfig = DEFAULT_CONFIG,
    overwrite: bool = False,
) -> Path:
    """Normalize raw Databento Parquet into the project OHLCV schema."""

    raw_parquet_path = Path(raw_parquet_path)
    processed_parquet_path = Path(processed_parquet_path)
    ensure_directories([processed_parquet_path.parent])

    if processed_parquet_path.exists() and not overwrite:
        return processed_parquet_path

    raw = pd.read_parquet(raw_parquet_path)
    processed = normalize_ohlcv(raw, config.market)
    processed.attrs = {}
    processed.to_parquet(processed_parquet_path)
    return processed_parquet_path


def prepare_continuous_ohlcv(
    start: str,
    end: str,
    config: AppConfig = DEFAULT_CONFIG,
    overwrite: bool = False,
) -> DatabentoArtifacts:
    """Download, convert, and normalize continuous NQ OHLCV data."""

    artifacts = build_artifact_paths(start, end, config)
    dbn_path = download_raw_dbn(start, end, config, overwrite=overwrite)
    raw_parquet_path = convert_dbn_to_raw_parquet(dbn_path, artifacts.raw_parquet_path, overwrite=overwrite)
    processed_parquet_path = normalize_raw_parquet(
        raw_parquet_path,
        artifacts.processed_parquet_path,
        config,
        overwrite=overwrite,
    )
    return DatabentoArtifacts(dbn_path, raw_parquet_path, processed_parquet_path)


def load_processed_ohlcv(path: str | Path, config: AppConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """Load a processed OHLCV Parquet file with validation."""

    return normalize_ohlcv(pd.read_parquet(path), config.market)


def _api_key(config: DatabentoConfig) -> str:
    """Read the Databento API key from the environment."""

    api_key = os.getenv(config.api_key_env_var)
    if not api_key:
        raise RuntimeError(
            f"Set {config.api_key_env_var} before using Databento. "
            "Do not hard-code API keys in project files."
        )
    return api_key
