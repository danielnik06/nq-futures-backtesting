"""Configuration objects for the futures backtesting framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PathConfig:
    """Filesystem locations used by the project."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    results_dir: Path = PROJECT_ROOT / "results"
    notebooks_dir: Path = PROJECT_ROOT / "notebooks"


@dataclass(frozen=True)
class MarketConfig:
    """Market and session settings for NQ research."""

    symbol: str = "NQ.v.0"
    dataset: str = "GLBX.MDP3"
    schema: str = "ohlcv-1m"
    stype_in: str = "continuous"
    exchange_timezone: ZoneInfo = ZoneInfo("America/New_York")
    bar_interval_minutes: int = 1
    session_roll_time: str = "16:00"
    session_start: str = "09:30"
    focus_session_start: str = "09:30"
    entry_cutoff: str = "11:45"
    entry_cutoff_inclusive: bool = False
    hard_flat_time: str = "12:00"


@dataclass(frozen=True)
class RiskConfig:
    """Shared execution assumptions for all models."""

    contracts: int = 1
    nq_point_value: float = 20.0
    slippage_points_per_side: float = 0.5
    commission_round_turn: float = 4.0
    one_trade_at_a_time: bool = True
    allow_overnight: bool = False


@dataclass(frozen=True)
class BacktestConfig:
    """Backtest-wide behavior switches."""

    stop_target_same_bar_policy: str = "conservative"
    min_stop_distance_points: float = 8.0
    max_stop_distance_points: float = 40.0
    time_stop_bars: int = 15
    require_entry_before_cutoff: bool = True
    force_exit_at_hard_flat: bool = True
    record_skipped_trades: bool = True


@dataclass(frozen=True)
class DatabentoConfig:
    """Databento defaults used by the downloader layer."""

    api_key_env_var: str = "DATABENTO_API_KEY"
    dataset: str = "GLBX.MDP3"
    schema: str = "ohlcv-1m"
    symbol: str = "NQ.v.0"
    stype_in: str = "continuous"
    dbn_suffix: str = ".dbn.zst"
    parquet_suffix: str = ".parquet"


@dataclass(frozen=True)
class AppConfig:
    """Top-level project configuration."""

    paths: PathConfig = field(default_factory=PathConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    databento: DatabentoConfig = field(default_factory=DatabentoConfig)


DEFAULT_CONFIG = AppConfig()
