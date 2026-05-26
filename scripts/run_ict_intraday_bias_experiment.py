"""Run the ICT intraday-bias experiment and save audit outputs."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.engine import run_backtest
from src.backtest.metrics import equity_curve, summarize_trades
from src.config import DEFAULT_CONFIG
from src.diagnostics import ict_funnel
from src.models import ict_model
from src.models.schemas import signals_to_frame


DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "glbx-mdp3_NQ_v_0_ohlcv_1m_2025-05-16_2026-05-16.processed.parquet"
)
OUTPUT_DIR = PROJECT_ROOT / "results" / "ict_intraday_bias_to_10_slippage_0_50"


def main() -> None:
    """Run the experiment and write CSV outputs."""

    config = DEFAULT_CONFIG
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    bars = pd.read_parquet(DATA_PATH)
    bars.attrs = {}

    total_started = time.perf_counter()
    step_started = time.perf_counter()
    context = ict_model.build_ict_precomputed(bars, config)
    print(f"Precomputed ICT context in {time.perf_counter() - step_started:.1f}s", flush=True)

    step_started = time.perf_counter()
    signals = ict_model.generate_signals(
        bars,
        config,
        precomputed=context,
        progress_interval_days=50,
    )
    signal_seconds = time.perf_counter() - step_started
    print(f"Generated {len(signals)} ICT signals in {signal_seconds:.1f}s", flush=True)

    step_started = time.perf_counter()
    trades = run_backtest(bars, signals, config)
    summary = summarize_trades(trades)
    print(f"Backtested ICT signals in {time.perf_counter() - step_started:.1f}s", flush=True)

    step_started = time.perf_counter()
    funnel_days, funnel_summary = ict_funnel(
        bars,
        config,
        precomputed=context,
        progress_interval_days=50,
    )
    funnel_seconds = time.perf_counter() - step_started
    print(f"Built ICT funnel in {funnel_seconds:.1f}s", flush=True)

    signal_frame = signals_to_frame(signals)
    trade_log = _normalize_trade_metadata(trades)
    monthly = _monthly_breakdown(trades, bars)

    signal_frame.to_csv(OUTPUT_DIR / "ict_signals.csv", index=False)
    trade_log.to_csv(OUTPUT_DIR / "ict_trades.csv", index=False)
    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / "summary_metrics.csv", index=False)
    equity_curve(trades).to_csv(OUTPUT_DIR / "equity_curve.csv", index=False)
    funnel_days.to_csv(OUTPUT_DIR / "ict_funnel_by_day.csv", index=False)
    funnel_summary.to_csv(OUTPUT_DIR / "ict_funnel_summary.csv", index=False)
    monthly.to_csv(OUTPUT_DIR / "monthly_breakdown.csv", index=False)

    print(f"Saved: {OUTPUT_DIR}")
    print(f"Total elapsed: {time.perf_counter() - total_started:.1f}s")
    print(pd.DataFrame([summary]).to_string(index=False))
    print(funnel_summary.to_string(index=False))
    print(monthly.to_string(index=False))


def _normalize_trade_metadata(trades: pd.DataFrame) -> pd.DataFrame:
    """Flatten trade metadata for easier spreadsheet review."""

    if trades.empty or "metadata" not in trades.columns:
        return trades

    metadata = pd.json_normalize(trades["metadata"]).add_prefix("meta_")
    return pd.concat([trades.drop(columns=["metadata"]).reset_index(drop=True), metadata], axis=1)


def _monthly_breakdown(trades: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Summarize executed trades by local calendar month, including quiet months."""

    months = pd.period_range(
        bars.index.min().tz_convert(DEFAULT_CONFIG.market.exchange_timezone).tz_localize(None).to_period("M"),
        bars.index.max().tz_convert(DEFAULT_CONFIG.market.exchange_timezone).tz_localize(None).to_period("M"),
        freq="M",
    ).astype(str)
    base = pd.DataFrame({"month": months})

    if trades.empty:
        base["trades"] = 0
        base["net_pnl"] = 0.0
        base["win_rate"] = pd.NA
        return base

    executed = trades[trades["skipped_reason"].isna()].copy()
    if executed.empty:
        base["trades"] = 0
        base["net_pnl"] = 0.0
        base["win_rate"] = pd.NA
        return base

    entry_times = pd.to_datetime(executed["entry_time"], utc=True).dt.tz_convert(
        DEFAULT_CONFIG.market.exchange_timezone
    )
    entry_times = entry_times.dt.tz_localize(None)
    executed["month"] = entry_times.dt.to_period("M").astype(str)
    grouped = (
        executed.groupby("month", as_index=False)
        .agg(
            trades=("pnl_dollars", "size"),
            net_pnl=("pnl_dollars", "sum"),
            win_rate=("pnl_dollars", lambda values: float((values > 0).mean())),
        )
        .round({"net_pnl": 2, "win_rate": 4})
    )

    return base.merge(grouped, how="left", on="month").assign(
        trades=lambda frame: frame["trades"].fillna(0).astype(int),
        net_pnl=lambda frame: frame["net_pnl"].fillna(0.0),
    )


if __name__ == "__main__":
    main()
