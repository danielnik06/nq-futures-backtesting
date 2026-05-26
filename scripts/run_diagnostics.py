"""Run model diagnostics from a processed OHLCV Parquet file."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib-cache"))

from src.backtest.engine import run_backtest
from src.config import DEFAULT_CONFIG
from src.diagnostics import (
    ict_funnel,
    plot_trade_examples,
    save_trade_diagnostics,
    slippage_sensitivity,
    supply_demand_funnel,
)
from src.pipeline import MODEL_REGISTRY, save_results


DEFAULT_DATA = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "glbx-mdp3_NQ_v_0_ohlcv_1m_2025-05-16_2026-05-16.processed.parquet"
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Generate diagnostics for the futures backtest project.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Processed OHLCV parquet path.")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "diagnostics_nq_v_0_2025-05-16_2026-05-16_slippage_0_50"),
        help="Diagnostics output directory.",
    )
    parser.add_argument("--skip-charts", action="store_true", help="Skip PNG trade review charts.")
    return parser.parse_args()


def main() -> None:
    """Run diagnostics."""

    args = parse_args()
    config = DEFAULT_CONFIG
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bars = pd.read_parquet(args.data)
    bars.attrs = {}

    model_results = {}
    model_signals = {}
    for model_name, generate_signals in MODEL_REGISTRY.items():
        print(f"Generating {model_name} signals...")
        signals = generate_signals(bars, config)
        trades = run_backtest(bars, signals, config)
        model_signals[model_name] = signals
        model_results[model_name] = {
            "signals": pd.DataFrame([signal.__dict__ for signal in signals]),
            "trades": trades,
            "summary": {},
            "equity": pd.DataFrame(),
        }
        combined = save_trade_diagnostics(model_name, trades, signals, output_dir)
        if not args.skip_charts:
            plot_trade_examples(bars, combined, model_name, output_dir)

    save_results(model_results, output_dir / "raw_model_outputs")

    sensitivity = slippage_sensitivity(bars, model_signals, config)
    sensitivity.to_csv(output_dir / "slippage_sensitivity.csv", index=False)

    print("Building S&D funnel...")
    sd_days, sd_summary = supply_demand_funnel(bars, config)
    sd_days.to_csv(output_dir / "supply_demand_funnel_by_day.csv", index=False)
    sd_summary.to_csv(output_dir / "supply_demand_funnel_summary.csv", index=False)

    print("Building ICT funnel...")
    ict_days, ict_summary = ict_funnel(bars, config)
    ict_days.to_csv(output_dir / "ict_funnel_by_day.csv", index=False)
    ict_summary.to_csv(output_dir / "ict_funnel_summary.csv", index=False)

    print(f"Saved diagnostics: {output_dir}")


if __name__ == "__main__":
    main()
