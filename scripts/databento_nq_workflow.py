"""CLI for Databento continuous NQ data preparation and backtesting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_CONFIG
from src.databento_downloader import build_artifact_paths, estimate_cost, prepare_continuous_ohlcv
from src.pipeline import run_model_suite, save_results


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Prepare Databento NQ.v.0 OHLCV-1m data.")
    parser.add_argument("--start", default="2025-05-16", help="Inclusive start date/time.")
    parser.add_argument("--end", default="2026-05-16", help="Exclusive end date/time.")
    parser.add_argument("--estimate", action="store_true", help="Estimate request cost and exit.")
    parser.add_argument("--download", action="store_true", help="Download and prepare the dataset.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite cached local files.")
    parser.add_argument("--run-backtest", action="store_true", help="Run all models after data prep.")
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Optional results output directory. Defaults to results/databento_nq_v_0_<start>_<end>.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the workflow."""

    args = parse_args()
    config = DEFAULT_CONFIG

    if args.estimate:
        cost = estimate_cost(args.start, args.end, config.databento)
        print(f"Estimated Databento cost: ${cost:.4f}")
        print(f"Request: {config.databento.dataset} {config.databento.symbol} {config.databento.schema}")
        return

    artifacts = build_artifact_paths(args.start, args.end, config)
    if args.download:
        artifacts = prepare_continuous_ohlcv(args.start, args.end, config, overwrite=args.overwrite)
        print(f"DBN: {artifacts.dbn_path}")
        print(f"Raw parquet: {artifacts.raw_parquet_path}")
        print(f"Processed parquet: {artifacts.processed_parquet_path}")
    elif not artifacts.processed_parquet_path.exists():
        raise SystemExit(
            "Processed file does not exist yet. Run with --download first, "
            "or use --estimate to check cost."
        )

    if args.run_backtest:
        bars = pd.read_parquet(artifacts.processed_parquet_path)
        bars.attrs = {}
        results = run_model_suite(bars, config)
        output_dir = Path(args.results_dir) if args.results_dir else (
            config.paths.results_dir / f"databento_nq_v_0_{args.start}_{args.end}"
        )
        save_results(results, output_dir)
        print(f"Saved results: {output_dir}")
        for model_name, result in results.items():
            print(f"{model_name}: {result['summary']}")


if __name__ == "__main__":
    main()
