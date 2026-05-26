"""End-to-end research pipeline helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from src.backtest.engine import run_backtest
from src.backtest.metrics import equity_curve, summarize_trades
from src.config import AppConfig, DEFAULT_CONFIG
from src.models import ict_model, sd_model, sr_model
from src.models.schemas import Signal, signals_to_frame


SignalGenerator = Callable[[pd.DataFrame, AppConfig], list[Signal]]


MODEL_REGISTRY: dict[str, SignalGenerator] = {
    "support_resistance": sr_model.generate_signals,
    "supply_demand": sd_model.generate_signals,
    "ict_2022": ict_model.generate_signals,
    "ict_cisd_entry": ict_model.generate_cisd_entry_signals,
}


def run_model_suite(
    bars: pd.DataFrame,
    config: AppConfig = DEFAULT_CONFIG,
    models: dict[str, SignalGenerator] | None = None,
) -> dict[str, dict[str, pd.DataFrame | dict[str, float | int | None]]]:
    """Generate signals, backtest, and summarize each registered model."""

    selected_models = models or MODEL_REGISTRY
    results: dict[str, dict[str, pd.DataFrame | dict[str, float | int | None]]] = {}

    for model_name, generate_signals in selected_models.items():
        signals = generate_signals(bars, config)
        signal_frame = signals_to_frame(signals)
        trades = run_backtest(bars, signals, config)
        results[model_name] = {
            "signals": signal_frame,
            "trades": trades,
            "summary": summarize_trades(trades),
            "equity": equity_curve(trades),
        }

    return results


def save_results(
    results: dict[str, dict[str, pd.DataFrame | dict[str, float | int | None]]],
    output_dir: str | Path,
) -> None:
    """Save model suite outputs as CSV files."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for model_name, model_results in results.items():
        signals = model_results["signals"]
        trades = model_results["trades"]
        equity = model_results["equity"]
        summary = model_results["summary"]

        if isinstance(signals, pd.DataFrame):
            signals.to_csv(destination / f"{model_name}_signals.csv", index=False)
        if isinstance(trades, pd.DataFrame):
            trades.to_csv(destination / f"{model_name}_trades.csv", index=False)
        if isinstance(equity, pd.DataFrame):
            equity.to_csv(destination / f"{model_name}_equity.csv", index=False)
        if isinstance(summary, dict):
            summary_rows.append({"model_name": model_name, **summary})

    pd.DataFrame(summary_rows).to_csv(destination / "summary_metrics.csv", index=False)
