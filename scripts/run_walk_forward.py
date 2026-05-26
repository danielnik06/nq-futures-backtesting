"""Run fixed-parameter walk-forward validation for S&R, S&D, and ICT."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.engine import run_backtest
from src.backtest.metrics import equity_curve, summarize_trades
from src.config import DEFAULT_CONFIG, AppConfig
from src.models import ict_model, sd_model, sr_model
from src.models.schemas import Signal, signals_to_frame


DEFAULT_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "glbx-mdp3_NQ_v_0_ohlcv_1m_2023-05-16_2026-05-16.processed.parquet"
)
OUTPUT_DIR = PROJECT_ROOT / "results" / "walk_forward_validation"

DEFAULT_PERIODS = {
    "IS": ("2023-05-16", "2025-05-15"),
    "OOS": ("2025-05-16", "2026-05-16"),
}

MODEL_COLORS = {
    "support_resistance": "#2563eb",
    "supply_demand": "#16a34a",
    "ict_2022_inspired": "#dc2626",
}


def main() -> None:
    """Run the walk-forward validation and save all artifacts."""

    args = parse_args()
    started = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    periods = {
        "IS": (args.is_start, args.is_end),
        "OOS": (args.oos_start, args.oos_end),
    }

    config = _walk_forward_config()
    data_path = Path(args.data)
    bars = pd.read_parquet(data_path)
    bars.attrs = {}

    print(f"Loaded {len(bars):,} bars from {data_path}", flush=True)

    sr_params = sr_model.SupportResistanceParams(
        allowed_level_labels=("PDH", "ONH", "ONL", "ORH"),
        allowed_directions_by_level={
            "ORH": ("long",),
            "ONL": ("long",),
            "PDH": ("short",),
            "ONH": ("short",),
        },
        enable_target_blocking=True,
    )
    sd_params = sd_model.SupplyDemandParams(
        enable_target_blocking=False,
        allowed_patterns=("RBR",),
        fixed_stop_points=20.0,
    )
    ict_params = ict_model.ICTParams()

    print("Precomputing ICT context...", flush=True)
    ict_context = ict_model.build_ict_precomputed(bars, config, ict_params)

    model_specs: dict[str, Callable[[], list[Signal]]] = {
        "support_resistance": lambda: sr_model.generate_signals(bars, config, sr_params),
        "supply_demand": lambda: sd_model.generate_signals(bars, config, sd_params),
        "ict_2022_inspired": lambda: ict_model.generate_signals(
            bars,
            config,
            params=ict_params,
            precomputed=ict_context,
            progress_interval_days=50,
        ),
    }

    summary_rows: list[dict[str, object]] = []
    oos_equity_curves: dict[str, pd.DataFrame] = {}

    for model_name, signal_fn in model_specs.items():
        model_dir = output_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        model_started = time.perf_counter()
        print(f"Running {model_name}...", flush=True)
        signals = signal_fn()
        trades = run_backtest(bars, signals, config)

        signals_to_frame(signals).to_csv(model_dir / "signals_full_year.csv", index=False)
        _flatten_trade_metadata(trades).to_csv(model_dir / "trades_full_year.csv", index=False)

        for period_name, (start_date, end_date) in periods.items():
            period_dir = model_dir / period_name.lower()
            period_dir.mkdir(parents=True, exist_ok=True)

            period_trades = _filter_trades_by_entry_period(trades, start_date, end_date, config)
            period_summary = summarize_trades(period_trades)
            monthly = _monthly_breakdown(period_trades, start_date, end_date, config)
            curve = equity_curve(period_trades)

            summary_rows.append(
                {
                    "model": model_name,
                    "period": period_name,
                    "start_date": start_date,
                    "end_date": end_date,
                    "trades": period_summary["executed_trades"],
                    "net_pnl": period_summary["net_pnl"],
                    "win_rate": period_summary["win_rate"],
                    "profit_factor": period_summary["profit_factor"],
                    "max_drawdown": period_summary["max_drawdown"],
                }
            )

            pd.DataFrame([period_summary]).to_csv(period_dir / "summary_metrics.csv", index=False)
            _flatten_trade_metadata(period_trades).to_csv(period_dir / "trades.csv", index=False)
            monthly.to_csv(period_dir / "monthly_breakdown.csv", index=False)
            curve.to_csv(period_dir / "equity_curve.csv", index=False)
            _save_equity_png(
                {model_name: curve},
                period_dir / "equity_curve.png",
                f"{model_name} {period_name} Equity",
                config,
            )

            if period_name == "OOS":
                oos_equity_curves[model_name] = curve

        print(f"Finished {model_name} in {time.perf_counter() - model_started:.1f}s", flush=True)

    summary_long = pd.DataFrame(summary_rows)
    summary_wide = _wide_summary(summary_long)
    summary_long.to_csv(output_dir / "summary_long.csv", index=False)
    summary_wide.to_csv(output_dir / "summary_is_oos_comparison.csv", index=False)

    _save_equity_png(
        oos_equity_curves,
        output_dir / "combined_oos_equity_curve.png",
        "OOS Equity Curve Comparison",
        config,
    )

    print(f"Saved walk-forward outputs: {output_dir}")
    print(f"Total elapsed: {time.perf_counter() - started:.1f}s")
    print(summary_wide.to_string(index=False))


def parse_args() -> argparse.Namespace:
    """Parse walk-forward run settings."""

    parser = argparse.ArgumentParser(description="Run fixed-parameter walk-forward validation.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Processed OHLCV parquet path.")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Directory for validation outputs.")
    parser.add_argument("--is-start", default=DEFAULT_PERIODS["IS"][0], help="IS start date, inclusive.")
    parser.add_argument("--is-end", default=DEFAULT_PERIODS["IS"][1], help="IS end date, inclusive.")
    parser.add_argument("--oos-start", default=DEFAULT_PERIODS["OOS"][0], help="OOS start date, inclusive.")
    parser.add_argument("--oos-end", default=DEFAULT_PERIODS["OOS"][1], help="OOS end date, inclusive.")
    return parser.parse_args()


def _walk_forward_config() -> AppConfig:
    """Return explicit shared execution settings for the validation run."""

    return replace(
        DEFAULT_CONFIG,
        risk=replace(
            DEFAULT_CONFIG.risk,
            slippage_points_per_side=0.5,
            commission_round_turn=4.0,
        ),
        backtest=replace(DEFAULT_CONFIG.backtest, time_stop_bars=15),
    )


def _period_bounds(start_date: str, end_date: str, config: AppConfig) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return local inclusive-start/exclusive-end period bounds."""

    start = pd.Timestamp(start_date).tz_localize(config.market.exchange_timezone)
    end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).tz_localize(config.market.exchange_timezone)
    return start, end


def _filter_trades_by_entry_period(
    trades: pd.DataFrame,
    start_date: str,
    end_date: str,
    config: AppConfig,
) -> pd.DataFrame:
    """Keep executed trades whose entry time falls in the requested period."""

    if trades.empty:
        return trades.copy()

    start, end = _period_bounds(start_date, end_date, config)
    output = trades.copy()
    entry_times = pd.to_datetime(output["entry_time"], utc=True, errors="coerce").dt.tz_convert(
        config.market.exchange_timezone
    )
    mask = output["skipped_reason"].isna() & (entry_times >= start) & (entry_times < end)
    return output.loc[mask].copy()


def _monthly_breakdown(
    trades: pd.DataFrame,
    start_date: str,
    end_date: str,
    config: AppConfig,
) -> pd.DataFrame:
    """Summarize executed trades by local calendar month within a period."""

    start, end = _period_bounds(start_date, end_date, config)
    months = pd.period_range(
        start.tz_localize(None).to_period("M"),
        (end - pd.Timedelta(days=1)).tz_localize(None).to_period("M"),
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
        config.market.exchange_timezone
    )
    executed["month"] = entry_times.dt.tz_localize(None).dt.to_period("M").astype(str)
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


def _wide_summary(summary_long: pd.DataFrame) -> pd.DataFrame:
    """Build one IS-vs-OOS comparison table."""

    metric_columns = ["trades", "net_pnl", "win_rate", "profit_factor"]
    wide_parts = []
    for period in ["IS", "OOS"]:
        period_frame = summary_long[summary_long["period"] == period][["model", *metric_columns]].copy()
        period_frame = period_frame.rename(columns={column: f"{period.lower()}_{column}" for column in metric_columns})
        wide_parts.append(period_frame)

    output = wide_parts[0].merge(wide_parts[1], on="model", how="outer")
    ordered = [
        "model",
        "is_trades",
        "is_net_pnl",
        "is_win_rate",
        "is_profit_factor",
        "oos_trades",
        "oos_net_pnl",
        "oos_win_rate",
        "oos_profit_factor",
    ]
    return output[ordered].round(
        {
            "is_net_pnl": 2,
            "is_win_rate": 4,
            "is_profit_factor": 4,
            "oos_net_pnl": 2,
            "oos_win_rate": 4,
            "oos_profit_factor": 4,
        }
    )


def _flatten_trade_metadata(trades: pd.DataFrame) -> pd.DataFrame:
    """Flatten trade metadata into columns for easier review."""

    if trades.empty or "metadata" not in trades.columns:
        return trades.copy()
    metadata = pd.json_normalize(trades["metadata"]).add_prefix("meta_")
    return pd.concat([trades.drop(columns=["metadata"]).reset_index(drop=True), metadata], axis=1)


def _save_equity_png(
    curves: dict[str, pd.DataFrame],
    output_path: Path,
    title: str,
    config: AppConfig,
) -> None:
    """Save a simple equity-curve PNG without requiring matplotlib."""

    width, height = 1200, 720
    margin_left, margin_right = 90, 40
    margin_top, margin_bottom = 70, 90
    plot_left, plot_right = margin_left, width - margin_right
    plot_top, plot_bottom = margin_top, height - margin_bottom

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    draw.text((margin_left, 24), title, fill="#111827", font=font)
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill="#9ca3af", width=1)
    draw.line((plot_left, plot_top, plot_left, plot_bottom), fill="#9ca3af", width=1)

    prepared = _prepare_curves(curves, config)
    if not prepared:
        draw.text((plot_left + 20, plot_top + 20), "No executed trades", fill="#6b7280", font=font)
        image.save(output_path)
        return

    all_times = [point[0] for points in prepared.values() for point in points]
    all_values = [point[1] for points in prepared.values() for point in points] + [0.0]
    min_time, max_time = min(all_times), max(all_times)
    min_value, max_value = min(all_values), max(all_values)
    if min_time == max_time:
        max_time = min_time + pd.Timedelta(days=1)
    if min_value == max_value:
        min_value -= 1.0
        max_value += 1.0

    y_padding = max(100.0, (max_value - min_value) * 0.10)
    min_value -= y_padding
    max_value += y_padding

    draw.line(
        (
            plot_left,
            _scale_y(0.0, min_value, max_value, plot_top, plot_bottom),
            plot_right,
            _scale_y(0.0, min_value, max_value, plot_top, plot_bottom),
        ),
        fill="#d1d5db",
        width=1,
    )

    for label, points in prepared.items():
        color = MODEL_COLORS.get(label, "#111827")
        chart_points = [
            (
                _scale_x(timestamp, min_time, max_time, plot_left, plot_right),
                _scale_y(equity, min_value, max_value, plot_top, plot_bottom),
            )
            for timestamp, equity in points
        ]
        if len(chart_points) == 1:
            x, y = chart_points[0]
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        else:
            draw.line(chart_points, fill=color, width=3)

    _draw_axis_labels(draw, font, min_time, max_time, min_value, max_value, plot_left, plot_right, plot_top, plot_bottom)
    _draw_legend(draw, font, list(prepared), plot_left, plot_bottom + 34)
    image.save(output_path)


def _prepare_curves(
    curves: dict[str, pd.DataFrame],
    config: AppConfig,
) -> dict[str, list[tuple[pd.Timestamp, float]]]:
    """Convert equity DataFrames to plotted timestamp/equity points."""

    prepared: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    for label, curve in curves.items():
        if curve.empty:
            continue
        timestamps = pd.to_datetime(curve["exit_time"], utc=True, errors="coerce").dt.tz_convert(
            config.market.exchange_timezone
        )
        points = [
            (timestamp, float(equity))
            for timestamp, equity in zip(timestamps, curve["equity"], strict=False)
            if pd.notna(timestamp)
        ]
        if points:
            prepared[label] = points
    return prepared


def _scale_x(
    timestamp: pd.Timestamp,
    min_time: pd.Timestamp,
    max_time: pd.Timestamp,
    plot_left: int,
    plot_right: int,
) -> int:
    total = (max_time - min_time).total_seconds()
    offset = (timestamp - min_time).total_seconds()
    return int(plot_left + (offset / total) * (plot_right - plot_left))


def _scale_y(
    value: float,
    min_value: float,
    max_value: float,
    plot_top: int,
    plot_bottom: int,
) -> int:
    return int(plot_bottom - ((value - min_value) / (max_value - min_value)) * (plot_bottom - plot_top))


def _draw_axis_labels(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
    min_time: pd.Timestamp,
    max_time: pd.Timestamp,
    min_value: float,
    max_value: float,
    plot_left: int,
    plot_right: int,
    plot_top: int,
    plot_bottom: int,
) -> None:
    """Draw compact chart labels."""

    for ratio in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y_value = min_value + ratio * (max_value - min_value)
        y = _scale_y(y_value, min_value, max_value, plot_top, plot_bottom)
        draw.line((plot_left - 4, y, plot_right, y), fill="#f3f4f6", width=1)
        draw.text((12, y - 6), f"${y_value:,.0f}", fill="#374151", font=font)

    for ratio in [0.0, 0.5, 1.0]:
        timestamp = min_time + (max_time - min_time) * ratio
        x = _scale_x(timestamp, min_time, max_time, plot_left, plot_right)
        draw.line((x, plot_bottom, x, plot_bottom + 4), fill="#9ca3af", width=1)
        draw.text((x - 34, plot_bottom + 12), timestamp.strftime("%Y-%m-%d"), fill="#374151", font=font)


def _draw_legend(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
    labels: list[str],
    x: int,
    y: int,
) -> None:
    """Draw a small color legend."""

    cursor = x
    for label in labels:
        color = MODEL_COLORS.get(label, "#111827")
        draw.line((cursor, y + 6, cursor + 24, y + 6), fill=color, width=3)
        draw.text((cursor + 30, y), label, fill="#111827", font=font)
        cursor += 230


if __name__ == "__main__":
    main()
