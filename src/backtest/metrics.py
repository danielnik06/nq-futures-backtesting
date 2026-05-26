"""Performance metrics for futures strategy comparisons."""

from __future__ import annotations

import pandas as pd


def summarize_trades(trades: pd.DataFrame) -> dict[str, float | int | None]:
    """Compute core summary metrics from a trade log."""

    if trades.empty:
        return {
            "total_trades": 0,
            "executed_trades": 0,
            "net_pnl": 0.0,
            "win_rate": None,
            "profit_factor": None,
            "max_drawdown": 0.0,
        }

    executed = trades[trades["skipped_reason"].isna()].copy()
    if executed.empty:
        return {
            "total_trades": int(len(trades)),
            "executed_trades": 0,
            "net_pnl": 0.0,
            "win_rate": None,
            "profit_factor": None,
            "max_drawdown": 0.0,
        }

    pnl = executed["pnl_dollars"].astype(float)
    winners = pnl[pnl > 0]
    losers = pnl[pnl < 0]
    equity = pnl.cumsum()
    drawdown = equity - equity.cummax()

    return {
        "total_trades": int(len(trades)),
        "executed_trades": int(len(executed)),
        "net_pnl": float(pnl.sum()),
        "average_trade": float(pnl.mean()),
        "win_rate": float((pnl > 0).mean()),
        "profit_factor": _profit_factor(winners, losers),
        "max_drawdown": float(drawdown.min()),
    }


def equity_curve(trades: pd.DataFrame) -> pd.DataFrame:
    """Return an equity curve from executed trades."""

    if trades.empty:
        return pd.DataFrame(columns=["exit_time", "pnl_dollars", "equity"])

    executed = trades[trades["skipped_reason"].isna()].copy()
    if executed.empty:
        return pd.DataFrame(columns=["exit_time", "pnl_dollars", "equity"])

    executed = executed.sort_values("exit_time")
    executed["equity"] = executed["pnl_dollars"].astype(float).cumsum()
    return executed[["exit_time", "pnl_dollars", "equity"]]


def _profit_factor(winners: pd.Series, losers: pd.Series) -> float | None:
    gross_loss = abs(float(losers.sum()))
    if gross_loss == 0:
        return None
    return float(winners.sum()) / gross_loss

