# Systematic Futures Backtesting Research Framework

Research framework for encoding, backtesting, and comparing discretionary NQ futures entry models under one shared execution and risk framework.

This project is designed to:

- Load and validate 1-minute OHLCV futures data.
- Generate standardized signal candidates from independent strategy models.
- Backtest all models through the same deterministic execution engine.
- Save auditable trade logs, skipped-trade logs, summary metrics, and equity curves.
- Integrate Databento historical data later without tying the research code to API calls.

## Project Status

Implemented:

- Databento parent-symbol CSV loader with highest-volume outright selection by Eastern trading session.
- Shared config, data validation, indicator helpers, signal schema, trade schema, execution engine, and metrics.
- Support & Resistance signal generator.
- Supply & Demand signal generator.
- ICT 2022-inspired signal generator.

Current data assumptions:

- Instrument: NQ front-month futures research series.
- Data: 1-minute OHLCV.
- Timezone: `America/New_York`.
- RTH: `09:30 <= bar timestamp < 16:00`.
- Last valid entry: a bar whose close is before `11:45`.
- Hard flat: `12:00`.
- Same-bar stop/target conflict: stop first.

## Quick Start

```python
from pathlib import Path

from src.config import DEFAULT_CONFIG
from src.data_loader import load_databento_parent_csv
from src.models import ict_model, sd_model, sr_model
from src.backtest.engine import run_backtest
from src.backtest.metrics import summarize_trades

data_path = Path("path/to/glbx-mdp3-20250516-20260516.ohlcv-1m.csv")
bars = load_databento_parent_csv(data_path, DEFAULT_CONFIG.market)

for name, model in {
    "support_resistance": sr_model,
    "supply_demand": sd_model,
    "ict_2022": ict_model,
}.items():
    signals = model.generate_signals(bars, DEFAULT_CONFIG)
    trades = run_backtest(bars, signals, DEFAULT_CONFIG)
    print(name, summarize_trades(trades))
```

## Databento Note

The supplied CSV was exported as Databento parent-symbol data using `NQ.FUT`, so it contains overlapping outright contracts and spread symbols. The loader removes spreads and selects the highest-volume outright contract for each Eastern trading session.

For a cleaner full research run, migrate future pulls to Databento continuous futures, e.g. `NQ.v.0` with `stype_in="continuous"`, and cache downloads locally before processing.
