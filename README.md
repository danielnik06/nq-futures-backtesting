# Quantitative Futures Backtesting Framework

A systematic research framework for encoding, backtesting, and validating
discretionary NQ futures trading strategies using 3 years of 1-minute OHLCV
data sourced via the Databento API.

Built as a portfolio project combining domain knowledge in futures day trading
with quantitative research methodology, including signal generation,
walk-forward validation, and systematic experimentation.

---

## Key Results

| Model | OOS Trades | OOS Net PnL | OOS Win Rate | OOS Profit Factor |
|---|---:|---:|---:|---:|
| Support & Resistance | 71 | +$9,421 | 49.30% | 1.5757 |
| Supply & Demand | 87 | +$6,667 | 44.83% | 1.3692 |
| ICT 2022 | 62 | +$4,512 | 45.16% | 1.4661 |

*Out-of-sample period: May 2025 to May 2026 (1 year, never seen during development)*  
*1 contract, $20/point, 0.50pt slippage per side, $4 round-trip commission*

---

## Models

**Support & Resistance (S&R)**  
Trades rejections from four key market reference levels: prior day high,
overnight high, overnight low, and opening range high, with direction
constrained by level type. Only longs from demand levels, only shorts from
supply levels.

**Supply & Demand (S&D)**  
Detects Rally-Base-Rally demand zones on 1-minute bars using a 3-candle
pattern: a bullish impulse leg, 1-3 consolidation candles, then another
bullish leg. Enters on zone proximal touch with confirmation, fixed 20-point
stop, and 2R target.

**ICT 2022**  
Four-step sequential model: liquidity sweep aligned with daily bias, price
taps a synthetic 15-minute fair value gap, Change in State of Delivery
displacement candle, then entry on retrace into an Inversion Fair Value Gap.
Bias detection window extends to 10:00 AM Eastern Time.

---

## Methodology

- All three models share an identical execution engine, session rules,
  slippage model, and output format for direct comparison.
- Development used systematic A/B experimentation, changing one variable at a
  time to isolate performance drivers before modifying rules.
- A diagnostics layer with funnel analysis tracked signal attrition at every
  stage of each model's logic.
- Lookahead bias in overnight level calculation was identified and corrected
  during development.
- Walk-forward validation used a 2-year in-sample period (2023-2025) and a
  1-year out-of-sample period (2025-2026), with no parameter changes between
  periods.

---

## Honest Limitations

- All three models were developed and optimized on 2025-2026 data.
- In-sample performance on 2023-2025 was negative for all three models,
  suggesting regime-dependent behavior. The models appear to perform better in
  trending, lower-volatility market conditions.
- One year of out-of-sample data is not sufficient to draw statistically robust
  conclusions.
- Results reflect 1 contract. Position sizing, portfolio-level risk, and
  capital requirements are not addressed.

---

## Project Structure

```text
src/
  models/         sr_model.py, sd_model.py, ict_model.py
  backtest/       execution engine, metrics
  data_loader.py  Databento CSV and continuous contract loader
  diagnostics.py  funnel analysis, trade review, slippage sensitivity
  pipeline.py     end-to-end orchestration

scripts/
  run_walk_forward.py              primary validation script
  run_diagnostics.py               diagnostics and funnel reports
  run_ict_intraday_bias_experiment.py
  databento_nq_workflow.py         data download utility

results/
  walk_forward_validation/         IS/OOS summary, equity curves
  diagnostics_.../                 funnel summaries, slippage sensitivity
  data_quality_checks/             contract continuity verification
```

---

## How to Reproduce

**Requirements**

```bash
pip install pandas numpy matplotlib seaborn databento pyarrow
```

**Data**  
Download NQ.v.0 continuous OHLCV-1m from [Databento](https://databento.com)
and place it in `data/raw/databento/`. A Databento API key is required.

**Run walk-forward validation**

```bash
python scripts/run_walk_forward.py
```

Results save to `results/walk_forward_validation/`.

---

## Tech Stack

- **Python**: pandas, NumPy, Matplotlib
- **Databento API**: historical 1-minute NQ futures data
- **Git / GitHub**: version control
- **VS Code**: development environment

---

## Data

3 years of NQ.v.0 continuous front-month futures, 1-minute OHLCV  
Source: Databento CME Globex MDP 3.0  
Period: May 2023 to May 2026  
Total bars: 1,062,065  

Data files are excluded from this repository (`.gitignore`) due to size and
proprietary licensing.
