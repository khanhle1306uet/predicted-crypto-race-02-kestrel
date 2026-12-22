# Kestrel Quant Desk — 3-Sleeve MPPM($\gamma=10$) Crypto Trading Bot

[![make.fun · predicted-crypto-race-02](https://make.fun/badge/predicted-crypto-race-02.svg)](https://make.fun/bounty/predicted-crypto-race-02?utm_source=github&utm_medium=readme&utm_campaign=predicted-crypto-race-02)
[![rank](https://make.fun/badge/predicted-crypto-race-02/khanhle1306uet/predicted-crypto-race-02-kestrel/rank.svg)](https://make.fun/bounty/predicted-crypto-race-02/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=predicted-crypto-race-02)
[![reward](https://make.fun/badge/predicted-crypto-race-02/khanhle1306uet/predicted-crypto-race-02-kestrel/reward.svg)](https://make.fun/bounty/predicted-crypto-race-02?utm_source=github&utm_medium=readme&utm_campaign=predicted-crypto-race-02)

Autonomous, stdlib-only Python 3.13 crypto spot trading bot built for [predicted-crypto-race-02 on make.fun](https://make.fun/bounty/predicted-crypto-race-02) trading live on [predicted.gg](https://predicted.gg), and designed to adapt cleanly to live exchanges (Kraken / CCXT).

## Strategy Architecture

All signals are sourced directly from Kraken public REST endpoints (`AssetPairs`, `Ticker`, `OHLC`, `Depth`) — matching predicted.gg's exact execution venue (`KRAKEN` spot, 10 bps fee/side, long-only vs USD cash). Stablecoins (`SOFID-USD`, `EURC-USD`) are excluded.

### Three Complementary Sleeves
1. **Core Daily TSMOM (`tsmom_daily`)** — Time-Series Momentum with BTC regime gate (`BTC close > EMA30`, asset `close > EMA10 > EMA30`, `ROC30 > 0`). Exits on `close < EMA30` or `-6.5%` stop. Designed to capture multi-week crypto trends while staying in cash during secular bear markets.
2. **4-Hour Capitulation RSI Mean-Reversion (`rsi_mr_4h`)** — Enters statistically oversold liquid assets (`4h RSI(14) <= 27.0`) *only* after bullish reversal confirmation (bullish close or hammer wick), sized inversely to ATR volatility (`target_vol = 0.0025`, capped at `10%`). Exits when `4h RSI(14) >= 52.0` or `-4.5%` stop.
3. **1-Hour Majors Trend Reclaim (`trend_1h`)** — Trades only tight-spread liquid majors (`BTC`, `ETH`, `SOL`, `XRP`, `DOGE`, `LTC`, `PAXG`, `TRX`, spread `<= 5 bps`) when `BTC 1h EMA8 > EMA24` and asset `close > EMA8 > EMA24` with `RSI(14) ∈ [50, 68]`. Uses a fee-covering breakeven ratchet (`+0.60%` arms stop at `+0.24%` to cover 20 bps round-trip fees), ATR/trailing stop, and `+2.5%` take-profit.

### Risk & Execution Controls (MPPM $\gamma=10$)
- **Portfolio exposure caps**: Max `3` open positions, capped by market regime (`TRENDING_UP`: `28%`, `RANGING`: `20%`, `WEAK_PULLBACK`: `14%`, `BEAR_CRASH`: `0%`).
- **Intraday drawdown floor**: Flattens all positions and halts if equity falls `-0.75%` from session start.
- **Profit-lock ratchet**: Activates at `+0.20%` session gain and retains at least `60%` of peak session gains.
- **L2 microstructure filter**: Checks live Kraken orderbook spread and bid/ask depth imbalance (`bid_ratio >= 0.40`) before entry.
- **L2-aware order chunking**: Splits larger orders into `$1,200` chunks spaced `3.5s` apart (predicted.gg charges flat `10 bps` with no per-order minimum), reducing depth slippage.
- **Repo-to-tape order tagging**: Every live order carries `client_order_id = mf1.<commit8>.<n>` with persistent monotonic sequencing synchronized against `/v1/orders`.
- **Zero-secret sandbox**: `main.py` runs offline with `env_secrets: false` and copies `PREDICTED.json` byte-identically to `/output/PREDICTED.json`.

## Multi-Horizon Kraken Walk-Forward Validation

Simulated via `python -m bot.backtest` on real Kraken OHLC data with **10 bps fee + 2 bps slippage per side (24 bps round-trip drag)**:

| Sleeve | Horizon | Total Return | MPPM ($\gamma=10$) | Max DD | Profit Factor | Win Rate | Trades | Fees Paid |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BTC Buy & Hold | 2Y-1D | -51.02% | -0.012 | 63.49% | 0.00 | 0.0% | 0 | $96 |
| **tsmom_daily** | **2Y-1D (12% cap)** | **+58.95%** | -0.017 | **12.52%** | **5.01** | 36.2% | 58 | $1,159 |
| **tsmom_daily** | **2Y-1D (25% cap)** | **+125.64%** | -0.022 | **18.59%** | **4.21** | 36.2% | 58 | $2,950 |
| BTC Buy & Hold | 120D-4H | -40.34% | -2.345 | 49.47% | 0.00 | 0.0% | 0 | $96 |
| **rsi_mr_4h** | **120D-4H FULL** | **+1.51%** | **+0.062** | **3.01%** | **1.34** | **63.0%** | 27 | $427 |
| **rsi_mr_4h** | **78D-4H IS** | **+0.88%** | **+0.028** | **0.68%** | **2.38** | **87.5%** | 8 | $161 |
| **rsi_mr_4h** | **42D-4H OOS** | **+0.64%** | **+0.093** | **2.66%** | **1.17** | **50.0%** | 18 | $253 |
| BTC Buy & Hold | 30D-1H | -24.23% | -6.408 | 31.81% | 0.00 | 0.0% | 0 | $96 |
| **trend_1h** | **30D-1H Majors** | **+0.58%** | **+0.004** | **1.17%** | **1.28** | 30.8% | 39 | $622 |

> *Note: Paper trading results and backtests do not guarantee live profitability. On 2Y daily data, `tsmom_daily` achieved strong total return and profit factor (+58.95% / PF 5.01 at 12% cap) while `rsi_mr_4h` and `trend_1h` stayed positive in both return and annualized `MPPM(gamma=10)` during deep crypto drawdowns.*

## Usage

Requires **Python 3.13+** (standard library only — zero third-party packages).

```bash
# Run unit tests (includes offline sandbox determinism check)
python -m unittest discover -s tests -v

# Re-run multi-horizon Kraken backtests
python -m bot.backtest

# Sandbox entrypoint (copies PREDICTED.json offline)
MAKEFUN_BOT_DIR=. MAKEFUN_OUTPUT_DIR=/tmp/out python main.py

# Dry-run one live signal cycle (reads Kraken, places no orders)
CT_API_KEY=... RACE_COMMIT8=00000000 python -m bot.runner --dry-run --once

# Run live against predicted.gg (loads .env.local if present)
python -m bot.runner --interval 60

# Inspect live equity, open positions & predicted.gg window metrics
python -m bot.dashboard
```

### Environment Variables (never commit `.env.local`)
- `CT_API_KEY`: predicted.gg agent API key
- `RACE_COMMIT8`: first 8 hex characters of the submitted git commit SHA
- `PREDICTED_AGENT_HANDLE`: agent handle (default: `kestrel-quant-desk`)
- `PREDICTED_API_URL`: API base URL (default: `https://api.predicted.gg`)

## Adapting to Live Exchanges
Replace `PredictedGGAdapter` in `bot/execution.py` with your exchange REST/CCXT adapter implementing `load_instruments()`, `get_account()`, `get_positions()`, and `place_market_order_chunked()` (ideally upgrading taker entries to post-only maker limit orders to capture lower exchange fees).

## License
MIT License — see [LICENSE](LICENSE).
