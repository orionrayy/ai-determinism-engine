# Hustler Capital Engine — MAGICUSDT Futures Research v0.1

**Status:** READ_ONLY_RESEARCH / NO_TRADE  
**Instrument:** Binance USDⓈ-M MAGICUSDT perpetual (symbol must be verified by a live scan)  
**Runtime:** Python 3.10+, standard library only; Termux-friendly  
**Order execution:** absent by design

This is a public-market-data research tool. It has no authenticated Binance account client, no credential storage, no balance/position reader, no order placement/cancel, no leverage or margin configuration, no transfer/withdrawal path, and no live trading mode. No screenshot-derived account balance, position or settings are stored in this public project.

## Implemented

- Public USDⓈ-M REST collector: exchange metadata/filters, server time, last price, 24h ticker, mark price/funding, order book, 5m/15m/1h/4h candles, open interest and public positioning context.
- Data integrity: active USDT perpetual validation; finite OHLCV; impossible OHLC rejection; exact close times; completed candles only; strict chronology; gap/duplicate rejection; server-clock skew, quote/candle freshness, crossed-book and spread gates; bounded HTTP responses/retries.
- Deterministic indicators: EMA20/EMA50, Wilder RSI14, ATR14, relative volume, 20-bar breakout/breakdown and multi-timeframe direction checks.
- Explicit costs: taker commission both sides, measured book spread, slippage both sides, current funding and expected funding events, plus net-edge buffer. Unknown fees/slippage/funding interval block eligibility.
- Exchange sizing: price tick, LOT_SIZE/MARKET_LOT_SIZE, quantity steps, min/max notional. Fixed-margin and fixed-notional scenarios are separate; requested size is never silently increased to satisfy exchange filters.
- SQLite WAL evidence ledger. Identical report replay is a no-op; inconsistent same-identity payload fails closed.
- Offline unit tests and free GitHub Actions validation. No Binance key or repository secret is required.

## Termux

```sh
pkg update
pkg install python -y
mkdir -p ~/hustler-magic
cd ~/hustler-magic
# Copy magic_engine.py, test_magic_engine.py and config.example.json here.
python magic_engine.py self-test
python magic_engine.py scan --config config.example.json --db state/magic.sqlite3 --json
```

Analyze an existing snapshot and inspect the local ledger:

```sh
python magic_engine.py analyze --snapshot state/latest_magic_snapshot.json --config config.example.json --db state/magic.sqlite3 --json
python magic_engine.py status --db state/magic.sqlite3 --json
python -m unittest -v
```

Python's standard library only: `urllib`, `json`, `sqlite3`, `decimal`. No NumPy, pandas, TA-Lib, Torch, browser automation or large ML dependency is required. Network access is needed only for `scan`; tests are offline. The collector checks Futures server time and blocks when local clock skew exceeds 10 seconds.

## Sizing and risk semantics

`config.example.json` contains illustrative scenario values only. They are not inferred account balance, authenticated exchange settings, a recommendation or a promise of affordability. Edit a private local config only after independently checking the account and exchange rules. Do not upload account screenshots, balances, positions, wallet details or API credentials to this public repository.

The current contract's actual notional/quantity filters are fetched at scan time. If the configured size is below minimum, status remains NO_TRADE. No automatic size escalation is allowed. A margin budget and order notional are different exposures; the report keeps them separate.

## Decision and evidence boundaries

A directional research candidate needs aligned 4h, 1h and 15m bias plus a 5m 20-bar breakout/breakdown, relative volume >=1.2 and a non-exhausted RSI. Open interest and long/short ratios are context only; a single order-book imbalance is never treated as a forecast.

Status remains NO_TRADE in this release because paper and live execution are disabled. This is not a trade signal. Missing/stale/inconsistent data, contract filters, fee tier or slippage calibration blocks eligibility.

The scanner infers funding interval from recent settlement history rather than assuming an 8-hour interval. User-specific commission must be confirmed through the account UI or official authenticated account interface; do not paste API secrets into chat or the repository.

Scheduled GitHub Actions artifacts are short-retention diagnostics, not a durable cross-run database. Keep durable research history on Termux or in a separately reviewed state store.

## Deliberate non-goals

- No API key, signed endpoint, account-balance/position endpoint or credential storage.
- No order, leverage/margin configuration, cancel, TP/SL, transfer or withdrawal route.
- No forced size increase, averaging down, martingale or forced LONG/SHORT.
- No model/LLM confidence as an authority for a trade.
- No collection or publication of screenshot-derived personal account data.

## Next evidence gates

1. Verify the public symbol/contract and filters with a live read-only scan.
2. Run the collector on the user's actual Android/Termux device and reconcile results with the exchange UI without exporting private account data.
3. Preserve >=30 days of gap-free completed candles and timestamped order-book/funding/OI observations.
4. Freeze rules before chronological development/validation/untouched holdout evaluation with realistic fees, spread, slippage and funding.
5. Forward-paper for >=30 calendar days and >=100 valid closed simulated trades; extend the sample rather than weaken the threshold when too few trades occur.
6. Prove SQLite restart/replay, risk-limit, kill switch and uncertain-outcome handling.
7. Any future live execution requires a separate project, security/risk review and explicit authorization.

Passing unit tests validates fixture behavior only. It does not prove current market availability, positive market edge, profitability, live API success or Android device acceptance.
