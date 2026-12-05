# Sample data

`make run` uses **synthetic data generated from `run.seed`** (see `config/default.toml`), so nothing has to be downloaded. Small committed fixtures for replay tests are added here in Phase 2.

## Canonical CSV format (replay, `data.format = "canonical"`)

One row per event, header required, integers only:

| column | meaning |
|--------|---------|
| `ts_ns` | event time, nanoseconds, non-decreasing |
| `kind` | `book` or `trade` |
| `bid_px`, `bid_qty`, `ask_px`, `ask_qty` | best bid/ask in ticks/lots (`book` rows; empty = side absent) |
| `trade_px`, `trade_qty` | trade price/size (`trade` rows) |
| `aggressor` | `B` (buyer-initiated) or `S` (`trade` rows) |

Rows that are crossed, locked, off the tick grid, non-positive, non-monotonic or malformed are quarantined and counted, never raised (invariant I-13).

## Real data (optional, git-ignored under `data/raw/`)

- **LOBSTER samples** (NASDAQ, reconstructed from TotalView-ITCH): one `message` and one `orderbook` CSV per ticker-day; prices are integers equal to dollars × 10,000, so `price_divisor = 100` converts them exactly to $0.01 ticks. Use with `config/scenarios/replay_lobster.toml`.
- **Binance public data** (`data.binance.vision`): USD-M futures `bookTicker` and `trades` daily files, for throughput and stress tests.
