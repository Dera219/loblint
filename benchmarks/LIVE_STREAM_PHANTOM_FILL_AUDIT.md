# Live Multi-Venue Order-Book & Passive Phantom-Fill Audit (`loblint v0.1.0`)

Empirical audit run on 2026-12-31 across **32,449 canonical fixed-point events** captured from three live public venues (**Polymarket CLOB**, **Hyperliquid Perpetuals**, and **Binance Spot `BTCUSDT`, `ETHUSDT`, and `SOLUSDT`**) using `loblint==0.1.0`.

## 1. Clean Single-Instrument Feed Verification (Zero-False-Positive Gate)

| Live Venue & Feed | Markets / Symbols | Canonical Resting L2 Events | Invariants Checked | False-Positive Defects |
| :--- | :--- | :---: | :--- | :---: |
| **Polymarket CLOB** (`YES`/`NO` paired binary books) | 15 active binary pairs (30 tokens) | `4,896` | `LOB001`..`LOB012` (`0.001` tick grid, `YES_bid + NO_bid <= $1.000` `LOB010`) | `0` (`0 / 15` markets) |
| **Hyperliquid L2** (`l2Book` perpetual snapshots) | `BTC`, `ETH`, `SOL`, `HYPE` | `160` | `LOB001`..`LOB012` (`F_SNAPSHOT` + `F_LAST` commit gate) | `0` (`0 / 4` books) |
| **Binance Spot L2** (sequential `lastUpdateId` deltas) | `BTCUSDT`, `ETHUSDT`, `SOLUSDT` | `12,785` | `LOB001`..`LOB012` (`$0.01` tick grid, `U <= prev_u + 1` continuity) | `0` (`0 / 3` symbols) |
| **Total Clean Resting L2 Events** | **22 live order books** | **17,841** | **All 12 microstructure invariants** | **`0`** |

On Polymarket binary pairs, resting `YES_best_bid + NO_best_bid` ranged from `$0.997` to `$0.999` (`<= $1.000` complement ceiling) while `YES_best_ask + NO_best_ask` ranged from `$1.001` to `$1.003`. When `BTC` and `ETH` Hyperliquid frames were intentionally multiplexed onto a single channel without per-instrument demuxing, `loblint` flagged `40 / 40` foreign levels (`LOB009_CROSS_INSTRUMENT`).

## 2. Live Binance `depthUpdate` + `aggTrade` Phantom-Fill & Reconnect-Gap Study

Across live `BTCUSDT` (`7,810` events, `1,166` real `aggTrades`), `ETHUSDT` (`5,689` events, `595` real `aggTrades`), and `SOLUSDT` (`1,109` events, `62` real `aggTrades`), `loblint`'s pessimistic tail-cancel `ShadowPassiveMaker` measured passive limit-fill corruption across four real ingestion regimes:

| Symbol | Ingestion Regime | Events | Defects Flagged | Clean Passive Fills | Corrupted (Phantom) Fills | Phantom Fill Share | Post-`sanitize` Defects / Corrupted Fills |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BTCUSDT` | Snapshot-anchored L2 + `aggTrade` (350ms book vs 1ms trade lag) | `7,810` | `1,079` (`LOB008` sub-interval trade-throughs) | `1,082` | `0` | `0.00%` | `0` / `0` (`idempotent=True`) |
| `BTCUSDT` | Mid-stream packet drop / reconnect without re-snapshot | `4,438` | `2,781` (`LOB001=1`, `LOB008=902`, `LOB012=1,878`) | `902` | `380` | **`29.64%`** | `0` / `0` (`idempotent=True`) |
| `BTCUSDT` | Unanchored WebSocket delta recording (no initial `F_SNAPSHOT`) | `7,610` | `7,610` (`LOB012=7,610`) | `0` | `999` (`+0.577 bps`) | **`100.00%`** | `0` / `0` (`idempotent=True`) |
| `ETHUSDT` | Mid-stream packet drop / reconnect without re-snapshot | `3,344` | `1,923` (`LOB001=1`, `LOB008=406`, `LOB012=1,516`) | `407` | `204` | **`33.39%`** | `0` / `0` (`idempotent=True`) |
| `ETHUSDT` | Unanchored WebSocket delta recording (no initial `F_SNAPSHOT`) | `5,489` | `5,489` (`LOB012=5,489`) | `0` | `526` (`+0.740 bps`) | **`100.00%`** | `0` / `0` (`idempotent=True`) |
| `SOLUSDT` | Mid-stream packet drop / reconnect without re-snapshot | `711` | `292` (`LOB001=1`, `LOB008=19`, `LOB012=272`) | `21` | `23` | **`52.27%`** | `0` / `0` (`idempotent=True`) |
| `SOLUSDT` | Unanchored WebSocket delta recording (no initial `F_SNAPSHOT`) | `909` | `909` (`LOB012=909`) | `0` | `12` (`+3.260 bps`) | **`100.00%`** | `0` / `0` (`idempotent=True`) |

## Key Engineering Takeaways for Backtest Pipelines

1. **A single un-reanchored WebSocket packet drop corrupts 29% to 52% of passive maker fills**: When `depthUpdate` packets drop mid-session while `aggTrade` prints continue streaming, stale resting levels remain frozen on the book and fabricate `29.64%` (`BTCUSDT`) to `52.27%` (`SOLUSDT`) phantom passive fills.
2. **Coarse L2 cadence (`@depth@100ms` or polled snapshots) vs `1ms` `aggTrade` creates measurable `LOB008` async trade-throughs**: `loblint` isolates exact trade prints executing outside the resting `[best_bid, best_ask]` between L2 updates so queue-position simulators do not misattribute sub-interval price moves as queue fills.
3. **Deterministic `loblint sanitize` eliminates 100% of post-gap phantom fills**: `loblint sanitize` inserts an explicit `CLEAR` + `GAP_RESET` fence on `LOB001`/`LOB005`/`LOB012`, dropping remaining defects and corrupted passive fills to `0` across both Parquet and `hftbacktest` v2 `.npz` outputs while satisfying `sanitize(sanitize(T)) == sanitize(T)`.

## Reproduce

```bash
uvx --from "loblint[parquet]" loblint verify your_capture.jsonl --require-snapshot --tick-size 0.01
uvx --from "loblint[parquet]" loblint sanitize your_capture.jsonl -o clean_feed.npz --format hftbacktest --require-snapshot
```
