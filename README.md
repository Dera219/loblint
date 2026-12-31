# loblint

<p align="center">
  <img src="assets/social-preview.png" alt="loblint live BTCUSDT reconnect phantom-fill autopsy and gap-fenced sanitizer" width="100%">
</p>

Zero-allocation C++20 + Python L2/L3 orderbook feed verifier, passive phantom-fill estimator, and deterministic gap-fenced Parquet / `hftbacktest` sanitizer for Databento DBN, Polymarket CLOB, Hyperliquid, and Binance WebSocket tapes.

A single missed `F_SNAPSHOT` boundary, sequence gap, or uncrossed auction delta corrupts resting limit-order-book state for the remainder of a trading session and fabricates non-existent passive limit fills in backtests. `loblint` streams 64-byte cache-aligned fixed-point events (`10^-9` nano-units) through a slab-allocated C++20 L3/L2 state machine at multi-million events per second, isolates the exact fraction of backtest fills occurring inside corrupted windows, and writes idempotent gap-fenced Parquet or `hftbacktest` v2 `.npz` feeds.

## Live Multi-Venue Order-Book & Phantom-Fill Benchmark

Across **32,449 canonical fixed-point events** captured from live **Polymarket CLOB** (`15` binary `YES`/`NO` pairs, `4,896` levels), **Hyperliquid Perpetuals** (`BTC`, `ETH`, `SOL`, `HYPE`, `160` levels), and **Binance Spot** (`BTCUSDT`, `ETHUSDT`, `SOLUSDT` sequential L2 deltas + `1,823` real `aggTrades`) ([benchmarks/LIVE_STREAM_PHANTOM_FILL_AUDIT.md](benchmarks/LIVE_STREAM_PHANTOM_FILL_AUDIT.md)):

- **Zero False Positives**: `0` false alarms across all `17,841` clean single-instrument resting L2 events (`9.06 M msgs/sec` over `5,000,000` L3 MBO events on Apple Silicon `clang++ -O3`).
- **29.6% to 52.3% Phantom Passive Fills on Un-Reanchored Packet Drops**: Dropping a mid-session burst of `depthUpdate` packets while `aggTrade` prints keep streaming fabricates `29.64%` (`BTCUSDT`), `33.39%` (`ETHUSDT`), and `52.27%` (`SOLUSDT`) corrupted passive limit fills.
- **Deterministic Recovery**: `loblint sanitize` fences gap windows cleanly, reducing remaining defects and corrupted passive fills to `0` across Parquet and `hftbacktest` v2 `.npz` exports (`sanitize(sanitize(T)) == sanitize(T)`).

## Quickstart

```bash
uv tool install --python 3.12 "loblint[parquet]"
# or inside an active virtualenv:
pip install "loblint[parquet]"

# Verify a Databento DBN MBO tape or recorded Polymarket / Hyperliquid / Binance WebSocket JSONL
loblint verify raw_capture.jsonl --require-snapshot --tick-size 0.01

# Audit paired Polymarket YES/NO binary tokens for complement sum > $1.00 violations (LOB010)
loblint verify polymarket_clob.jsonl --pair-complement YES_TOKEN_ID:NO_TOKEN_ID

# Sanitize a corrupted capture into gap-fenced Parquet or hftbacktest v2 .npz
loblint sanitize binance_depth.jsonl -o clean_depth.parquet --require-snapshot
loblint sanitize databento_mbo.dbn -o hft_ready.npz --format hftbacktest

# Run the native C++20 L3 MBO 1,000,000-event throughput benchmark
loblint bench -n 1000000
```

## 12 Deterministic Microstructure Invariants

| Code | Invariant | Trigger Condition |
| :--- | :--- | :--- |
| `LOB001` | Sequence Gap | Non-monotonic channel `seq` or broken Binance `U <= prev_u + 1` / `pu` continuity |
| `LOB002` | Persistent Crossed Book | `best_bid >= best_ask` surviving past atomic `F_LAST` packet commit in `Continuous` phase |
| `LOB003` | Orphan Cancel / Modify | L3 `Cancel` or `Modify` targeting unknown `order_id` while anchored |
| `LOB004` | Duplicate / Ghost Order | `Add` colliding with an active `order_id` in the slab table |
| `LOB005` | Torn Snapshot Burst | Multi-record `F_SNAPSHOT` burst interrupted by non-snapshot delta before `F_LAST` |
| `LOB006` | Timestamp Inversion | `ts_event_ns > ts_recv_ns + skew_tol` or non-monotonic channel `ts_recv_ns` |
| `LOB007` | Grid / Overflow Violation | Off-grid tick price, zero-quantity `Add`/`Trade`, or 128-bit L3 level total exceeding `UINT64_MAX` |
| `LOB008` | Phantom Trade-Through | On-book trade print strictly outside resting `[best_bid, best_ask]` in `Continuous` phase |
| `LOB009` | Cross-Instrument Leak | Foreign `instrument_id` delta multiplexed into single-book channel |
| `LOB010` | Binary Complement Violation | Paired Polymarket `YES` + `NO` resting bids summing above `$1.00 + fee_tol` at packet commit |
| `LOB011` | Heartbeat Freeze | Inter-message receive gap exceeding active-hours heartbeat threshold |
| `LOB012` | Unanchored Delta | Incremental delta arriving before initial or post-reconnect `F_SNAPSHOT` anchor |

## License

MIT
