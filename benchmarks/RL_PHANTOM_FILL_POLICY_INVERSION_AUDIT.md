# Closed-Loop RL Policy Inversion & WebSocket Sequence-Gap Phantom-Fill Audit (`loblint v0.2.0`)

Empirical closed-loop reinforcement-learning market-making study executed through the C++20 `loblint==0.2.0` engine (`60` training sessions, `100` paired out-of-sample sessions, `1,200` 10ms intervals/session, `2.5%` mid-stream WebSocket packet-drop hazard without REST re-snapshot).

## 1. Extending Zhang et al. (`arXiv:2612.42444v1`, Dec 26, 2026) to Transport Gaps & Policy Learning

Zhang et al. (*When Backtests Lie: Execution Assumptions in Learned Market Making*, Univ. of Toronto, Dec 26, 2026) demonstrated that vendor MBO aggressor-fill normalization artifacts on CME ES futures create `2%–5%` phantom passive fills (`+3.5` ticks markout). `loblint v0.2.0` extends this analysis to **un-reanchored WebSocket transport sequence drops** (where `29.64%–52.27%` of passive fills on live Binance/SOL captures and `98.08%` on recurring mid-session drops are phantom) and quantifies **closed-loop RL safety-policy inversion**:

| Evaluation Metric (`100` Paired OOS Sessions) | Measured Value |
| :--- | ---: |
| C++20 `loblint` Mean Phantom Passive Fill Share (Unsanitized WS) | **`98.08%`** |
| Post-`loblint.sanitize_events()` Remaining Defects (`LOB001`..`LOB013`) | **`0`** |
| Learned RL Action When Feed Is Stale (`>25 ms` gap: `flat / long / short`) | `QUOTE_TIGHT_1T / QUOTE_TIGHT_1T / QUOTE_WIDE_3T` |
| Stale-Feed `1`-Tick Tight-Quoting Rate Learned on Raw Tape | **`46.87%`** |
| Unsanitized L2+Trade Backtest Mean PnL (Session Sharpe) | **`+68.38` ticks (`+0.847`)** |
| `loblint`-Sanitized Backtest Mean PnL (`CLEAR + GAP_RESET` fenced) | `+24.92` ticks |
| True Physical Exchange Mean PnL of Raw-Trained Policy (Session Sharpe) | **`-18.85` ticks (`-0.056`)** |
| Paired Backtest-Minus-Live Illusion (`paired t-stat`, `df = 99`) | **`+87.22` ticks (`t = +2.66`)** |

## 2. New C++20 Microstructure Invariants in `loblint v0.2.0`

- **`LOB013_TRANSIENT_CROSS_CANCEL` (`nkaz001/hftbacktest#345` Guard)**: Flags and deterministically elides unexecuted crossing `ADD + CANCEL` order pairs that leave resting opposite-side depth intact on the tape yet overwrite `best_ask`/`best_bid` to `NaN` in `HashMapMarketDepth` and `ROIVectorMarketDepthBacktest`.
- **Per-Leg `BookPhase` Isolation (`OSS-LOBLINT-03`)**: Tracks `Unanchored / SnapshotSyncing / Continuous / GapDegraded` independently per leg on paired Polymarket `YES`/`NO` feeds so anchoring one leg never masks `LOB012_UNANCHORED_DELTA` on the complement leg.
- **Full 16-Bit `channel_id` Tables & DBN `UNDEF_TIMESTAMP` Safety (`OSS-LOBLINT-01`, `OSS-LOBLINT-02`, `OSS-LOBLINT-04`)**: Eliminates `mod 64` CME MDP 3.0 channel aliasing, guards `UINT64_MAX` / `F_BAD_TS_RECV` timestamps against unsigned skew wraparound, and rejects `side=NONE` book mutations under `LOB007`.
