"""Closed-loop RL market-making policy-inversion & phantom-fill overfitting benchmark (`loblint v0.2.0`).

Extends Zhang et al. (Univ. of Toronto, Dec 26, 2026, arXiv:2612.42444v1) from static vendor MBO
aggressor-fill bias to closed-loop policy learning on WebSocket sequence-gap streams verified and
sanitized by C++20 `loblint`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from loblint.ffi import (
    CANONICAL_EVENT_DTYPE,
    LobAuditConfig,
    LobEventKind,
    LobFlags,
    LobSide,
    LobStatus,
    sanitize_events,
    verify_events,
)

TICK_NANO = 10_000_000  # $0.01 in 1e-9 fixed-point units
ACTION_NAMES = ("PULL_QUOTES", "QUOTE_WIDE_3T", "QUOTE_TIGHT_1T")


@dataclass(frozen=True)
class RlPolicyInversionReport:
    train_sessions: int
    oos_sessions: int
    mean_phantom_fill_pct: float
    post_sanitize_defects: int
    learned_stale_actions: dict[str, str]
    stale_tight_quote_rate: float
    raw_backtest_mean_ticks: float
    raw_backtest_sharpe: float
    sanitized_backtest_mean_ticks: float
    physical_live_mean_ticks_raw_policy: float
    physical_live_sharpe_raw_policy: float
    backtest_minus_live_illusion_ticks: float
    paired_t_stat_illusion: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_ws_drop_session_pair(
    seed: int,
    *,
    n_steps: int = 1200,
    drop_prob: float = 0.025,
    drop_len: int = 35,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(clean_physical_exchange_tape, dropped_websocket_capture_tape)`."""
    rng = np.random.default_rng(seed)
    mid_ticks = 100_000

    clean_rows: list[tuple[Any, ...]] = []
    raw_rows: list[tuple[Any, ...]] = []

    seq = 1
    ts = 1_000_000_000

    for arr in (clean_rows, raw_rows):
        arr.append(
            (
                ts,
                ts + 50,
                0,
                seq,
                (mid_ticks - 1) * TICK_NANO,
                100,
                1,
                0,
                int(LobEventKind.LEVEL_SET),
                int(LobSide.BID),
                int(LobFlags.F_SNAPSHOT),
                int(LobStatus.CONTINUOUS),
            )
        )
        arr.append(
            (
                ts,
                ts + 50,
                0,
                seq + 1,
                (mid_ticks + 1) * TICK_NANO,
                100,
                1,
                0,
                int(LobEventKind.LEVEL_SET),
                int(LobSide.ASK),
                int(LobFlags.F_SNAPSHOT | LobFlags.F_LAST),
                int(LobStatus.CONTINUOUS),
            )
        )
    seq += 2

    drop_remaining = 0
    prev_bid = mid_ticks - 1
    prev_ask = mid_ticks + 1

    for _ in range(n_steps):
        ts += 10_000_000
        if drop_remaining == 0 and rng.random() < drop_prob:
            drop_remaining = drop_len

        jump = int(rng.choice([-4, -2, -1, 0, 1, 2, 4], p=[0.06, 0.12, 0.17, 0.30, 0.17, 0.12, 0.06]))
        mid_ticks += jump
        new_bid = mid_ticks - 1
        new_ask = mid_ticks + 1

        b_upd = [
            (ts, ts + 50, 0, seq, prev_bid * TICK_NANO, 0, 1, 0, int(LobEventKind.LEVEL_SET), int(LobSide.BID), 0, 0),
            (ts, ts + 50, 0, seq + 1, prev_ask * TICK_NANO, 0, 1, 0, int(LobEventKind.LEVEL_SET), int(LobSide.ASK), 0, 0),
            (ts, ts + 50, 0, seq + 2, new_bid * TICK_NANO, 100, 1, 0, int(LobEventKind.LEVEL_SET), int(LobSide.BID), 0, 0),
            (
                ts,
                ts + 50,
                0,
                seq + 3,
                new_ask * TICK_NANO,
                100,
                1,
                0,
                int(LobEventKind.LEVEL_SET),
                int(LobSide.ASK),
                int(LobFlags.F_LAST),
                0,
            ),
        ]
        seq += 4
        clean_rows.extend(b_upd)
        if drop_remaining > 0:
            drop_remaining -= 1
        else:
            raw_rows.extend(b_upd)

        prev_bid, prev_ask = new_bid, new_ask

        if rng.random() < 0.65:
            is_buy_agg = rng.random() < 0.5
            tr_px = (new_ask if is_buy_agg else new_bid) * TICK_NANO
            tr_ev = (
                ts + 2_000_000,
                ts + 2_000_100,
                0,
                0,
                tr_px,
                10,
                1,
                0,
                int(LobEventKind.TRADE),
                int(LobSide.ASK if is_buy_agg else LobSide.BID),
                int(LobFlags.F_LAST),
                0,
            )
            clean_rows.append(tr_ev)
            raw_rows.append(tr_ev)

    return np.array(clean_rows, dtype=CANONICAL_EVENT_DTYPE), np.array(raw_rows, dtype=CANONICAL_EVENT_DTYPE)


def _replay_l2_backtest(
    events: np.ndarray,
    q_table: np.ndarray,
    *,
    train: bool,
    rng: np.random.Generator,
) -> tuple[float, float]:
    bids: dict[int, int] = {}
    asks: dict[int, int] = {}
    last_book_ts = 0
    tainted = False

    cash = 0.0
    inv = 0
    max_inv = 6
    last_valid_mid = 100_000.0
    stale_steps = 0
    stale_tight = 0
    alpha = 0.08
    eps = 0.18 if train else 0.0

    for ev in events:
        kind = int(ev["kind"])
        side = int(ev["side"])
        px = int(ev["price_nano"])
        qty = int(ev["qty_lots"])
        flags = int(ev["flags"])
        ts = int(ev["ts_event_ns"])

        if kind in (int(LobEventKind.CLEAR), int(LobEventKind.GAP_RESET)):
            bids.clear()
            asks.clear()
            tainted = True
            continue

        if kind == int(LobEventKind.LEVEL_SET):
            if flags & int(LobFlags.F_SNAPSHOT):
                bids.clear()
                asks.clear()
                tainted = False
            if tainted:
                continue
            book = bids if side == int(LobSide.BID) else asks
            if qty == 0:
                book.pop(px, None)
            else:
                book[px] = qty
            if (flags & int(LobFlags.F_LAST)) and bids and asks:
                bb, ba = max(bids), min(asks)
                if bb < ba:
                    last_book_ts = ts
                    last_valid_mid = 0.5 * (bb + ba) / TICK_NANO

        elif kind == int(LobEventKind.TRADE):
            if tainted or not bids or not asks:
                continue
            bb, ba = max(bids), min(asks)
            if bb >= ba:
                continue
            obs_mid = 0.5 * (bb + ba) / TICK_NANO
            last_valid_mid = obs_mid
            is_stale = int((ts - last_book_ts) > 25_000_000)
            inv_bin = 0 if inv == 0 else (1 if inv > 0 else 2)
            s_cur = (is_stale, inv_bin)

            if train and rng.random() < eps:
                act = int(rng.integers(0, 3))
            else:
                act = int(np.argmax(q_table[s_cur[0], s_cur[1]]))

            if is_stale:
                stale_steps += 1
                if act == 2:
                    stale_tight += 1

            if act == 0:
                my_bid, my_ask = None, None
            elif act == 1:
                my_bid = bb - 2 * TICK_NANO if inv < max_inv else None
                my_ask = ba + 2 * TICK_NANO if inv > -max_inv else None
            else:
                my_bid = bb if inv < max_inv else None
                my_ask = ba if inv > -max_inv else None

            r_step = -0.02 * (inv**2)
            if side == int(LobSide.BID) and my_bid is not None and px <= my_bid:
                inv += 1
                cash -= my_bid / TICK_NANO
                r_step += obs_mid - (my_bid / TICK_NANO)
            elif side == int(LobSide.ASK) and my_ask is not None and px >= my_ask:
                inv -= 1
                cash += my_ask / TICK_NANO
                r_step += (my_ask / TICK_NANO) - obs_mid

            if train:
                q_table[s_cur[0], s_cur[1], act] += alpha * (r_step - q_table[s_cur[0], s_cur[1], act])

    return cash + inv * last_valid_mid, stale_tight / max(1, stale_steps)


def _eval_physical_exchange(clean_events: np.ndarray, raw_events: np.ndarray, q_table: np.ndarray) -> float:
    true_quotes: dict[int, tuple[int, int]] = {}
    tbids: dict[int, int] = {}
    tasks: dict[int, int] = {}
    final_true_mid = 100_000.0
    for ev in clean_events:
        if int(ev["kind"]) == int(LobEventKind.LEVEL_SET):
            if int(ev["flags"]) & int(LobFlags.F_SNAPSHOT):
                tbids.clear()
                tasks.clear()
            b = tbids if int(ev["side"]) == int(LobSide.BID) else tasks
            if int(ev["qty_lots"]) == 0:
                b.pop(int(ev["price_nano"]), None)
            else:
                b[int(ev["price_nano"])] = int(ev["qty_lots"])
            if (int(ev["flags"]) & int(LobFlags.F_LAST)) and tbids and tasks:
                tbb, tba = max(tbids), min(tasks)
                if tbb < tba:
                    true_quotes[int(ev["ts_event_ns"])] = (tbb, tba)
                    final_true_mid = 0.5 * (tbb + tba) / TICK_NANO

    obs_bids: dict[int, int] = {}
    obs_asks: dict[int, int] = {}
    last_book_ts = 0
    cash = 0.0
    inv = 0
    max_inv = 6
    cur_tbb, cur_tba = 99_999 * TICK_NANO, 100_001 * TICK_NANO

    for ev in raw_events:
        ts = int(ev["ts_event_ns"])
        grid_ts = (ts // 10_000_000) * 10_000_000
        if grid_ts in true_quotes:
            cur_tbb, cur_tba = true_quotes[grid_ts]

        k = int(ev["kind"])
        side = int(ev["side"])
        px = int(ev["price_nano"])
        qty = int(ev["qty_lots"])
        flags = int(ev["flags"])

        if k == int(LobEventKind.LEVEL_SET):
            if flags & int(LobFlags.F_SNAPSHOT):
                obs_bids.clear()
                obs_asks.clear()
            b = obs_bids if side == int(LobSide.BID) else obs_asks
            if qty == 0:
                b.pop(px, None)
            else:
                b[px] = qty
            if (flags & int(LobFlags.F_LAST)) and obs_bids and obs_asks:
                last_book_ts = ts
        elif k == int(LobEventKind.TRADE) and obs_bids and obs_asks:
            obb, oba = max(obs_bids), min(obs_asks)
            if obb >= oba:
                continue
            is_stale = int((ts - last_book_ts) > 25_000_000)
            inv_bin = 0 if inv == 0 else (1 if inv > 0 else 2)
            act = int(np.argmax(q_table[is_stale, inv_bin]))
            if act == 0:
                my_bid, my_ask = None, None
            elif act == 1:
                my_bid = obb - 2 * TICK_NANO if inv < max_inv else None
                my_ask = oba + 2 * TICK_NANO if inv > -max_inv else None
            else:
                my_bid = obb if inv < max_inv else None
                my_ask = oba if inv > -max_inv else None

            if my_bid is not None and (my_bid >= cur_tba or (side == int(LobSide.BID) and px <= my_bid)):
                inv += 1
                cash -= my_bid / TICK_NANO
            elif my_ask is not None and (my_ask <= cur_tbb or (side == int(LobSide.ASK) and px >= my_ask)):
                inv -= 1
                cash += my_ask / TICK_NANO

    return cash + inv * final_true_mid


def evaluate_rl_phantom_fill_inversion(
    *,
    train_sessions: int = 60,
    oos_sessions: int = 100,
    n_steps: int = 1200,
    seed: int = 20270101,
) -> RlPolicyInversionReport:
    """Measure closed-loop RL policy inversion when trained on un-reanchored WebSocket packet-drop tapes."""
    cfg = LobAuditConfig(tick_size_nano=TICK_NANO, require_snapshot_anchor=True, book_mode_l2=True)
    rng = np.random.default_rng(seed)
    q_raw = np.zeros((2, 3, 3), dtype=np.float64)

    phantom_pcts: list[float] = []
    post_san_defects = 0

    for ep in range(train_sessions):
        _, raw_arr = generate_ws_drop_session_pair(1000 + ep, n_steps=n_steps)
        res_raw = verify_events(raw_arr, cfg)
        _, res_san = sanitize_events(raw_arr, cfg)
        phantom_pcts.append(res_raw.phantom_fill_pct)
        post_san_defects += res_san.total_defects
        _replay_l2_backtest(raw_arr, q_raw, train=True, rng=rng)

    bt_raw, bt_san, lv_raw, stale_rates = [], [], [], []
    for ep in range(oos_sessions):
        clean_arr, raw_arr = generate_ws_drop_session_pair(5000 + ep, n_steps=n_steps)
        san_arr, _ = sanitize_events(raw_arr, cfg)

        p_bt, st_rate = _replay_l2_backtest(raw_arr, q_raw, train=False, rng=rng)
        p_san, _ = _replay_l2_backtest(san_arr, q_raw, train=False, rng=rng)
        p_live = _eval_physical_exchange(clean_arr, raw_arr, q_raw)

        bt_raw.append(p_bt)
        bt_san.append(p_san)
        lv_raw.append(p_live)
        stale_rates.append(st_rate)

    bt_a = np.asarray(bt_raw, dtype=np.float64)
    san_a = np.asarray(bt_san, dtype=np.float64)
    lv_a = np.asarray(lv_raw, dtype=np.float64)
    gap = bt_a - lv_a
    se_gap = float(np.std(gap, ddof=1) / np.sqrt(max(1, len(gap))))
    t_gap = float(np.mean(gap) / se_gap) if se_gap > 0 else 0.0

    return RlPolicyInversionReport(
        train_sessions=train_sessions,
        oos_sessions=oos_sessions,
        mean_phantom_fill_pct=round(float(np.mean(phantom_pcts)), 2),
        post_sanitize_defects=post_san_defects,
        learned_stale_actions={
            lbl: ACTION_NAMES[int(np.argmax(q_raw[1, idx]))]
            for idx, lbl in enumerate(("flat", "long", "short"))
        },
        stale_tight_quote_rate=round(float(np.mean(stale_rates)), 4),
        raw_backtest_mean_ticks=round(float(np.mean(bt_a)), 2),
        raw_backtest_sharpe=round(float(np.mean(bt_a) / max(1e-9, np.std(bt_a, ddof=1))), 3),
        sanitized_backtest_mean_ticks=round(float(np.mean(san_a)), 2),
        physical_live_mean_ticks_raw_policy=round(float(np.mean(lv_a)), 2),
        physical_live_sharpe_raw_policy=round(float(np.mean(lv_a) / max(1e-9, np.std(lv_a, ddof=1))), 3),
        backtest_minus_live_illusion_ticks=round(float(np.mean(gap)), 2),
        paired_t_stat_illusion=round(t_gap, 2),
    )
