"""v0.2.0 regression and benchmark tests: OSS-LOBLINT-01..04, LOB013 transient-cross-cancel, and RL policy-inversion audit."""

from __future__ import annotations

import numpy as np

from loblint import (
    CANONICAL_EVENT_DTYPE,
    LobAuditConfig,
    LobEventKind,
    LobFlags,
    LobSide,
    LobStatus,
    __version__,
    evaluate_rl_phantom_fill_inversion,
    sanitize_events,
    verify_events,
)


def _mk_ev(
    *,
    ts_ev: int = 1_000_000,
    ts_rx: int = 1_000_100,
    oid: int = 0,
    seq: int = 0,
    px: int = 100_000_000_000,
    qty: int = 10,
    inst: int = 1,
    ch: int = 0,
    kind: LobEventKind = LobEventKind.ADD,
    side: LobSide = LobSide.BID,
    flags: int = int(LobFlags.F_LAST),
    status: int = int(LobStatus.CONTINUOUS),
) -> np.ndarray:
    arr = np.zeros(1, dtype=CANONICAL_EVENT_DTYPE)
    arr[0] = (ts_ev, ts_rx, oid, seq, px, qty, inst, ch, int(kind), int(side), flags, status)
    return arr[0]


def test_version_v020() -> None:
    assert __version__ == "0.2.0"


def test_oss_loblint_01_high_channel_ids_zero_aliasing() -> None:
    """Channels 310 and 374 both equal 54 mod 64; 16-bit channel tables must yield 0 false gaps."""
    evs = np.array(
        [
            _mk_ev(ts_ev=100, ts_rx=110, oid=1, seq=100, ch=310, flags=int(LobFlags.F_SNAPSHOT | LobFlags.F_LAST)),
            _mk_ev(ts_ev=200, ts_rx=210, oid=2, seq=500, ch=374, flags=int(LobFlags.F_SNAPSHOT | LobFlags.F_LAST)),
            _mk_ev(ts_ev=300, ts_rx=310, oid=3, seq=101, ch=310, px=99_000_000_000),
            _mk_ev(ts_ev=400, ts_rx=410, oid=4, seq=501, ch=374, px=98_000_000_000),
        ],
        dtype=CANONICAL_EVENT_DTYPE,
    )
    cfg = LobAuditConfig(require_snapshot_anchor=True)
    res = verify_events(evs, cfg)
    assert res.is_clean, f"Unexpected channel aliasing defects: {res.defect_counts}"


def test_oss_loblint_02_dbn_undef_timestamp_no_wraparound() -> None:
    """DBN UNDEF_TIMESTAMP (UINT64_MAX) with max_clock_skew_ns > 0 must not wrap around or poison channel rx."""
    u64_max = (1 << 64) - 1
    evs = np.array(
        [
            _mk_ev(ts_ev=1_000_000, ts_rx=u64_max, oid=1, seq=1),
            _mk_ev(ts_ev=2_000_000, ts_rx=2_000_100, oid=2, seq=2, px=99_000_000_000),
        ],
        dtype=CANONICAL_EVENT_DTYPE,
    )
    res = verify_events(evs, LobAuditConfig(max_clock_skew_ns=1_000_000))
    assert res.is_clean, f"Unexpected UINT64_MAX wraparound defect: {res.defect_counts}"


def test_oss_loblint_03_paired_yes_no_independent_snapshot_anchors() -> None:
    """Anchoring complement leg 2 (NO) must NOT bypass require_snapshot_anchor on unanchored primary leg 1 (YES)."""
    cfg = LobAuditConfig(
        primary_instrument_id=1,
        complement_instrument_id=2,
        require_snapshot_anchor=True,
    )
    evs = np.array(
        [
            # Leg 2 (NO) anchors cleanly
            _mk_ev(
                ts_ev=100,
                ts_rx=110,
                seq=1,
                px=450_000_000,
                qty=100,
                inst=2,
                ch=1,
                kind=LobEventKind.LEVEL_SET,
                side=LobSide.BID,
                flags=int(LobFlags.F_SNAPSHOT | LobFlags.F_LAST),
            ),
            # Leg 1 (YES) sends unanchored delta without ever sending a snapshot -> MUST fire LOB012!
            _mk_ev(
                ts_ev=200,
                ts_rx=210,
                seq=1,
                px=520_000_000,
                qty=100,
                inst=1,
                ch=0,
                kind=LobEventKind.LEVEL_SET,
                side=LobSide.BID,
                flags=int(LobFlags.F_LAST),
            ),
        ],
        dtype=CANONICAL_EVENT_DTYPE,
    )
    res = verify_events(evs, cfg)
    assert res.defect_counts.get("LOB012_UNANCHORED_DELTA", 0) == 1

    clean_arr, post = sanitize_events(evs, cfg)
    assert post.is_clean
    # Only leg 2 survived because leg 1 had no snapshot anchor
    assert all(int(e["instrument_id"]) == 2 for e in clean_arr)


def test_oss_loblint_04_side_none_rejected_on_book_mutation() -> None:
    """LEVEL_SET / ADD with side=NONE (0) must fire LOB007 and must not mutate ask book."""
    evs = np.array(
        [
            _mk_ev(px=123_000_000_000, kind=LobEventKind.LEVEL_SET, side=LobSide.NONE),
            _mk_ev(ts_ev=2_000_000, ts_rx=2_000_100, oid=5, px=124_000_000_000, kind=LobEventKind.ADD, side=LobSide.NONE),
        ],
        dtype=CANONICAL_EVENT_DTYPE,
    )
    res = verify_events(evs)
    assert res.defect_counts.get("LOB007_GRID_OR_OVERFLOW", 0) == 2
    assert res.final_best_ask_nano is None
    assert res.final_best_bid_nano is None


def test_lob013_hftbacktest_345_transient_cross_cancel_detected_and_sanitized() -> None:
    """Detect and elide unexecuted crossing ADD+CANCEL pairs while keeping resting opposite depth intact."""
    evs = np.array(
        [
            # Resting ask at 100
            _mk_ev(ts_ev=100, ts_rx=110, oid=1, seq=1, px=100_000_000_000, qty=10, side=LobSide.ASK, flags=int(LobFlags.F_LAST)),
            # Unexecuted crossing bid ADD at 101 followed by CANCEL of oid=2 while ask@100 still rests (hftbacktest#345 bug!)
            _mk_ev(ts_ev=200, ts_rx=210, oid=2, seq=2, px=101_000_000_000, qty=5, side=LobSide.BID, flags=0),
            _mk_ev(ts_ev=200, ts_rx=210, oid=2, seq=3, px=101_000_000_000, qty=5, kind=LobEventKind.CANCEL, side=LobSide.BID, flags=int(LobFlags.F_LAST)),
        ],
        dtype=CANONICAL_EVENT_DTYPE,
    )
    res = verify_events(evs)
    assert res.defect_counts.get("LOB013_TRANSIENT_CROSS_CANCEL", 0) == 1
    assert "LOB002_CROSSED_BOOK" not in res.defect_counts
    assert res.final_best_ask_nano == 100_000_000_000

    clean_arr, post = sanitize_events(evs)
    assert post.is_clean
    assert post.final_best_ask_nano == 100_000_000_000
    assert clean_arr.size == 1


def test_rl_phantom_fill_policy_inversion_benchmark() -> None:
    """Verify closed-loop RL policy trained on dropped-WS streams learns inverted stale-quoting behavior."""
    rep = evaluate_rl_phantom_fill_inversion(train_sessions=30, oos_sessions=40, n_steps=800, seed=20270101)
    assert rep.post_sanitize_defects == 0
    assert rep.mean_phantom_fill_pct > 50.0
    assert rep.stale_tight_quote_rate > 0.35
    assert rep.raw_backtest_mean_ticks > rep.physical_live_mean_ticks_raw_policy


def test_oss_loblint_05_mixed_l2_l3_level_set_purges_orders_no_dangling_ub() -> None:
    """OSS-LOBLINT-05: L2 LEVEL_SET erasing/overwriting an L3 price level must purge L3 order slots.

    Previously, LEVEL_SET(qty=0) erased the PriceLevel while leaving oid=101 in order_map_.
    A subsequent stale CANCEL(oid=101) dereferenced ladder.end() (when ladder was empty or s_px
    exceeded all bids) or silently deleted an unrelated live price level (e.g., bid@99).
    """
    evs = np.array(
        [
            # L3 resting bid oid=101 @ 100 and resting bid oid=102 @ 99
            _mk_ev(ts_ev=100, ts_rx=110, oid=101, seq=1, px=100_000_000_000, qty=10, kind=LobEventKind.ADD, side=LobSide.BID),
            _mk_ev(ts_ev=200, ts_rx=210, oid=102, seq=2, px=99_000_000_000, qty=25, kind=LobEventKind.ADD, side=LobSide.BID),
            # L2 LEVEL_SET clears 100 -> must purge oid=101 from order_map_
            _mk_ev(ts_ev=300, ts_rx=310, oid=0, seq=3, px=100_000_000_000, qty=0, kind=LobEventKind.LEVEL_SET, side=LobSide.BID),
            # Stale L3 CANCEL for oid=101 -> must report LOB003_ORPHAN_ORDER and leave bid@99 untouched!
            _mk_ev(ts_ev=400, ts_rx=410, oid=101, seq=4, px=100_000_000_000, qty=10, kind=LobEventKind.CANCEL, side=LobSide.BID),
        ],
        dtype=CANONICAL_EVENT_DTYPE,
    )
    res = verify_events(evs)
    assert res.defect_counts.get("LOB003_ORPHAN_ORDER", 0) == 1
    assert res.final_best_bid_nano == 99_000_000_000

    # Also verify empty-ladder end() dereference guard (oid=201 added, cleared via L2, then canceled on empty book)
    evs_empty = np.array(
        [
            _mk_ev(ts_ev=100, ts_rx=110, oid=201, seq=1, px=105_000_000_000, qty=10, kind=LobEventKind.ADD, side=LobSide.ASK),
            _mk_ev(ts_ev=200, ts_rx=210, oid=0, seq=2, px=105_000_000_000, qty=0, kind=LobEventKind.LEVEL_SET, side=LobSide.ASK),
            _mk_ev(ts_ev=300, ts_rx=310, oid=201, seq=3, px=105_000_000_000, qty=10, kind=LobEventKind.CANCEL, side=LobSide.ASK),
        ],
        dtype=CANONICAL_EVENT_DTYPE,
    )
    res_empty = verify_events(evs_empty)
    assert res_empty.defect_counts.get("LOB003_ORPHAN_ORDER", 0) == 1
    assert res_empty.final_best_ask_nano is None

    clean_arr, post = sanitize_events(evs)
    assert post.is_clean
    assert post.final_best_bid_nano == 99_000_000_000
    assert clean_arr.size == 3

