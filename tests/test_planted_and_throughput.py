"""Phase-0 planted 12-invariant controls, F_LAST atomic sweep controls, sanitizer idempotence, and throughput tests."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np
import pytest

from loblint import (
    CANONICAL_EVENT_DTYPE,
    LobAuditConfig,
    LobEventKind,
    LobFlags,
    LobSide,
    LobStatus,
    export_hftbacktest_npz,
    export_parquet,
    load_tape,
    parse_binance_ws_jsonl,
    parse_dbn_file,
    parse_hyperliquid_ws_jsonl,
    parse_polymarket_ws_jsonl,
    sanitize_events,
    verify_events,
)
from loblint.cli import _generate_synthetic_bench_tape, main as cli_main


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


def test_clean_million_event_mbo_control_and_throughput() -> None:
    """1,000,000-event clean L3 MBO stream must yield 0 defects and multi-million msgs/sec throughput."""
    assert CANONICAL_EVENT_DTYPE.itemsize == 64
    tape = _generate_synthetic_bench_tape(1_000_000)
    verify_events(tape[:64])  # Warm shared lib
    res = verify_events(tape)
    assert res.is_clean
    assert res.total_defects == 0
    assert res.events_processed == 1_000_000
    assert res.peak_active_orders == 500_000
    assert res.throughput_mps > 3.0


def test_mid_packet_transient_cross_and_auction_controls_zero_false_positives() -> None:
    """Mid-packet F_LAST=0 transient cross and AUCTION status cross must NOT fire LOB002."""
    events = np.array(
        [
            # Rest ask at 100
            _mk_ev(ts_ev=100, ts_rx=110, oid=1, seq=1, px=100_000_000_000, qty=10, side=LobSide.ASK, flags=int(LobFlags.F_LAST)),
            # Multi-record packet: aggressive bid enters at 101 WITHOUT F_LAST, then ask 1 fills WITH F_LAST
            _mk_ev(ts_ev=200, ts_rx=210, oid=2, seq=2, px=101_000_000_000, qty=5, side=LobSide.BID, flags=0),
            _mk_ev(ts_ev=200, ts_rx=210, oid=1, seq=3, px=100_000_000_000, qty=10, kind=LobEventKind.CANCEL, side=LobSide.ASK, flags=int(LobFlags.F_LAST)),
            # Switch to AUCTION regime where bid(105) >= ask(99) is legal
            _mk_ev(ts_ev=300, ts_rx=310, kind=LobEventKind.STATUS, status=int(LobStatus.AUCTION)),
            _mk_ev(ts_ev=310, ts_rx=320, oid=3, seq=4, px=99_000_000_000, qty=10, side=LobSide.ASK, flags=int(LobFlags.F_LAST)),
        ],
        dtype=CANONICAL_EVENT_DTYPE,
    )
    res = verify_events(events)
    assert res.is_clean, f"False positive on legal intra-packet/auction cross: {res.defect_counts}"


def test_all_twelve_planted_defects_detected() -> None:
    """Verify 100% recall across all 12 planted defect codes LOB001..LOB012."""
    # LOB001: sequence jump 1 -> 3
    r1 = verify_events(
        np.array([_mk_ev(oid=1, seq=1), _mk_ev(ts_ev=2_000_000, ts_rx=2_000_100, oid=2, seq=3)], dtype=CANONICAL_EVENT_DTYPE)
    )
    assert "LOB001_SEQ_GAP" in r1.defect_counts

    # LOB002: persistent crossed book at F_LAST in Continuous phase
    r2 = verify_events(
        np.array(
            [
                _mk_ev(oid=1, seq=1, px=105_000_000_000, side=LobSide.BID),
                _mk_ev(ts_ev=2_000_000, ts_rx=2_000_100, oid=2, seq=2, px=104_000_000_000, side=LobSide.ASK),
            ],
            dtype=CANONICAL_EVENT_DTYPE,
        )
    )
    assert "LOB002_CROSSED_BOOK" in r2.defect_counts

    # LOB003: orphan cancel of unknown order_id=999
    r3 = verify_events(np.array([_mk_ev(oid=999, seq=1, kind=LobEventKind.CANCEL)], dtype=CANONICAL_EVENT_DTYPE))
    assert "LOB003_ORPHAN_ORDER" in r3.defect_counts

    # LOB004: duplicate order_id=77
    r4 = verify_events(
        np.array([_mk_ev(oid=77, seq=1), _mk_ev(ts_ev=2_000_000, ts_rx=2_000_100, oid=77, seq=2)], dtype=CANONICAL_EVENT_DTYPE)
    )
    assert "LOB004_DUPLICATE_OR_GHOST_ORDER" in r4.defect_counts

    # LOB005: torn F_SNAPSHOT interrupted before F_LAST
    r5 = verify_events(
        np.array(
            [
                _mk_ev(oid=1, seq=1, flags=int(LobFlags.F_SNAPSHOT)),
                _mk_ev(ts_ev=2_000_000, ts_rx=2_000_100, oid=2, seq=2, flags=int(LobFlags.F_LAST)),
            ],
            dtype=CANONICAL_EVENT_DTYPE,
        )
    )
    assert "LOB005_TORN_SNAPSHOT" in r5.defect_counts

    # LOB006: ts_event_ns > ts_recv_ns causal inversion
    r6 = verify_events(np.array([_mk_ev(ts_ev=5_000_000, ts_rx=4_000_000, oid=1, seq=1)], dtype=CANONICAL_EVENT_DTYPE))
    assert "LOB006_TIMESTAMP_INVERSION" in r6.defect_counts

    # LOB007: off-grid tick price AND u64 level-sum overflow
    r7_grid = verify_events(
        np.array([_mk_ev(oid=1, seq=1, px=100_005_000_000)], dtype=CANONICAL_EVENT_DTYPE),
        LobAuditConfig(tick_size_nano=10_000_000),
    )
    assert "LOB007_GRID_OR_OVERFLOW" in r7_grid.defect_counts

    u64_big = (1 << 63) + 100
    r7_ovf = verify_events(
        np.array(
            [
                _mk_ev(oid=1, seq=1, px=100_000_000_000, qty=u64_big),
                _mk_ev(ts_ev=2_000_000, ts_rx=2_000_100, oid=2, seq=2, px=100_000_000_000, qty=u64_big),
            ],
            dtype=CANONICAL_EVENT_DTYPE,
        )
    )
    assert "LOB007_GRID_OR_OVERFLOW" in r7_ovf.defect_counts

    # LOB008: phantom trade-through outside [99, 101]
    r8 = verify_events(
        np.array(
            [
                _mk_ev(oid=1, seq=1, px=99_000_000_000, side=LobSide.BID),
                _mk_ev(ts_ev=2_000_000, ts_rx=2_000_100, oid=2, seq=2, px=101_000_000_000, side=LobSide.ASK),
                _mk_ev(ts_ev=3_000_000, ts_rx=3_000_100, seq=3, px=105_000_000_000, qty=2, kind=LobEventKind.TRADE),
            ],
            dtype=CANONICAL_EVENT_DTYPE,
        )
    )
    assert "LOB008_PHANTOM_TRADE_THROUGH" in r8.defect_counts

    # LOB009: foreign instrument contamination
    r9 = verify_events(
        np.array([_mk_ev(oid=1, seq=1, inst=1), _mk_ev(ts_ev=2_000_000, ts_rx=2_000_100, oid=2, seq=2, inst=999)], dtype=CANONICAL_EVENT_DTYPE)
    )
    assert "LOB009_CROSS_INSTRUMENT" in r9.defect_counts

    # LOB010: Polymarket YES + NO binary complement violation (0.55 + 0.50 = 1.05 > 1.00)
    r10 = verify_events(
        np.array(
            [
                _mk_ev(seq=1, px=550_000_000, qty=100, inst=101, kind=LobEventKind.LEVEL_SET, side=LobSide.BID),
                _mk_ev(ts_ev=2_000_000, ts_rx=2_000_100, seq=1, px=500_000_000, qty=100, inst=102, ch=1, kind=LobEventKind.LEVEL_SET, side=LobSide.BID),
            ],
            dtype=CANONICAL_EVENT_DTYPE,
        ),
        LobAuditConfig(primary_instrument_id=101, complement_instrument_id=102, complement_sum_max_nano=1_000_000_000),
    )
    assert "LOB010_COMPLEMENT_ARB_VIOLATION" in r10.defect_counts

    # LOB011: heartbeat freeze (> 1s gap)
    r11 = verify_events(
        np.array(
            [
                _mk_ev(ts_ev=1_000_000, ts_rx=1_000_000, oid=1, seq=1),
                _mk_ev(ts_ev=5_000_000_000, ts_rx=5_000_000_000, oid=2, seq=2),
            ],
            dtype=CANONICAL_EVENT_DTYPE,
        ),
        LobAuditConfig(max_heartbeat_gap_ns=1_000_000_000),
    )
    assert "LOB011_HEARTBEAT_FREEZE" in r11.defect_counts

    # LOB012: unanchored delta before snapshot when require_snapshot_anchor=True
    r12 = verify_events(
        np.array([_mk_ev(oid=1, seq=1)], dtype=CANONICAL_EVENT_DTYPE),
        LobAuditConfig(require_snapshot_anchor=True),
    )
    assert "LOB012_UNANCHORED_DELTA" in r12.defect_counts


def test_phantom_fill_estimator_and_sanitizer_idempotence(tmp_path: Path) -> None:
    """Verify shadow passive maker isolates corrupted fills and sanitize() produces a 0-defect tape."""
    cfg = LobAuditConfig(tick_size_nano=10_000_000, require_snapshot_anchor=True)
    dirty = np.array(
        [
            # Pre-snapshot unanchored delta (LOB012)
            _mk_ev(ts_ev=50, ts_rx=60, oid=99, seq=1, px=100_000_000_000),
            # Valid 2-part snapshot establishing 100 / 101 BBO
            _mk_ev(ts_ev=100, ts_rx=110, oid=1, seq=2, px=100_000_000_000, qty=5, side=LobSide.BID, flags=int(LobFlags.F_SNAPSHOT)),
            _mk_ev(ts_ev=100, ts_rx=110, oid=2, seq=3, px=101_000_000_000, qty=5, side=LobSide.ASK, flags=int(LobFlags.F_SNAPSHOT | LobFlags.F_LAST)),
            # Clean aggressive sell sweep of 6 lots at 100 -> fills our 1-lot shadow bid cleanly!
            _mk_ev(ts_ev=200, ts_rx=210, seq=4, px=100_000_000_000, qty=6, kind=LobEventKind.TRADE, side=LobSide.ASK),
            # Re-add bid at 100
            _mk_ev(ts_ev=250, ts_rx=260, oid=3, seq=5, px=100_000_000_000, qty=5, side=LobSide.BID),
            # Sequence gap 5 -> 9 (LOB001) + off-grid tick (LOB007) + foreign instrument (LOB009)
            _mk_ev(ts_ev=300, ts_rx=310, oid=4, seq=9, px=100_005_000_000, qty=5, side=LobSide.BID),
            _mk_ev(ts_ev=310, ts_rx=320, oid=5, seq=10, px=100_000_000_000, inst=777),
            # Trade during gap-degraded window -> counted as corrupted passive fill!
            _mk_ev(ts_ev=350, ts_rx=360, seq=11, px=100_000_000_000, qty=10, kind=LobEventKind.TRADE, side=LobSide.ASK),
            # Recovery snapshot anchor restoring clean book
            _mk_ev(ts_ev=400, ts_rx=410, oid=10, seq=20, px=99_000_000_000, qty=8, side=LobSide.BID, flags=int(LobFlags.F_SNAPSHOT)),
            _mk_ev(ts_ev=400, ts_rx=410, oid=11, seq=21, px=100_000_000_000, qty=8, side=LobSide.ASK, flags=int(LobFlags.F_SNAPSHOT | LobFlags.F_LAST)),
        ],
        dtype=CANONICAL_EVENT_DTYPE,
    )

    pre = verify_events(dirty, cfg)
    assert not pre.is_clean
    assert pre.clean_passive_fills == 1
    assert pre.corrupted_passive_fills == 1
    assert pre.phantom_fill_pct == pytest.approx(50.0)

    clean_arr, post = sanitize_events(dirty, cfg)
    assert post.is_clean, f"Sanitizer left defects behind: {post.defect_counts}"
    assert post.total_defects == 0

    # Independent re-verification via Parquet roundtrip and hftbacktest .npz export
    pq_path = export_parquet(clean_arr, tmp_path / "clean.parquet")
    npz_path = export_hftbacktest_npz(clean_arr, tmp_path / "clean_hft.npz")
    reloaded = load_tape(pq_path)
    assert verify_events(reloaded, cfg).is_clean
    with np.load(npz_path) as npz:
        assert "data" in npz
        assert npz["data"].dtype.names == ("ev", "exch_ts", "local_ts", "px", "qty", "order_id", "ival", "fval")


def test_dbn_polymarket_hyperliquid_binance_parsers_and_cli(tmp_path: Path) -> None:
    """Test native DBN binary wire decoding and Polymarket, Hyperliquid, and Binance WS JSONL parsers."""
    # 1. Construct a real binary DBN v2/v3 file (8-byte frame prefix + metadata + two 56-byte MboMsg structs)
    meta_payload = b"\x00" * 16
    dbn_header = b"DBN\x02" + struct.pack("<I", len(meta_payload)) + meta_payload
    rec1 = struct.pack(
        "<BBHIQqqIBBccQiI",
        14,  # 14 * 4 = 56 bytes
        0xA0,  # MBO rtype
        1,
        42,
        1_000_000,
        1001,
        100_000_000_000,
        10,
        0x80,  # F_LAST
        0,
        b"A",
        b"B",
        1_000_050,
        10,
        1,
    )
    rec2 = struct.pack(
        "<BBHIQqqIBBccQiI",
        14,
        0xA0,
        1,
        42,
        1_001_000,
        1002,
        101_000_000_000,
        10,
        0x80,
        0,
        b"A",
        b"A",
        1_001_050,
        10,
        2,
    )
    dbn_file = tmp_path / "sample.dbn"
    dbn_file.write_bytes(dbn_header + rec1 + rec2)
    dbn_evs = parse_dbn_file(dbn_file)
    assert dbn_evs.size == 2
    assert verify_events(dbn_evs).is_clean

    # 2. Polymarket CLOB WS JSONL with paired YES/NO complement violation
    pm_lines = [
        json.dumps({"event_type": "book", "asset_id": "YES1", "timestamp": 1700000000000, "bids": [{"price": "0.56", "size": "100"}], "asks": [{"price": "0.58", "size": "100"}]}),
        json.dumps({"event_type": "book", "asset_id": "NO1", "timestamp": 1700000000010, "bids": [{"price": "0.49", "size": "100"}], "asks": [{"price": "0.51", "size": "100"}]}),
    ]
    pm_file = tmp_path / "pm.jsonl"
    pm_file.write_text("\n".join(pm_lines), encoding="utf-8")
    assert cli_main(["verify", str(pm_file), "--pair-complement", "YES1:NO1", "--json"]) == 1

    # 3. Hyperliquid l2Book + trades
    hl_lines = [
        json.dumps({"channel": "l2Book", "data": {"coin": "SOL", "time": 1700000000000, "levels": [[{"px": "150.0", "sz": "10"}], [{"px": "150.5", "sz": "10"}]]}}),
        json.dumps({"channel": "trades", "data": [{"coin": "SOL", "side": "B", "px": "150.5", "sz": "2", "time": 1700000000100, "tid": 1}]}),
    ]
    assert verify_events(parse_hyperliquid_ws_jsonl(hl_lines)).is_clean

    # 4. Binance snapshot + broken `pu` diff gap -> detected as LOB001, then sanitized cleanly via CLI!
    bn_lines = [
        json.dumps({"symbol": "BTCUSDT", "lastUpdateId": 100, "ts_recv_ns": 1_000_000, "bids": [["95000.00", "1.5"]], "asks": [["95001.00", "1.0"]]}),
        json.dumps({"e": "depthUpdate", "s": "BTCUSDT", "E": 2, "ts_recv_ns": 2_000_000, "U": 105, "u": 106, "pu": 104, "b": [["94999.00", "2.0"]], "a": []}),
    ]
    bn_file = tmp_path / "bn.jsonl"
    bn_out = tmp_path / "bn_clean.parquet"
    bn_file.write_text("\n".join(bn_lines), encoding="utf-8")
    bn_evs = parse_binance_ws_jsonl(bn_lines)
    assert "LOB001_SEQ_GAP" in verify_events(bn_evs).defect_counts
    assert cli_main(["sanitize", str(bn_file), "-o", str(bn_out), "--json"]) == 0


def test_channel_65536_dbn_undef_ts_paired_leg_phase_and_invalid_side() -> None:
    """Regression suite for 16-bit channel tracking, DBN UNDEF_TIMESTAMP, per-leg snapshot anchors, and invalid side."""
    # 1. Channels 310 and 374 collide mod 64 (310 & 63 == 374 & 63 == 54) -> must NOT alias
    evs_ch = np.array(
        [
            _mk_ev(ts_ev=1000, ts_rx=1000, oid=1, seq=100, ch=310, kind=LobEventKind.LEVEL_SET, side=LobSide.BID, flags=int(LobFlags.F_SNAPSHOT | LobFlags.F_LAST)),
            _mk_ev(ts_ev=1001, ts_rx=1001, oid=2, seq=500, px=101_000_000_000, ch=374, kind=LobEventKind.LEVEL_SET, side=LobSide.ASK, flags=int(LobFlags.F_LAST)),
            _mk_ev(ts_ev=1002, ts_rx=1002, oid=1, seq=101, qty=12, ch=310, kind=LobEventKind.LEVEL_SET, side=LobSide.BID, flags=int(LobFlags.F_LAST)),
        ],
        dtype=CANONICAL_EVENT_DTYPE,
    )
    r_ch = verify_events(evs_ch, LobAuditConfig(require_snapshot_anchor=True, book_mode_l2=True))
    assert r_ch.is_clean, f"16-bit channel tracking aliased: {r_ch.defect_counts}"

    # 2. DBN UNDEF_TIMESTAMP (UINT64_MAX) on ts_recv_ns must not wrap unsigned addition or fire LOB006
    u64_max = (1 << 64) - 1
    evs_ts = np.array(
        [
            _mk_ev(ts_ev=1_700_000_000_000_000_000, ts_rx=u64_max, oid=1, seq=1, ch=1),
            _mk_ev(ts_ev=1_700_000_000_000_001_000, ts_rx=1_700_000_000_000_002_000, oid=2, seq=2, px=101_000_000_000, side=LobSide.ASK, ch=1),
        ],
        dtype=CANONICAL_EVENT_DTYPE,
    )
    r_ts = verify_events(evs_ts, LobAuditConfig(max_clock_skew_ns=1_000_000))
    assert r_ts.is_clean, f"UNDEF_TIMESTAMP wrapped LOB006: {r_ts.defect_counts}"

    # 3. Paired YES/NO leg phase isolation: NO snapshot must not unlock unanchored YES delta
    evs_pair = np.array(
        [
            _mk_ev(ts_ev=1000, ts_rx=1000, seq=1, px=400_000_000, qty=50, inst=2, ch=1, kind=LobEventKind.LEVEL_SET, side=LobSide.BID, flags=int(LobFlags.F_SNAPSHOT | LobFlags.F_LAST)),
            _mk_ev(ts_ev=1001, ts_rx=1001, seq=2, px=550_000_000, qty=50, inst=1, ch=0, kind=LobEventKind.LEVEL_SET, side=LobSide.BID, flags=int(LobFlags.F_LAST)),
        ],
        dtype=CANONICAL_EVENT_DTYPE,
    )
    r_pair = verify_events(
        evs_pair,
        LobAuditConfig(primary_instrument_id=1, complement_instrument_id=2, require_snapshot_anchor=True, book_mode_l2=True),
    )
    assert r_pair.defect_counts.get("LOB012_UNANCHORED_DELTA", 0) == 1

    # 4. Invalid side=LobSide.NONE on LEVEL_SET must emit LOB007 and refuse to mutate asks_
    evs_side = np.array(
        [_mk_ev(ts_ev=1000, ts_rx=1000, oid=99, seq=1, px=123_000_000_000, kind=LobEventKind.LEVEL_SET, side=LobSide.NONE)],
        dtype=CANONICAL_EVENT_DTYPE,
    )
    r_side = verify_events(evs_side, LobAuditConfig(book_mode_l2=True))
    assert r_side.defect_counts.get("LOB007_GRID_OR_OVERFLOW", 0) == 1
    assert r_side.final_best_ask_nano != 123_000_000_000
