"""Command-line interface for loblint."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
import sys
from typing import Sequence

import numpy as np

from loblint.export import export_hftbacktest_npz, export_parquet
from loblint.ffi import (
    CANONICAL_EVENT_DTYPE,
    AuditResult,
    LobAuditConfig,
    LobEventKind,
    LobFlags,
    LobSide,
    sanitize_events,
    verify_events,
)
from loblint.ingest import decimal_to_nano, load_tape


def _print_tty_result(label: str, res: AuditResult) -> None:
    verdict = "PASS" if res.is_clean else "FAIL"
    print(f"[{verdict}] {label}")
    print(
        f"  events: {res.events_processed:,} | packets_committed: {res.packets_committed:,} | "
        f"peak_orders: {res.peak_active_orders:,} | throughput: {res.throughput_mps:.2f} M msgs/sec"
    )
    print(
        f"  shadow_passive_fills: clean={res.clean_passive_fills:,}, corrupted={res.corrupted_passive_fills:,} "
        f"(phantom_fill_share={res.phantom_fill_pct:.2f}%, corrupted_adverse={res.corrupted_adverse_bps:+.2f} bps)"
    )
    if res.is_clean:
        print("  defects: 0 (all 12 microstructure invariants satisfied)")
    else:
        print(f"  defects: {res.total_defects:,} total")
        for code_name, cnt in sorted(res.defect_counts.items()):
            print(f"    {code_name:34s}: {cnt:,}")
        for f in res.findings[:10]:
            print(
                f"    -> idx={f.event_index} seq={f.seq} ch={f.channel_id} inst={f.instrument_id} "
                f"{f.name} ({f.detail_a}, {f.detail_b})"
            )


def _generate_synthetic_bench_tape(n_events: int) -> np.ndarray:
    """Build a deterministic clean L3 MBO stream of `n_events` for throughput benchmarking."""
    arr = np.zeros(n_events, dtype=CANONICAL_EVENT_DTYPE)
    half = n_events // 2
    idx = np.arange(n_events, dtype=np.uint64)
    arr["ts_event_ns"] = 1_700_000_000_000_000_000 + idx * 100
    arr["ts_recv_ns"] = arr["ts_event_ns"] + 50
    arr["seq"] = idx + 1
    arr["instrument_id"] = 1
    arr["flags"] = int(LobFlags.F_LAST)

    # First half: alternating bid/ask adds across 64 price levels
    add_ids = np.arange(1, half + 1, dtype=np.uint64)
    is_bid = (add_ids & 1) == 1
    lvl_off = (add_ids % 64).astype(np.int64) * 10_000_000
    arr["order_id"][:half] = add_ids
    arr["kind"][:half] = int(LobEventKind.ADD)
    arr["side"][:half] = np.where(is_bid, int(LobSide.BID), int(LobSide.ASK))
    arr["price_nano"][:half] = np.where(is_bid, 100_000_000_000 - lvl_off, 100_010_000_000 + lvl_off)
    arr["qty_lots"][:half] = 10

    # Second half: cancel orders in FIFO order
    rem = n_events - half
    cancel_ids = np.arange(1, min(half, rem) + 1, dtype=np.uint64)
    arr["order_id"][half : half + cancel_ids.size] = cancel_ids
    arr["kind"][half : half + cancel_ids.size] = int(LobEventKind.CANCEL)
    arr["qty_lots"][half : half + cancel_ids.size] = 10
    return arr


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="loblint",
        description="Zero-allocation C++20 L2/L3 orderbook verifier and gap-fenced Parquet/hftbacktest sanitizer.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    for cmd_name, desc in (
        ("verify", "Audit an L2/L3 market-data tape against all 12 microstructure invariants."),
        ("sanitize", "Deterministically gap-fence and export a clean Parquet or hftbacktest tape."),
    ):
        sp = sub.add_parser(cmd_name, help=desc)
        sp.add_argument("input_path", help="Input .dbn, .dbn.zst, .jsonl, .parquet, or .npy file.")
        sp.add_argument(
            "--venue",
            default="auto",
            choices=("auto", "dbn", "polymarket", "hyperliquid", "binance"),
            help="Input feed venue schema (default: auto).",
        )
        sp.add_argument("--tick-size", default="0", help="Minimum price tick increment (e.g., 0.01).")
        sp.add_argument(
            "--max-heartbeat-ms",
            type=int,
            default=0,
            help="Flag LOB011 freeze if inter-message gap exceeds this threshold in milliseconds.",
        )
        sp.add_argument(
            "--require-snapshot",
            action="store_true",
            help="Require an F_SNAPSHOT anchor before applying incremental deltas (LOB012).",
        )
        sp.add_argument(
            "--pair-complement",
            help="Paired YES:NO asset IDs for Polymarket binary complement check (LOB010).",
        )
        sp.add_argument("--json", dest="json_out", action="store_true", help="Output JSON report.")
        if cmd_name == "sanitize":
            sp.add_argument("-o", "--output", required=True, help="Output .parquet or .npz path.")
            sp.add_argument(
                "--format",
                choices=("parquet", "hftbacktest"),
                default="parquet",
                help="Sanitized output format (default: parquet).",
            )

    bench = sub.add_parser("bench", help="Run native C++20 L3 MBO throughput benchmark.")
    bench.add_argument("-n", "--num-events", type=int, default=1_000_000, help="Number of MBO events (default: 1,000,000).")
    bench.add_argument("--json", dest="json_out", action="store_true", help="Output JSON benchmark result.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "bench":
        tape = _generate_synthetic_bench_tape(args.num_events)
        # Warm native shared library load before timed run
        verify_events(tape[:64])
        res = verify_events(tape)
        if args.json_out:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            _print_tty_result(f"synthetic_l3_mbo ({args.num_events:,} events)", res)
        return 0 if res.is_clean else 1

    asset_map: dict[str, int] | None = None
    primary_id = 0
    comp_id = 0
    if getattr(args, "pair_complement", None):
        yes_key, no_key = str(args.pair_complement).split(":", 1)
        asset_map = {yes_key: 101, no_key: 102}
        primary_id = 101
        comp_id = 102

    tick_nano = decimal_to_nano(args.tick_size) if Decimal(str(args.tick_size)) > 0 else 0
    hb_ns = int(args.max_heartbeat_ms) * 1_000_000 if args.max_heartbeat_ms > 0 else 0

    cfg = LobAuditConfig(
        tick_size_nano=tick_nano,
        max_heartbeat_gap_ns=hb_ns,
        primary_instrument_id=primary_id,
        complement_instrument_id=comp_id,
        require_snapshot_anchor=bool(args.require_snapshot),
    )

    events = load_tape(args.input_path, venue=args.venue, asset_map=asset_map)

    if args.command == "verify":
        res = verify_events(events, cfg)
        if args.json_out:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            _print_tty_result(str(args.input_path), res)
        return 0 if res.is_clean else 1

    if args.command == "sanitize":
        pre_res = verify_events(events, cfg)
        clean_ev, post_res = sanitize_events(events, cfg)
        if args.format == "hftbacktest" or str(args.output).endswith(".npz"):
            export_hftbacktest_npz(clean_ev, args.output)
        else:
            export_parquet(clean_ev, args.output)

        if args.json_out:
            print(
                json.dumps(
                    {
                        "before": pre_res.to_dict(),
                        "after": post_res.to_dict(),
                        "output_path": str(args.output),
                        "output_events": int(clean_ev.size),
                    },
                    indent=2,
                )
            )
        else:
            _print_tty_result(f"BEFORE ({args.input_path})", pre_res)
            _print_tty_result(f"AFTER  ({args.output})", post_res)
        return 0 if post_res.is_clean else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
