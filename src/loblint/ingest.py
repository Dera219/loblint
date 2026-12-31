"""Fixed-point venue stream parsers for Databento DBN, Polymarket, Hyperliquid, and Binance."""

from __future__ import annotations

from decimal import Decimal
import gzip
import json
from pathlib import Path
from typing import Any, Iterable
import zlib

import numpy as np
from numpy.typing import NDArray

from loblint.ffi import (
    CANONICAL_EVENT_DTYPE,
    LobEventKind,
    LobFlags,
    LobSide,
    decode_dbn_mbo_bytes,
)

NANO_SCALE = Decimal("1000000000")
LOT_SCALE_DEFAULT = Decimal("1000000")


def decimal_to_nano(val: str | int | float, scale: Decimal = NANO_SCALE) -> int:
    """Convert string/numeric price or size to exact fixed-point integer without float drift."""
    d = Decimal(str(val))
    return int((d * scale).to_integral_value())


def _read_lines_auto(path: Path) -> list[str]:
    name = path.name.lower()
    raw = path.read_bytes()
    if name.endswith(".gz"):
        raw = gzip.decompress(raw)
    elif name.endswith(".zst"):
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        raw = dctx.decompress(raw)
    return [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]


def _asset_to_u32(asset_key: str, table: dict[str, int] | None = None) -> int:
    if table is not None and asset_key in table:
        return table[asset_key]
    if asset_key.isdigit() and int(asset_key) <= 0xFFFFFFFF:
        return int(asset_key)
    h = zlib.crc32(asset_key.encode("utf-8")) & 0xFFFFFFFF
    return h if h != 0 else 1


def parse_dbn_file(path: str | Path) -> NDArray[Any]:
    """Decode uncompressed `.dbn` or zstd-compressed `.dbn.zst` MBO tape."""
    p = Path(path)
    raw = p.read_bytes()
    if p.name.lower().endswith(".zst") or raw[:4] == b"\x28\xb5\x2f\xfd":
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        raw = dctx.decompress(raw)
    return decode_dbn_mbo_bytes(raw)


def parse_polymarket_ws_jsonl(
    lines: Iterable[str],
    *,
    asset_map: dict[str, int] | None = None,
    lot_scale: Decimal = LOT_SCALE_DEFAULT,
) -> NDArray[Any]:
    """Parse recorded Polymarket CLOB WebSocket JSONL (`book`, `price_change`, `last_trade_price`)."""
    rows: list[tuple[Any, ...]] = []

    for line in lines:
        msg = json.loads(line)
        payloads = msg if isinstance(msg, list) else [msg]
        for item in payloads:
            if not isinstance(item, dict):
                continue
            ev_type = str(item.get("event_type") or item.get("type") or "")
            ts_ev_ms = int(item.get("timestamp", item.get("ts_event_ms", 0)))
            ts_ev_ns = ts_ev_ms * 1_000_000 if ts_ev_ms < 10_000_000_000_000 else ts_ev_ms
            ts_rx_ns = int(item.get("ts_recv_ns", ts_ev_ns))
            seq = int(item.get("seq", 0))
            asset_str = str(item.get("asset_id", item.get("market", "1")))
            inst_id = _asset_to_u32(asset_str, asset_map)

            if ev_type == "book":
                bids = item.get("bids", [])
                asks = item.get("asks", [])
                all_lvls: list[tuple[int, int, int]] = []
                for b in bids:
                    px_s = b["price"] if isinstance(b, dict) else b[0]
                    sz_s = b["size"] if isinstance(b, dict) else b[1]
                    all_lvls.append((int(LobSide.BID), decimal_to_nano(px_s), decimal_to_nano(sz_s, lot_scale)))
                for a in asks:
                    px_s = a["price"] if isinstance(a, dict) else a[0]
                    sz_s = a["size"] if isinstance(a, dict) else a[1]
                    all_lvls.append((int(LobSide.ASK), decimal_to_nano(px_s), decimal_to_nano(sz_s, lot_scale)))

                if not all_lvls:
                    rows.append(
                        (
                            ts_ev_ns,
                            ts_rx_ns,
                            0,
                            seq,
                            0,
                            0,
                            inst_id,
                            0,
                            int(LobEventKind.CLEAR),
                            int(LobSide.NONE),
                            int(LobFlags.F_SNAPSHOT | LobFlags.F_LAST),
                            0,
                        )
                    )
                else:
                    for idx, (sd, px_n, q_n) in enumerate(all_lvls):
                        fl = int(LobFlags.F_SNAPSHOT)
                        if idx + 1 == len(all_lvls):
                            fl |= int(LobFlags.F_LAST)
                        rows.append(
                            (
                                ts_ev_ns,
                                ts_rx_ns,
                                0,
                                seq if idx == 0 else 0,
                                px_n,
                                q_n,
                                inst_id,
                                0,
                                int(LobEventKind.LEVEL_SET),
                                sd,
                                fl,
                                0,
                            )
                        )

            elif ev_type == "price_change":
                changes = item.get("changes") or item.get("price_changes") or [item]
                for idx, chg in enumerate(changes):
                    c_asset = str(chg.get("asset_id", asset_str))
                    c_inst = _asset_to_u32(c_asset, asset_map)
                    side_raw = str(chg.get("side", "BUY")).upper()
                    sd = int(LobSide.BID if side_raw in ("BUY", "BID", "B") else LobSide.ASK)
                    px_n = decimal_to_nano(chg["price"])
                    q_n = decimal_to_nano(chg.get("size", 0), lot_scale)
                    fl = int(LobFlags.F_LAST) if (idx + 1 == len(changes)) else 0
                    rows.append(
                        (
                            ts_ev_ns,
                            ts_rx_ns,
                            0,
                            seq if idx == 0 else 0,
                            px_n,
                            q_n,
                            c_inst,
                            0,
                            int(LobEventKind.LEVEL_SET),
                            sd,
                            fl,
                            0,
                        )
                    )

            elif ev_type in ("last_trade_price", "trade"):
                px_n = decimal_to_nano(item["price"])
                q_n = decimal_to_nano(item.get("size", "1"), lot_scale)
                side_raw = str(item.get("side", "BUY")).upper()
                sd = int(LobSide.BID if side_raw in ("BUY", "BID", "B") else LobSide.ASK)
                rows.append(
                    (
                        ts_ev_ns,
                        ts_rx_ns,
                        0,
                        seq,
                        px_n,
                        q_n,
                        inst_id,
                        0,
                        int(LobEventKind.TRADE),
                        sd,
                        int(LobFlags.F_LAST),
                        0,
                    )
                )

    return np.array(rows, dtype=CANONICAL_EVENT_DTYPE)


def parse_hyperliquid_ws_jsonl(
    lines: Iterable[str],
    *,
    lot_scale: Decimal = LOT_SCALE_DEFAULT,
) -> NDArray[Any]:
    """Parse recorded Hyperliquid WebSocket JSONL (`l2Book` snapshots and `trades`)."""
    rows: list[tuple[Any, ...]] = []
    for line in lines:
        msg = json.loads(line)
        chan = str(msg.get("channel", ""))
        data = msg.get("data")
        ts_rx_ns = int(msg.get("ts_recv_ns", 0))
        seq = int(msg.get("seq", 0))

        if chan == "l2Book" and isinstance(data, dict):
            coin = str(data.get("coin", "BTC"))
            inst_id = _asset_to_u32(coin)
            ts_ev_ns = int(data.get("time", 0)) * 1_000_000
            if ts_rx_ns == 0:
                ts_rx_ns = ts_ev_ns
            levels = data.get("levels", [[], []])
            flat: list[tuple[int, int, int]] = []
            for b in levels[0] if len(levels) >= 1 else []:
                flat.append((int(LobSide.BID), decimal_to_nano(b["px"]), decimal_to_nano(b["sz"], lot_scale)))
            for a in levels[1] if len(levels) >= 2 else []:
                flat.append((int(LobSide.ASK), decimal_to_nano(a["px"]), decimal_to_nano(a["sz"], lot_scale)))
            for idx, (sd, px_n, q_n) in enumerate(flat):
                fl = int(LobFlags.F_SNAPSHOT | (LobFlags.F_LAST if idx + 1 == len(flat) else 0))
                rows.append((ts_ev_ns, ts_rx_ns, 0, seq if idx == 0 else 0, px_n, q_n, inst_id, 0, int(LobEventKind.LEVEL_SET), sd, fl, 0))

        elif chan == "trades" and isinstance(data, list):
            for idx, tr in enumerate(data):
                coin = str(tr.get("coin", "BTC"))
                inst_id = _asset_to_u32(coin)
                ts_ev_ns = int(tr.get("time", 0)) * 1_000_000
                rx = ts_rx_ns if ts_rx_ns > 0 else ts_ev_ns
                sd = int(LobSide.BID if str(tr.get("side", "B")) == "B" else LobSide.ASK)
                px_n = decimal_to_nano(tr["px"])
                q_n = decimal_to_nano(tr["sz"], lot_scale)
                fl = int(LobFlags.F_LAST) if idx + 1 == len(data) else 0
                rows.append((ts_ev_ns, rx, int(tr.get("tid", 0)), seq if idx == 0 else 0, px_n, q_n, inst_id, 0, int(LobEventKind.TRADE), sd, fl, 0))

    return np.array(rows, dtype=CANONICAL_EVENT_DTYPE)


def parse_binance_ws_jsonl(
    lines: Iterable[str],
    *,
    lot_scale: Decimal = LOT_SCALE_DEFAULT,
) -> NDArray[Any]:
    """Parse recorded Binance `depthUpdate` + REST snapshot + `aggTrade` JSONL."""
    rows: list[tuple[Any, ...]] = []
    synthetic_seq = 0
    prev_u: int | None = None

    for line in lines:
        msg = json.loads(line)
        payload = msg.get("data", msg) if isinstance(msg, dict) else {}
        if not isinstance(payload, dict):
            continue
        ts_rx_ns = int(msg.get("ts_recv_ns", 0))
        sym = str(payload.get("s", msg.get("symbol", "BTCUSDT")))
        inst_id = _asset_to_u32(sym)

        if "lastUpdateId" in payload and ("bids" in payload or "asks" in payload):
            prev_u = int(payload["lastUpdateId"])
            synthetic_seq += 1
            ts_ev_ns = ts_rx_ns
            flat_s: list[tuple[int, int, int]] = []
            for b in payload.get("bids", []):
                flat_s.append((int(LobSide.BID), decimal_to_nano(b[0]), decimal_to_nano(b[1], lot_scale)))
            for a in payload.get("asks", []):
                flat_s.append((int(LobSide.ASK), decimal_to_nano(a[0]), decimal_to_nano(a[1], lot_scale)))
            for idx, (sd, px_n, q_n) in enumerate(flat_s):
                fl = int(LobFlags.F_SNAPSHOT | (LobFlags.F_LAST if idx + 1 == len(flat_s) else 0))
                rows.append((ts_ev_ns, ts_rx_ns, 0, synthetic_seq if idx == 0 else 0, px_n, q_n, inst_id, 0, int(LobEventKind.LEVEL_SET), sd, fl, 0))
            continue

        ev_kind = str(payload.get("e", ""))
        if ev_kind == "depthUpdate":
            ts_ev_ns = int(payload.get("E", 0)) * 1_000_000
            if ts_rx_ns == 0:
                ts_rx_ns = ts_ev_ns
            big_u = int(payload["U"])
            little_u = int(payload["u"])
            pu = payload.get("pu")
            if prev_u is not None:
                if pu is not None and int(pu) != prev_u:
                    synthetic_seq += 2
                elif big_u > prev_u + 1:
                    synthetic_seq += 2
                else:
                    synthetic_seq += 1
            else:
                synthetic_seq += 1
            prev_u = little_u

            flat_d: list[tuple[int, int, int]] = []
            for b in payload.get("b", []):
                flat_d.append((int(LobSide.BID), decimal_to_nano(b[0]), decimal_to_nano(b[1], lot_scale)))
            for a in payload.get("a", []):
                flat_d.append((int(LobSide.ASK), decimal_to_nano(a[0]), decimal_to_nano(a[1], lot_scale)))
            for idx, (sd, px_n, q_n) in enumerate(flat_d):
                fl = int(LobFlags.F_LAST) if idx + 1 == len(flat_d) else 0
                rows.append((ts_ev_ns, ts_rx_ns, 0, synthetic_seq if idx == 0 else 0, px_n, q_n, inst_id, 0, int(LobEventKind.LEVEL_SET), sd, fl, 0))

        elif ev_kind in ("aggTrade", "trade"):
            ts_ev_ns = int(payload.get("T", payload.get("E", 0))) * 1_000_000
            if ts_rx_ns == 0:
                ts_rx_ns = ts_ev_ns
            px_n = decimal_to_nano(payload["p"])
            q_n = decimal_to_nano(payload["q"], lot_scale)
            sd = int(LobSide.ASK if payload.get("m", False) else LobSide.BID)
            rows.append((ts_ev_ns, ts_rx_ns, int(payload.get("a", 0)), 0, px_n, q_n, inst_id, 1, int(LobEventKind.TRADE), sd, int(LobFlags.F_LAST), 0))

    return np.array(rows, dtype=CANONICAL_EVENT_DTYPE)


def load_tape(
    path: str | Path,
    *,
    venue: str = "auto",
    asset_map: dict[str, int] | None = None,
) -> NDArray[Any]:
    """Auto-detect and parse `.dbn`, `.dbn.zst`, `.npy`, `.parquet`, or venue `.jsonl` tapes."""
    p = Path(path)
    low = p.name.lower()

    if venue == "dbn" or low.endswith(".dbn") or low.endswith(".dbn.zst"):
        return parse_dbn_file(p)

    if low.endswith(".npy"):
        return np.ascontiguousarray(np.load(p), dtype=CANONICAL_EVENT_DTYPE)

    if low.endswith(".parquet"):
        import pyarrow.parquet as pq

        tbl = pq.read_table(p)
        n = tbl.num_rows
        arr = np.zeros(n, dtype=CANONICAL_EVENT_DTYPE)
        for col in CANONICAL_EVENT_DTYPE.names or ():
            if col in tbl.column_names:
                arr[col] = tbl[col].to_numpy()
        return arr

    lines = _read_lines_auto(p)
    if not lines:
        return np.zeros(0, dtype=CANONICAL_EVENT_DTYPE)

    chosen = venue.lower()
    if chosen == "auto":
        first = json.loads(lines[0])
        sample = first[0] if isinstance(first, list) and first else first
        if isinstance(sample, dict):
            if "event_type" in sample or "asset_id" in sample:
                chosen = "polymarket"
            elif sample.get("channel") in ("l2Book", "trades"):
                chosen = "hyperliquid"
            elif "lastUpdateId" in sample or sample.get("e") in ("depthUpdate", "aggTrade") or "stream" in sample:
                chosen = "binance"
            else:
                chosen = "polymarket"

    if chosen == "polymarket":
        return parse_polymarket_ws_jsonl(lines, asset_map=asset_map)
    if chosen == "hyperliquid":
        return parse_hyperliquid_ws_jsonl(lines)
    if chosen == "binance":
        return parse_binance_ws_jsonl(lines)
    raise ValueError(f"Unsupported venue format: {venue}")
