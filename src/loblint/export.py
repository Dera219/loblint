"""Zero-copy PyArrow, Parquet, and hftbacktest v2 `.npz` exporters for sanitized tapes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from loblint.ffi import CANONICAL_EVENT_DTYPE, LobEventKind, LobFlags, LobSide

HFTBACKTEST_EVENT_DTYPE = np.dtype(
    [
        ("ev", "<u8"),
        ("exch_ts", "<i8"),
        ("local_ts", "<i8"),
        ("px", "<f8"),
        ("qty", "<f8"),
        ("order_id", "<u8"),
        ("ival", "<i8"),
        ("fval", "<f8"),
    ],
    align=True,
)

_HFT_DEPTH_EVENT = np.uint64(1)
_HFT_TRADE_EVENT = np.uint64(2)
_HFT_DEPTH_CLEAR_EVENT = np.uint64(3)
_HFT_DEPTH_SNAPSHOT_EVENT = np.uint64(4)
_HFT_ADD_ORDER_EVENT = np.uint64(10)
_HFT_CANCEL_ORDER_EVENT = np.uint64(11)
_HFT_MODIFY_ORDER_EVENT = np.uint64(12)
_HFT_FILL_EVENT = np.uint64(13)
_HFT_EXCH_EVENT = np.uint64(1 << 31)
_HFT_LOCAL_EVENT = np.uint64(1 << 30)
_HFT_BUY_EVENT = np.uint64(1 << 29)
_HFT_SELL_EVENT = np.uint64(1 << 28)


def to_pyarrow_table(events: NDArray[Any]) -> Any:
    """Convert a CanonicalEvent array to a PyArrow Table using zero-copy column buffers."""
    import pyarrow as pa

    arr = np.ascontiguousarray(events, dtype=CANONICAL_EVENT_DTYPE)
    names = list(CANONICAL_EVENT_DTYPE.names or ())
    arrays = [pa.array(arr[col]) for col in names]
    return pa.Table.from_arrays(arrays, names=names)


def export_parquet(events: NDArray[Any], out_path: str | Path, compression: str = "zstd") -> Path:
    """Write sanitized CanonicalEvent tape to Zstd-compressed Parquet."""
    import pyarrow.parquet as pq

    dst = Path(out_path)
    tbl = to_pyarrow_table(events)
    pq.write_table(tbl, dst, compression=compression)
    return dst


def export_hftbacktest_npz(
    events: NDArray[Any],
    out_path: str | Path,
    *,
    price_scale: float = 1e9,
    lot_scale: float = 1.0,
) -> Path:
    """Export sanitized CanonicalEvent stream into hftbacktest v2 structured `.npz` (`data`)."""
    arr = np.ascontiguousarray(events, dtype=CANONICAL_EVENT_DTYPE)
    keep_mask = (arr["kind"] != int(LobEventKind.GAP_RESET)) & (arr["kind"] != int(LobEventKind.STATUS))
    src = arr[keep_mask]

    n = src.size
    out = np.zeros(n, dtype=HFTBACKTEST_EVENT_DTYPE)
    if n > 0:
        kinds = src["kind"]
        sides = src["side"]
        flags = src["flags"]

        ev_bits = np.full(n, _HFT_EXCH_EVENT | _HFT_LOCAL_EVENT, dtype=np.uint64)
        ev_bits |= np.where(sides == int(LobSide.BID), _HFT_BUY_EVENT, np.uint64(0))
        ev_bits |= np.where(sides == int(LobSide.ASK), _HFT_SELL_EVENT, np.uint64(0))

        base_type = np.zeros(n, dtype=np.uint64)
        is_snap = (flags & int(LobFlags.F_SNAPSHOT)) != 0
        lvl_type = np.where(is_snap, _HFT_DEPTH_SNAPSHOT_EVENT, _HFT_DEPTH_EVENT)
        base_type = np.where(kinds == int(LobEventKind.LEVEL_SET), lvl_type, base_type)
        base_type = np.where(kinds == int(LobEventKind.TRADE), _HFT_TRADE_EVENT, base_type)
        base_type = np.where(kinds == int(LobEventKind.CLEAR), _HFT_DEPTH_CLEAR_EVENT, base_type)
        base_type = np.where(kinds == int(LobEventKind.ADD), _HFT_ADD_ORDER_EVENT, base_type)
        base_type = np.where(kinds == int(LobEventKind.CANCEL), _HFT_CANCEL_ORDER_EVENT, base_type)
        base_type = np.where(kinds == int(LobEventKind.MODIFY), _HFT_MODIFY_ORDER_EVENT, base_type)
        base_type = np.where(kinds == int(LobEventKind.FILL), _HFT_FILL_EVENT, base_type)

        out["ev"] = ev_bits | base_type
        out["exch_ts"] = src["ts_event_ns"].astype(np.int64)
        out["local_ts"] = src["ts_recv_ns"].astype(np.int64)
        out["px"] = src["price_nano"].astype(np.float64) / price_scale
        out["qty"] = src["qty_lots"].astype(np.float64) / lot_scale
        out["order_id"] = src["order_id"]

    dst = Path(out_path)
    np.savez_compressed(dst, data=out)
    return dst
