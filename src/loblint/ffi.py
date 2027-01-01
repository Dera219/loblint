"""Zero-copy 64-byte ctypes / NumPy FFI bridge to the C++20 loblint engine."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
from numpy.typing import NDArray


class LobEventKind(IntEnum):
    ADD = 1
    MODIFY = 2
    CANCEL = 3
    TRADE = 4
    FILL = 5
    CLEAR = 6
    LEVEL_SET = 7
    STATUS = 8
    GAP_RESET = 9


class LobSide(IntEnum):
    NONE = 0
    BID = 1
    ASK = 2


class LobFlags(IntEnum):
    F_LAST = 0x80
    F_TOB = 0x40
    F_SNAPSHOT = 0x20
    F_MBP = 0x10
    F_BAD_TS_RECV = 0x08
    F_MAYBE_BAD_BOOK = 0x04


class LobStatus(IntEnum):
    CONTINUOUS = 0
    AUCTION = 1
    HALTED = 2
    PRE_OPEN = 3


DEFECT_NAMES: dict[int, str] = {
    1: "LOB001_SEQ_GAP",
    2: "LOB002_CROSSED_BOOK",
    3: "LOB003_ORPHAN_ORDER",
    4: "LOB004_DUPLICATE_OR_GHOST_ORDER",
    5: "LOB005_TORN_SNAPSHOT",
    6: "LOB006_TIMESTAMP_INVERSION",
    7: "LOB007_GRID_OR_OVERFLOW",
    8: "LOB008_PHANTOM_TRADE_THROUGH",
    9: "LOB009_CROSS_INSTRUMENT",
    10: "LOB010_COMPLEMENT_ARB_VIOLATION",
    11: "LOB011_HEARTBEAT_FREEZE",
    12: "LOB012_UNANCHORED_DELTA",
    13: "LOB013_TRANSIENT_CROSS_CANCEL",
}

# Exact 64-byte cache-line NumPy structured dtype matching `struct alignas(64) CanonicalEvent`
CANONICAL_EVENT_DTYPE = np.dtype(
    {
        "names": [
            "ts_event_ns",
            "ts_recv_ns",
            "order_id",
            "seq",
            "price_nano",
            "qty_lots",
            "instrument_id",
            "channel_id",
            "kind",
            "side",
            "flags",
            "status_code",
        ],
        "formats": [
            "<u8",
            "<u8",
            "<u8",
            "<u8",
            "<i8",
            "<u8",
            "<u4",
            "<u2",
            "u1",
            "u1",
            "u1",
            "u1",
        ],
        "offsets": [0, 8, 16, 24, 32, 40, 48, 52, 54, 55, 56, 57],
        "itemsize": 64,
    }
)


class _CLobConfig(ctypes.Structure):
    _fields_ = [
        ("tick_size_nano", ctypes.c_int64),
        ("max_clock_skew_ns", ctypes.c_uint64),
        ("max_heartbeat_gap_ns", ctypes.c_uint64),
        ("complement_sum_max_nano", ctypes.c_int64),
        ("primary_instrument_id", ctypes.c_uint32),
        ("complement_instrument_id", ctypes.c_uint32),
        ("require_snapshot_anchor", ctypes.c_uint8),
        ("book_mode_l2", ctypes.c_uint8),
        ("max_findings_recorded", ctypes.c_uint32),
    ]


class _CLobFinding(ctypes.Structure):
    _fields_ = [
        ("event_index", ctypes.c_uint64),
        ("ts_recv_ns", ctypes.c_uint64),
        ("seq", ctypes.c_uint64),
        ("detail_price_a", ctypes.c_int64),
        ("detail_price_b", ctypes.c_int64),
        ("code", ctypes.c_uint16),
        ("channel_id", ctypes.c_uint16),
        ("instrument_id", ctypes.c_uint32),
    ]


class _CLobAuditSummary(ctypes.Structure):
    _fields_ = [
        ("events_processed", ctypes.c_uint64),
        ("packets_committed", ctypes.c_uint64),
        ("defect_counts", ctypes.c_uint64 * 14),
        ("total_defects", ctypes.c_uint64),
        ("clean_passive_fills", ctypes.c_uint64),
        ("corrupted_passive_fills", ctypes.c_uint64),
        ("phantom_fill_pct", ctypes.c_double),
        ("corrupted_adverse_bps", ctypes.c_double),
        ("elapsed_seconds", ctypes.c_double),
        ("throughput_mps", ctypes.c_double),
        ("final_best_bid_nano", ctypes.c_int64),
        ("final_best_ask_nano", ctypes.c_int64),
        ("peak_active_orders", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class LobAuditConfig:
    tick_size_nano: int = 0
    max_clock_skew_ns: int = 0
    max_heartbeat_gap_ns: int = 0
    complement_sum_max_nano: int = 1_000_000_000
    primary_instrument_id: int = 0
    complement_instrument_id: int = 0
    require_snapshot_anchor: bool = False
    book_mode_l2: bool = False
    max_findings_recorded: int = 256

    def to_c(self) -> _CLobConfig:
        return _CLobConfig(
            tick_size_nano=int(self.tick_size_nano),
            max_clock_skew_ns=int(self.max_clock_skew_ns),
            max_heartbeat_gap_ns=int(self.max_heartbeat_gap_ns),
            complement_sum_max_nano=int(self.complement_sum_max_nano),
            primary_instrument_id=int(self.primary_instrument_id),
            complement_instrument_id=int(self.complement_instrument_id),
            require_snapshot_anchor=1 if self.require_snapshot_anchor else 0,
            book_mode_l2=1 if self.book_mode_l2 else 0,
            max_findings_recorded=int(self.max_findings_recorded),
        )


@dataclass(frozen=True)
class DefectFinding:
    code: int
    name: str
    event_index: int
    ts_recv_ns: int
    seq: int
    channel_id: int
    instrument_id: int
    detail_a: int
    detail_b: int


@dataclass(frozen=True)
class AuditResult:
    events_processed: int
    packets_committed: int
    total_defects: int
    defect_counts: dict[str, int]
    clean_passive_fills: int
    corrupted_passive_fills: int
    phantom_fill_pct: float
    corrupted_adverse_bps: float
    elapsed_seconds: float
    throughput_mps: float
    final_best_bid_nano: int | None
    final_best_ask_nano: int | None
    peak_active_orders: int
    findings: tuple[DefectFinding, ...]

    @property
    def is_clean(self) -> bool:
        return self.total_defects == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_clean": self.is_clean,
            "events_processed": self.events_processed,
            "packets_committed": self.packets_committed,
            "total_defects": self.total_defects,
            "defect_counts": self.defect_counts,
            "clean_passive_fills": self.clean_passive_fills,
            "corrupted_passive_fills": self.corrupted_passive_fills,
            "phantom_fill_pct": round(self.phantom_fill_pct, 4),
            "corrupted_adverse_bps": round(self.corrupted_adverse_bps, 4),
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "throughput_mps": round(self.throughput_mps, 3),
            "final_best_bid_nano": self.final_best_bid_nano,
            "final_best_ask_nano": self.final_best_ask_nano,
            "peak_active_orders": self.peak_active_orders,
            "findings": [
                {
                    "code": f.name,
                    "event_index": f.event_index,
                    "ts_recv_ns": f.ts_recv_ns,
                    "seq": f.seq,
                    "channel_id": f.channel_id,
                    "instrument_id": f.instrument_id,
                    "detail_a": f.detail_a,
                    "detail_b": f.detail_b,
                }
                for f in self.findings
            ],
        }


_LIB_HANDLE: ctypes.CDLL | None = None


def _locate_csrc_dir() -> Path:
    pkg_dir = Path(__file__).resolve().parent
    bundled = pkg_dir / "_csrc"
    if (bundled / "loblint_core.cpp").is_file():
        return bundled
    repo_csrc = pkg_dir.parent.parent / "csrc"
    if (repo_csrc / "loblint_core.cpp").is_file():
        return repo_csrc
    raise FileNotFoundError("Could not locate loblint_core.cpp in package or repository csrc/")


def _load_native_lib() -> ctypes.CDLL:
    global _LIB_HANDLE
    if _LIB_HANDLE is not None:
        return _LIB_HANDLE

    csrc_dir = _locate_csrc_dir()
    cpp_path = csrc_dir / "loblint_core.cpp"
    hpp_path = csrc_dir / "loblint_core.hpp"
    src_hash = hashlib.sha256(cpp_path.read_bytes() + hpp_path.read_bytes()).hexdigest()[:16]
    ext = "dylib" if sys.platform == "darwin" else "so"
    cache_dir = Path(tempfile.gettempdir()) / f"loblint_native_{os.getuid()}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libloblint_{src_hash}.{ext}"

    if not so_path.is_file():
        cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
        if not cxx:
            raise RuntimeError("No C++20 compiler (clang++ or g++) found on PATH to build libloblint")
        tmp_so = cache_dir / f"libloblint_{src_hash}.{os.getpid()}.tmp.{ext}"
        cmd = [
            cxx,
            "-std=c++20",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            "-I",
            str(csrc_dir),
            str(cpp_path),
            "-o",
            str(tmp_so),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        tmp_so.replace(so_path)

    lib = ctypes.CDLL(str(so_path))
    lib.loblint_verify_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CLobConfig),
        ctypes.POINTER(_CLobAuditSummary),
        ctypes.POINTER(_CLobFinding),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.loblint_verify_buffer.restype = ctypes.c_int

    lib.loblint_sanitize_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CLobConfig),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(_CLobAuditSummary),
    ]
    lib.loblint_sanitize_buffer.restype = ctypes.c_int

    lib.loblint_decode_dbn_mbo_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.loblint_decode_dbn_mbo_bytes.restype = ctypes.c_int

    _LIB_HANDLE = lib
    return lib


def _summary_to_result(
    c_sum: _CLobAuditSummary,
    findings_buf: ctypes.Array[_CLobFinding] | None,
    n_findings: int,
) -> AuditResult:
    counts: dict[str, int] = {}
    for code, name in DEFECT_NAMES.items():
        cnt = int(c_sum.defect_counts[code])
        if cnt > 0:
            counts[name] = cnt

    parsed_findings: list[DefectFinding] = []
    if findings_buf is not None:
        for idx in range(n_findings):
            cf = findings_buf[idx]
            parsed_findings.append(
                DefectFinding(
                    code=int(cf.code),
                    name=DEFECT_NAMES.get(int(cf.code), f"LOB{int(cf.code):03d}"),
                    event_index=int(cf.event_index),
                    ts_recv_ns=int(cf.ts_recv_ns),
                    seq=int(cf.seq),
                    channel_id=int(cf.channel_id),
                    instrument_id=int(cf.instrument_id),
                    detail_a=int(cf.detail_price_a),
                    detail_b=int(cf.detail_price_b),
                )
            )

    undef_bid = -(1 << 63)
    undef_ask = (1 << 63) - 1
    bb = None if int(c_sum.final_best_bid_nano) == undef_bid else int(c_sum.final_best_bid_nano)
    ba = None if int(c_sum.final_best_ask_nano) == undef_ask else int(c_sum.final_best_ask_nano)

    return AuditResult(
        events_processed=int(c_sum.events_processed),
        packets_committed=int(c_sum.packets_committed),
        total_defects=int(c_sum.total_defects),
        defect_counts=counts,
        clean_passive_fills=int(c_sum.clean_passive_fills),
        corrupted_passive_fills=int(c_sum.corrupted_passive_fills),
        phantom_fill_pct=float(c_sum.phantom_fill_pct),
        corrupted_adverse_bps=float(c_sum.corrupted_adverse_bps),
        elapsed_seconds=float(c_sum.elapsed_seconds),
        throughput_mps=float(c_sum.throughput_mps),
        final_best_bid_nano=bb,
        final_best_ask_nano=ba,
        peak_active_orders=int(c_sum.peak_active_orders),
        findings=tuple(parsed_findings),
    )


def verify_events(
    events: NDArray[Any],
    config: LobAuditConfig | None = None,
) -> AuditResult:
    """Audit a contiguous CanonicalEvent NumPy array at zero copy inside C++20."""
    arr = np.ascontiguousarray(events, dtype=CANONICAL_EVENT_DTYPE)
    cfg = config or LobAuditConfig()
    c_cfg = cfg.to_c()
    c_sum = _CLobAuditSummary()
    max_f = max(0, int(cfg.max_findings_recorded))
    findings_buf = (_CLobFinding * max_f)() if max_f > 0 else None
    n_f = ctypes.c_size_t(0)

    lib = _load_native_lib()
    rc = lib.loblint_verify_buffer(
        arr.ctypes.data if arr.size > 0 else 0,
        arr.size,
        ctypes.byref(c_cfg),
        ctypes.byref(c_sum),
        findings_buf,
        max_f,
        ctypes.byref(n_f),
    )
    if rc != 0:
        raise RuntimeError(f"loblint_verify_buffer failed with code {rc}")
    return _summary_to_result(c_sum, findings_buf, int(n_f.value))


def sanitize_events(
    events: NDArray[Any],
    config: LobAuditConfig | None = None,
) -> tuple[NDArray[Any], AuditResult]:
    """Deterministically gap-fence and sanitize an event stream, returning (clean_events, post_audit)."""
    arr = np.ascontiguousarray(events, dtype=CANONICAL_EVENT_DTYPE)
    cfg = config or LobAuditConfig()
    c_cfg = cfg.to_c()
    # Worst-case expansion is +2 barrier events per input event on pathological gap every tick
    max_out = max(16, arr.size * 3)
    out_arr = np.zeros(max_out, dtype=CANONICAL_EVENT_DTYPE)
    out_n = ctypes.c_size_t(0)
    c_sum = _CLobAuditSummary()

    lib = _load_native_lib()
    rc = lib.loblint_sanitize_buffer(
        arr.ctypes.data if arr.size > 0 else 0,
        arr.size,
        ctypes.byref(c_cfg),
        out_arr.ctypes.data,
        max_out,
        ctypes.byref(out_n),
        ctypes.byref(c_sum),
    )
    if rc != 0:
        raise RuntimeError(f"loblint_sanitize_buffer failed with code {rc}")

    trimmed = out_arr[: int(out_n.value)].copy()
    post_audit = _summary_to_result(c_sum, None, 0)
    return trimmed, post_audit


def decode_dbn_mbo_bytes(raw_bytes: bytes) -> NDArray[Any]:
    """Decode uncompressed Databento DBN MBO binary bytes into a CanonicalEvent array."""
    n_bytes = len(raw_bytes)
    max_recs = max(1, n_bytes // 56)
    out_arr = np.zeros(max_recs, dtype=CANONICAL_EVENT_DTYPE)
    out_n = ctypes.c_size_t(0)
    buf = (ctypes.c_uint8 * n_bytes).from_buffer_copy(raw_bytes)

    lib = _load_native_lib()
    rc = lib.loblint_decode_dbn_mbo_bytes(
        ctypes.addressof(buf),
        n_bytes,
        out_arr.ctypes.data,
        max_recs,
        ctypes.byref(out_n),
    )
    if rc != 0:
        raise ValueError(f"Invalid DBN stream (decoder returned {rc})")
    return out_arr[: int(out_n.value)].copy()
