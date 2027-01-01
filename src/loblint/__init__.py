"""loblint: Zero-allocation C++20 L2/L3 orderbook tape verifier and Parquet/hftbacktest sanitizer."""

from loblint.export import export_hftbacktest_npz, export_parquet, to_pyarrow_table
from loblint.ffi import (
    CANONICAL_EVENT_DTYPE,
    DEFECT_NAMES,
    AuditResult,
    DefectFinding,
    LobAuditConfig,
    LobEventKind,
    LobFlags,
    LobSide,
    LobStatus,
    decode_dbn_mbo_bytes,
    sanitize_events,
    verify_events,
)
from loblint.ingest import (
    load_tape,
    parse_binance_ws_jsonl,
    parse_dbn_file,
    parse_hyperliquid_ws_jsonl,
    parse_polymarket_ws_jsonl,
)
from loblint.rl_eval import RlPolicyInversionReport, evaluate_rl_phantom_fill_inversion

__version__ = "0.2.0"

__all__ = [
    "AuditResult",
    "CANONICAL_EVENT_DTYPE",
    "DEFECT_NAMES",
    "DefectFinding",
    "LobAuditConfig",
    "LobEventKind",
    "LobFlags",
    "LobSide",
    "LobStatus",
    "RlPolicyInversionReport",
    "__version__",
    "decode_dbn_mbo_bytes",
    "evaluate_rl_phantom_fill_inversion",
    "export_hftbacktest_npz",
    "export_parquet",
    "load_tape",
    "parse_binance_ws_jsonl",
    "parse_dbn_file",
    "parse_hyperliquid_ws_jsonl",
    "parse_polymarket_ws_jsonl",
    "sanitize_events",
    "to_pyarrow_table",
    "verify_events",
]
