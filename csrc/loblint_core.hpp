#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {

enum LobEventKind : uint8_t {
    LOB_KIND_ADD = 1,
    LOB_KIND_MODIFY = 2,
    LOB_KIND_CANCEL = 3,
    LOB_KIND_TRADE = 4,
    LOB_KIND_FILL = 5,
    LOB_KIND_CLEAR = 6,
    LOB_KIND_LEVEL_SET = 7,
    LOB_KIND_STATUS = 8,
    LOB_KIND_GAP_RESET = 9,
};

enum LobSide : uint8_t {
    LOB_SIDE_NONE = 0,
    LOB_SIDE_BID = 1,
    LOB_SIDE_ASK = 2,
};

enum LobFlags : uint8_t {
    LOB_F_LAST = 0x80,
    LOB_F_TOB = 0x40,
    LOB_F_SNAPSHOT = 0x20,
    LOB_F_MBP = 0x10,
    LOB_F_BAD_TS_RECV = 0x08,
    LOB_F_MAYBE_BAD_BOOK = 0x04,
};

enum LobStatusCode : uint8_t {
    LOB_STATUS_CONTINUOUS = 0,
    LOB_STATUS_AUCTION = 1,
    LOB_STATUS_HALTED = 2,
    LOB_STATUS_PRE_OPEN = 3,
};

enum LobDefectCode : uint16_t {
    LOB001_SEQ_GAP = 1,
    LOB002_CROSSED_BOOK = 2,
    LOB003_ORPHAN_ORDER = 3,
    LOB004_DUPLICATE_OR_GHOST_ORDER = 4,
    LOB005_TORN_SNAPSHOT = 5,
    LOB006_TIMESTAMP_INVERSION = 6,
    LOB007_GRID_OR_OVERFLOW = 7,
    LOB008_PHANTOM_TRADE_THROUGH = 8,
    LOB009_CROSS_INSTRUMENT = 9,
    LOB010_COMPLEMENT_ARB_VIOLATION = 10,
    LOB011_HEARTBEAT_FREEZE = 11,
    LOB012_UNANCHORED_DELTA = 12,
    LOB013_TRANSIENT_CROSS_CANCEL = 13,
};

struct alignas(64) CanonicalEvent {
    uint64_t ts_event_ns;
    uint64_t ts_recv_ns;
    uint64_t order_id;
    uint64_t seq;
    int64_t price_nano;
    uint64_t qty_lots;
    uint32_t instrument_id;
    uint16_t channel_id;
    uint8_t kind;
    uint8_t side;
    uint8_t flags;
    uint8_t status_code;
    uint8_t _pad[6];
};

static_assert(sizeof(CanonicalEvent) == 64, "CanonicalEvent must occupy exactly one 64-byte cache line");

struct LobConfig {
    int64_t tick_size_nano;
    uint64_t max_clock_skew_ns;
    uint64_t max_heartbeat_gap_ns;
    int64_t complement_sum_max_nano;
    uint32_t primary_instrument_id;
    uint32_t complement_instrument_id;
    uint8_t require_snapshot_anchor;
    uint8_t book_mode_l2;
    uint32_t max_findings_recorded;
};

struct LobFinding {
    uint64_t event_index;
    uint64_t ts_recv_ns;
    uint64_t seq;
    int64_t detail_price_a;
    int64_t detail_price_b;
    uint16_t code;
    uint16_t channel_id;
    uint32_t instrument_id;
};

struct LobAuditSummary {
    uint64_t events_processed;
    uint64_t packets_committed;
    uint64_t defect_counts[14];
    uint64_t total_defects;
    uint64_t clean_passive_fills;
    uint64_t corrupted_passive_fills;
    double phantom_fill_pct;
    double corrupted_adverse_bps;
    double elapsed_seconds;
    double throughput_mps;
    int64_t final_best_bid_nano;
    int64_t final_best_ask_nano;
    uint64_t peak_active_orders;
};

int loblint_verify_buffer(
    const CanonicalEvent* events,
    size_t n_events,
    const LobConfig* cfg,
    LobAuditSummary* out_summary,
    LobFinding* out_findings,
    size_t max_out_findings,
    size_t* out_n_findings
);

int loblint_sanitize_buffer(
    const CanonicalEvent* events,
    size_t n_events,
    const LobConfig* cfg,
    CanonicalEvent* out_events,
    size_t max_out_events,
    size_t* out_n_events,
    LobAuditSummary* out_summary
);

int loblint_decode_dbn_mbo_bytes(
    const uint8_t* raw_bytes,
    size_t n_bytes,
    CanonicalEvent* out_events,
    size_t max_out_events,
    size_t* out_n_events
);

}  // extern "C"
