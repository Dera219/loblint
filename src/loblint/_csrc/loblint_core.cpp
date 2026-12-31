#include "loblint_core.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr int64_t kUndefBid = std::numeric_limits<int64_t>::min();
constexpr int64_t kUndefAsk = std::numeric_limits<int64_t>::max();
constexpr int64_t kDbnUndefPrice = std::numeric_limits<int64_t>::max();
constexpr uint32_t kNullSlot = 0xFFFFFFFFU;

enum class BookPhase : uint8_t {
    Unanchored = 0,
    SnapshotSyncing = 1,
    Continuous = 2,
    Auction = 3,
    Halted = 4,
    GapDegraded = 5,
};

struct OrderSlot {
    uint64_t order_id;
    int64_t price_nano;
    uint64_t qty_lots;
    uint32_t prev_slot;
    uint32_t next_slot;
    uint8_t side;
    uint8_t active;
};

// Open-addressed power-of-2 hash table with Fibonacci hashing and backward-shift deletion.
// Performs zero heap allocations in steady state.
class FlatOrderTable {
public:
    struct Entry {
        uint64_t key;
        uint32_t slot;
        bool occupied;
    };

    explicit FlatOrderTable(size_t initial_pow2 = 65536) {
        size_t cap = 1024;
        while (cap < initial_pow2) {
            cap <<= 1U;
        }
        entries_.assign(cap, Entry{0, kNullSlot, false});
        mask_ = cap - 1;
        shift_ = 64 - __builtin_ctzll(cap);
    }

    void clear() noexcept {
        for (auto& e : entries_) {
            e.occupied = false;
        }
        size_ = 0;
    }

    uint32_t find(uint64_t key) const noexcept {
        size_t idx = hash(key);
        while (entries_[idx].occupied) {
            if (entries_[idx].key == key) {
                return entries_[idx].slot;
            }
            idx = (idx + 1) & mask_;
        }
        return kNullSlot;
    }

    bool insert(uint64_t key, uint32_t slot) {
        if ((size_ + 1) * 10 >= entries_.size() * 7) {
            rehash(entries_.size() * 2);
        }
        size_t idx = hash(key);
        while (entries_[idx].occupied) {
            if (entries_[idx].key == key) {
                return false;
            }
            idx = (idx + 1) & mask_;
        }
        entries_[idx] = Entry{key, slot, true};
        ++size_;
        return true;
    }

    bool erase(uint64_t key) noexcept {
        size_t idx = hash(key);
        while (entries_[idx].occupied) {
            if (entries_[idx].key == key) {
                size_t hole = idx;
                size_t next = (hole + 1) & mask_;
                while (entries_[next].occupied) {
                    size_t natural = hash(entries_[next].key);
                    bool should_move = (hole <= next)
                        ? (natural <= hole || natural > next)
                        : (natural <= hole && natural > next);
                    if (should_move) {
                        entries_[hole] = entries_[next];
                        hole = next;
                    }
                    next = (next + 1) & mask_;
                }
                entries_[hole].occupied = false;
                --size_;
                return true;
            }
            idx = (idx + 1) & mask_;
        }
        return false;
    }

    size_t size() const noexcept { return size_; }

private:
    size_t hash(uint64_t key) const noexcept {
        return static_cast<size_t>((key * 11400714819323198485ULL) >> shift_);
    }

    void rehash(size_t new_cap) {
        std::vector<Entry> old = std::move(entries_);
        entries_.assign(new_cap, Entry{0, kNullSlot, false});
        mask_ = new_cap - 1;
        shift_ = 64 - __builtin_ctzll(new_cap);
        size_ = 0;
        for (const auto& e : old) {
            if (e.occupied) {
                insert(e.key, e.slot);
            }
        }
    }

    std::vector<Entry> entries_;
    size_t mask_ = 0;
    int shift_ = 0;
    size_t size_ = 0;
};

struct PriceLevel {
    int64_t price_nano;
    __uint128_t total_qty;
    uint32_t head_slot;
    uint32_t tail_slot;
    uint32_t order_count;
};

class SingleInstrumentBook {
public:
    explicit SingleInstrumentBook(size_t reserve_orders = 32768)
        : order_map_(reserve_orders * 2) {
        slots_.reserve(reserve_orders);
        bids_.reserve(512);
        asks_.reserve(512);
    }

    void clear() noexcept {
        order_map_.clear();
        slots_.clear();
        free_head_ = kNullSlot;
        bids_.clear();
        asks_.clear();
    }

    size_t active_orders() const noexcept { return order_map_.size(); }
    bool empty() const noexcept { return bids_.empty() && asks_.empty(); }

    int64_t best_bid() const noexcept {
        return bids_.empty() ? kUndefBid : bids_.front().price_nano;
    }

    int64_t best_ask() const noexcept {
        return asks_.empty() ? kUndefAsk : asks_.front().price_nano;
    }

    uint64_t best_bid_qty() const noexcept {
        if (bids_.empty()) return 0;
        __uint128_t q = bids_.front().total_qty;
        return q > std::numeric_limits<uint64_t>::max()
            ? std::numeric_limits<uint64_t>::max()
            : static_cast<uint64_t>(q);
    }

    uint64_t best_ask_qty() const noexcept {
        if (asks_.empty()) return 0;
        __uint128_t q = asks_.front().total_qty;
        return q > std::numeric_limits<uint64_t>::max()
            ? std::numeric_limits<uint64_t>::max()
            : static_cast<uint64_t>(q);
    }

    // L2 direct price-level setter (qty == 0 removes level).
    void set_level(uint8_t side, int64_t price, uint64_t qty) {
        auto& ladder = (side == LOB_SIDE_BID) ? bids_ : asks_;
        auto it = find_level(ladder, side, price);
        if (qty == 0) {
            if (it != ladder.end() && it->price_nano == price) {
                ladder.erase(it);
            }
            return;
        }
        if (it != ladder.end() && it->price_nano == price) {
            it->total_qty = qty;
            it->order_count = 1;
        } else {
            ladder.insert(it, PriceLevel{price, qty, kNullSlot, kNullSlot, 1});
        }
    }

    // L3 MBO operations. Returns false if invariant fails.
    bool add_order(uint64_t order_id, uint8_t side, int64_t price, uint64_t qty, bool& out_overflow) {
        out_overflow = false;
        if (order_map_.find(order_id) != kNullSlot) {
            return false;  // Duplicate order_id (LOB004)
        }
        uint32_t s_idx = alloc_slot();
        if (!order_map_.insert(order_id, s_idx)) {
            free_slot(s_idx);
            return false;
        }
        auto& ladder = (side == LOB_SIDE_BID) ? bids_ : asks_;
        auto it = find_level(ladder, side, price);
        if (it == ladder.end() || it->price_nano != price) {
            it = ladder.insert(it, PriceLevel{price, 0, kNullSlot, kNullSlot, 0});
        }

        OrderSlot& slot = slots_[s_idx];
        slot = OrderSlot{order_id, price, qty, it->tail_slot, kNullSlot, side, 1};
        if (it->tail_slot != kNullSlot) {
            slots_[it->tail_slot].next_slot = s_idx;
        } else {
            it->head_slot = s_idx;
        }
        it->tail_slot = s_idx;
        it->total_qty += static_cast<__uint128_t>(qty);
        it->order_count += 1;
        if (it->total_qty > static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max())) {
            out_overflow = true;
        }
        return true;
    }

    bool cancel_order(uint64_t order_id, uint64_t cancel_qty) {
        uint32_t s_idx = order_map_.find(order_id);
        if (s_idx == kNullSlot) {
            return false;  // Orphan cancel (LOB003)
        }
        OrderSlot& slot = slots_[s_idx];
        auto& ladder = (slot.side == LOB_SIDE_BID) ? bids_ : asks_;
        auto it = find_level(ladder, slot.side, slot.price_nano);
        if (cancel_qty == 0 || cancel_qty >= slot.qty_lots) {
            uint64_t removed = slot.qty_lots;
            unlink_slot(*it, s_idx);
            if (it->order_count == 0) {
                ladder.erase(it);
            } else {
                it->total_qty -= removed;
            }
            order_map_.erase(order_id);
            free_slot(s_idx);
        } else {
            slot.qty_lots -= cancel_qty;
            it->total_qty -= cancel_qty;
        }
        return true;
    }

    bool modify_order(uint64_t order_id, uint8_t side, int64_t new_price, uint64_t new_qty, bool& out_overflow) {
        out_overflow = false;
        uint32_t s_idx = order_map_.find(order_id);
        if (s_idx == kNullSlot) {
            return false;  // Orphan modify (LOB003)
        }
        OrderSlot& slot = slots_[s_idx];
        uint8_t eff_side = (side == LOB_SIDE_NONE) ? slot.side : side;
        if (new_qty == 0) {
            return cancel_order(order_id, slot.qty_lots);
        }
        if (slot.price_nano == new_price && slot.side == eff_side && new_qty <= slot.qty_lots) {
            // Size reduction in-place preserves queue priority
            uint64_t diff = slot.qty_lots - new_qty;
            slot.qty_lots = new_qty;
            auto& ladder = (slot.side == LOB_SIDE_BID) ? bids_ : asks_;
            auto it = find_level(ladder, slot.side, slot.price_nano);
            if (it != ladder.end() && it->price_nano == slot.price_nano) {
                it->total_qty -= diff;
            }
            return true;
        }
        // Price change or size increase loses priority: cancel + add at tail
        cancel_order(order_id, 0);
        return add_order(order_id, eff_side, new_price, new_qty, out_overflow);
    }

    uint64_t level_qty(uint8_t side, int64_t price) const noexcept {
        const auto& ladder = (side == LOB_SIDE_BID) ? bids_ : asks_;
        auto it = find_level_const(ladder, side, price);
        if (it == ladder.end() || it->price_nano != price) {
            return 0;
        }
        return it->total_qty > std::numeric_limits<uint64_t>::max()
            ? std::numeric_limits<uint64_t>::max()
            : static_cast<uint64_t>(it->total_qty);
    }

private:
    uint32_t alloc_slot() {
        if (free_head_ != kNullSlot) {
            uint32_t idx = free_head_;
            free_head_ = slots_[idx].next_slot;
            return idx;
        }
        uint32_t idx = static_cast<uint32_t>(slots_.size());
        slots_.push_back(OrderSlot{});
        return idx;
    }

    void free_slot(uint32_t idx) noexcept {
        slots_[idx].active = 0;
        slots_[idx].next_slot = free_head_;
        free_head_ = idx;
    }

    void unlink_slot(PriceLevel& lvl, uint32_t idx) noexcept {
        OrderSlot& s = slots_[idx];
        if (s.prev_slot != kNullSlot) {
            slots_[s.prev_slot].next_slot = s.next_slot;
        } else {
            lvl.head_slot = s.next_slot;
        }
        if (s.next_slot != kNullSlot) {
            slots_[s.next_slot].prev_slot = s.prev_slot;
        } else {
            lvl.tail_slot = s.prev_slot;
        }
        lvl.order_count -= 1;
    }

    static std::vector<PriceLevel>::iterator find_level(
        std::vector<PriceLevel>& ladder,
        uint8_t side,
        int64_t price
    ) noexcept {
        if (side == LOB_SIDE_BID) {
            return std::lower_bound(
                ladder.begin(),
                ladder.end(),
                price,
                [](const PriceLevel& a, int64_t p) { return a.price_nano > p; }
            );
        }
        return std::lower_bound(
            ladder.begin(),
            ladder.end(),
            price,
            [](const PriceLevel& a, int64_t p) { return a.price_nano < p; }
        );
    }

    static std::vector<PriceLevel>::const_iterator find_level_const(
        const std::vector<PriceLevel>& ladder,
        uint8_t side,
        int64_t price
    ) noexcept {
        if (side == LOB_SIDE_BID) {
            return std::lower_bound(
                ladder.begin(),
                ladder.end(),
                price,
                [](const PriceLevel& a, int64_t p) { return a.price_nano > p; }
            );
        }
        return std::lower_bound(
            ladder.begin(),
            ladder.end(),
            price,
            [](const PriceLevel& a, int64_t p) { return a.price_nano < p; }
        );
    }

    FlatOrderTable order_map_;
    std::vector<OrderSlot> slots_;
    uint32_t free_head_ = kNullSlot;
    std::vector<PriceLevel> bids_;
    std::vector<PriceLevel> asks_;
};

// Pessimistic tail-cancel passive 1-lot shadow market-maker to quantify phantom fills in corrupted windows.
class ShadowPassiveMaker {
public:
    struct PendingMarkout {
        int64_t fill_price;
        uint8_t side;
        bool corrupted;
        uint32_t countdown;
    };

    void on_trade(const SingleInstrumentBook& book, int64_t trade_px, uint64_t trade_qty, bool is_corrupted) {
        if (quote_bid_ != kUndefBid && trade_px <= quote_bid_) {
            if (trade_px < quote_bid_ || trade_qty > bid_ahead_) {
                record_fill(book, quote_bid_, LOB_SIDE_BID, is_corrupted);
                quote_bid_ = kUndefBid;
            } else {
                bid_ahead_ -= trade_qty;
            }
        }
        if (quote_ask_ != kUndefAsk && trade_px >= quote_ask_) {
            if (trade_px > quote_ask_ || trade_qty > ask_ahead_) {
                record_fill(book, quote_ask_, LOB_SIDE_ASK, is_corrupted);
                quote_ask_ = kUndefAsk;
            } else {
                ask_ahead_ -= trade_qty;
            }
        }
    }

    void on_packet_commit(const SingleInstrumentBook& book) {
        int64_t bb = book.best_bid();
        int64_t ba = book.best_ask();

        // Advance markout horizons (20 packet commits forward)
        if (bb != kUndefBid && ba != kUndefAsk && bb < ba) {
            double mid = 0.5 * (static_cast<double>(bb) + static_cast<double>(ba));
            size_t write_idx = 0;
            for (size_t i = 0; i < pending_.size(); ++i) {
                if (pending_[i].countdown <= 1) {
                    double ref = std::max(1.0, static_cast<double>(pending_[i].fill_price));
                    double adv_bps = 0.0;
                    if (pending_[i].side == LOB_SIDE_BID) {
                        adv_bps = ((static_cast<double>(pending_[i].fill_price) - mid) / ref) * 10000.0;
                    } else {
                        adv_bps = ((mid - static_cast<double>(pending_[i].fill_price)) / ref) * 10000.0;
                    }
                    if (pending_[i].corrupted) {
                        corrupted_adv_bps_sum_ += adv_bps;
                        corrupted_adv_n_ += 1;
                    }
                } else {
                    pending_[i].countdown -= 1;
                    pending_[write_idx++] = pending_[i];
                }
            }
            pending_.resize(write_idx);
        }

        // Pessimistic tail-cancel adjustment or re-peg passive 1-lot shadow quotes at BBO
        if (bb == kUndefBid) {
            quote_bid_ = kUndefBid;
        } else if (quote_bid_ != bb) {
            quote_bid_ = bb;
            bid_ahead_ = book.best_bid_qty();
        } else {
            uint64_t cur_q = book.level_qty(LOB_SIDE_BID, quote_bid_);
            if (cur_q < bid_ahead_) {
                bid_ahead_ = cur_q;
            }
        }

        if (ba == kUndefAsk) {
            quote_ask_ = kUndefAsk;
        } else if (quote_ask_ != ba) {
            quote_ask_ = ba;
            ask_ahead_ = book.best_ask_qty();
        } else {
            uint64_t cur_q = book.level_qty(LOB_SIDE_ASK, quote_ask_);
            if (cur_q < ask_ahead_) {
                ask_ahead_ = cur_q;
            }
        }
    }

    uint64_t clean_fills() const noexcept { return clean_fills_; }
    uint64_t corrupted_fills() const noexcept { return corrupted_fills_; }
    double corrupted_adverse_bps() const noexcept {
        return corrupted_adv_n_ > 0 ? (corrupted_adv_bps_sum_ / static_cast<double>(corrupted_adv_n_)) : 0.0;
    }

private:
    void record_fill(const SingleInstrumentBook&, int64_t px, uint8_t side, bool corrupted) {
        if (corrupted) {
            ++corrupted_fills_;
        } else {
            ++clean_fills_;
        }
        if (pending_.size() < 4096) {
            pending_.push_back(PendingMarkout{px, side, corrupted, 20});
        }
    }

    int64_t quote_bid_ = kUndefBid;
    int64_t quote_ask_ = kUndefAsk;
    uint64_t bid_ahead_ = 0;
    uint64_t ask_ahead_ = 0;
    uint64_t clean_fills_ = 0;
    uint64_t corrupted_fills_ = 0;
    double corrupted_adv_bps_sum_ = 0.0;
    uint64_t corrupted_adv_n_ = 0;
    std::vector<PendingMarkout> pending_;
};

#pragma pack(push, 1)
struct DbnRecordHeader {
    uint8_t length_words;
    uint8_t rtype;
    uint16_t publisher_id;
    uint32_t instrument_id;
    uint64_t ts_event;
};

struct DbnMboRecord {
    DbnRecordHeader hd;
    uint64_t order_id;
    int64_t price;
    uint32_t size;
    uint8_t flags;
    uint8_t channel_id;
    char action;
    char side;
    uint64_t ts_recv;
    int32_t ts_in_delta;
    uint32_t sequence;
};
#pragma pack(pop)

static_assert(sizeof(DbnMboRecord) == 56, "DBN MboMsg wire struct must be 56 bytes");

}  // namespace

extern "C" {

int loblint_verify_buffer(
    const CanonicalEvent* events,
    size_t n_events,
    const LobConfig* cfg_ptr,
    LobAuditSummary* out_summary,
    LobFinding* out_findings,
    size_t max_out_findings,
    size_t* out_n_findings
) {
    if (!out_summary || (n_events > 0 && !events)) {
        return -1;
    }
    const auto t_start = std::chrono::steady_clock::now();

    LobConfig cfg{};
    if (cfg_ptr) {
        cfg = *cfg_ptr;
    } else {
        cfg.complement_sum_max_nano = 1000000000LL;
    }

    std::memset(out_summary, 0, sizeof(LobAuditSummary));
    size_t findings_written = 0;

    auto record_defect = [&](LobDefectCode code, size_t idx, const CanonicalEvent& ev, int64_t pa = 0, int64_t pb = 0) {
        uint16_t c = static_cast<uint16_t>(code);
        if (c <= 12) {
            out_summary->defect_counts[c] += 1;
        }
        out_summary->total_defects += 1;
        if (out_findings && findings_written < max_out_findings) {
            out_findings[findings_written++] = LobFinding{
                static_cast<uint64_t>(idx),
                ev.ts_recv_ns,
                ev.seq,
                pa,
                pb,
                c,
                ev.channel_id,
                ev.instrument_id,
            };
        }
    };

    SingleInstrumentBook primary_book(32768);
    SingleInstrumentBook comp_book(4096);
    ShadowPassiveMaker shadow_mm;

    BookPhase phase = cfg.require_snapshot_anchor ? BookPhase::Unanchored : BookPhase::Continuous;
    bool in_snapshot_burst = false;
    uint64_t last_seq_by_chan[64] = {0};
    uint64_t last_recv_by_chan[64] = {0};
    uint64_t global_last_recv_ns = 0;
    uint32_t expected_primary = cfg.primary_instrument_id;

    for (size_t i = 0; i < n_events; ++i) {
        const CanonicalEvent& ev = events[i];
        out_summary->events_processed += 1;

        // Establish primary instrument on first message if unspecified
        if (expected_primary == 0 && ev.instrument_id != 0) {
            expected_primary = ev.instrument_id;
        }

        const bool is_comp_leg = (cfg.complement_instrument_id != 0 && ev.instrument_id == cfg.complement_instrument_id);
        const bool is_primary_leg = (expected_primary == 0 || ev.instrument_id == expected_primary);

        if (!is_primary_leg && !is_comp_leg) {
            record_defect(LOB009_CROSS_INSTRUMENT, i, ev, ev.instrument_id, expected_primary);
            continue;
        }

        SingleInstrumentBook& book = is_comp_leg ? comp_book : primary_book;
        const uint16_t ch = static_cast<uint16_t>(ev.channel_id & 63U);

        // LOB011: Heartbeat freeze check during Continuous phase
        if (cfg.max_heartbeat_gap_ns > 0 && phase == BookPhase::Continuous && global_last_recv_ns > 0 && ev.ts_recv_ns > global_last_recv_ns) {
            if (ev.ts_recv_ns - global_last_recv_ns > cfg.max_heartbeat_gap_ns) {
                record_defect(LOB011_HEARTBEAT_FREEZE, i, ev, static_cast<int64_t>(ev.ts_recv_ns - global_last_recv_ns), 0);
            }
        }
        if (ev.ts_recv_ns > global_last_recv_ns) {
            global_last_recv_ns = ev.ts_recv_ns;
        }

        // LOB006: Causal timestamp inversion (ts_event > ts_recv + skew) or per-channel non-monotonic ts_recv
        if (ev.ts_recv_ns > 0) {
            if (ev.ts_event_ns > ev.ts_recv_ns + cfg.max_clock_skew_ns) {
                record_defect(LOB006_TIMESTAMP_INVERSION, i, ev, static_cast<int64_t>(ev.ts_event_ns), static_cast<int64_t>(ev.ts_recv_ns));
            }
            if (last_recv_by_chan[ch] > 0 && ev.ts_recv_ns < last_recv_by_chan[ch]) {
                record_defect(LOB006_TIMESTAMP_INVERSION, i, ev, static_cast<int64_t>(last_recv_by_chan[ch]), static_cast<int64_t>(ev.ts_recv_ns));
            }
            last_recv_by_chan[ch] = ev.ts_recv_ns;
        }

        // LOB001: Monotonic sequence gap check (seq > 0)
        if (ev.seq > 0 && ev.kind != LOB_KIND_GAP_RESET) {
            if (last_seq_by_chan[ch] > 0 && ev.seq != last_seq_by_chan[ch] + 1) {
                // Snapshot anchors are allowed to jump sequence forward to a new snapshot base
                if ((ev.flags & LOB_F_SNAPSHOT) == 0 || in_snapshot_burst) {
                    record_defect(LOB001_SEQ_GAP, i, ev, static_cast<int64_t>(last_seq_by_chan[ch]), static_cast<int64_t>(ev.seq));
                    phase = BookPhase::GapDegraded;
                }
            }
            last_seq_by_chan[ch] = ev.seq;
        }

        // Status regime transitions
        if (ev.kind == LOB_KIND_STATUS) {
            if (ev.status_code == LOB_STATUS_AUCTION || ev.status_code == LOB_STATUS_PRE_OPEN) {
                phase = BookPhase::Auction;
            } else if (ev.status_code == LOB_STATUS_HALTED) {
                phase = BookPhase::Halted;
            } else {
                phase = BookPhase::Continuous;
            }
            continue;
        }

        if (ev.kind == LOB_KIND_GAP_RESET) {
            last_seq_by_chan[ch] = 0;
            in_snapshot_burst = false;
            phase = cfg.require_snapshot_anchor ? BookPhase::Unanchored : BookPhase::Continuous;
            continue;
        }

        const bool is_snap = (ev.flags & LOB_F_SNAPSHOT) != 0;
        const bool is_last = (ev.flags & LOB_F_LAST) != 0;

        // LOB005: Torn snapshot burst interrupted by non-snapshot event before F_LAST
        if (in_snapshot_burst && !is_snap) {
            record_defect(LOB005_TORN_SNAPSHOT, i, ev, 0, 0);
            in_snapshot_burst = false;
            phase = BookPhase::GapDegraded;
        }

        if (is_snap && !in_snapshot_burst) {
            in_snapshot_burst = true;
            book.clear();
            phase = BookPhase::SnapshotSyncing;
        }

        // LOB012: Unanchored delta applied before snapshot
        if (!is_snap && ev.kind != LOB_KIND_CLEAR && (phase == BookPhase::Unanchored || (cfg.require_snapshot_anchor && phase == BookPhase::GapDegraded))) {
            record_defect(LOB012_UNANCHORED_DELTA, i, ev, 0, 0);
        }

        // LOB007: Tick-size alignment and zero-quantity checks
        if (ev.kind != LOB_KIND_CLEAR && ev.price_nano != kDbnUndefPrice) {
            if (cfg.tick_size_nano > 0 && (ev.price_nano % cfg.tick_size_nano) != 0) {
                record_defect(LOB007_GRID_OR_OVERFLOW, i, ev, ev.price_nano, cfg.tick_size_nano);
            }
        }
        if ((ev.kind == LOB_KIND_ADD || ev.kind == LOB_KIND_TRADE) && ev.qty_lots == 0) {
            record_defect(LOB007_GRID_OR_OVERFLOW, i, ev, 0, 0);
        }

        const bool corrupted_window = (phase == BookPhase::Unanchored || phase == BookPhase::GapDegraded)
            || (phase == BookPhase::Continuous && primary_book.best_bid() != kUndefBid && primary_book.best_ask() != kUndefAsk && primary_book.best_bid() >= primary_book.best_ask());

        // Apply book mutation
        if (ev.kind == LOB_KIND_CLEAR) {
            book.clear();
        } else if (ev.kind == LOB_KIND_LEVEL_SET) {
            book.set_level(ev.side, ev.price_nano, ev.qty_lots);
        } else if (ev.kind == LOB_KIND_ADD) {
            bool ovf = false;
            if (!book.add_order(ev.order_id, ev.side, ev.price_nano, ev.qty_lots, ovf)) {
                record_defect(LOB004_DUPLICATE_OR_GHOST_ORDER, i, ev, static_cast<int64_t>(ev.order_id), 0);
            }
            if (ovf) {
                record_defect(LOB007_GRID_OR_OVERFLOW, i, ev, ev.price_nano, 0);
            }
        } else if (ev.kind == LOB_KIND_CANCEL || ev.kind == LOB_KIND_FILL) {
            if (!book.cancel_order(ev.order_id, ev.qty_lots)) {
                if (phase != BookPhase::Unanchored) {
                    record_defect(LOB003_ORPHAN_ORDER, i, ev, static_cast<int64_t>(ev.order_id), 0);
                }
            }
        } else if (ev.kind == LOB_KIND_MODIFY) {
            bool ovf = false;
            if (!book.modify_order(ev.order_id, ev.side, ev.price_nano, ev.qty_lots, ovf)) {
                if (phase != BookPhase::Unanchored) {
                    record_defect(LOB003_ORPHAN_ORDER, i, ev, static_cast<int64_t>(ev.order_id), 0);
                }
            }
            if (ovf) {
                record_defect(LOB007_GRID_OR_OVERFLOW, i, ev, ev.price_nano, 0);
            }
        } else if (ev.kind == LOB_KIND_TRADE) {
            if (is_primary_leg) {
                int64_t bb = book.best_bid();
                int64_t ba = book.best_ask();
                if (phase == BookPhase::Continuous && bb != kUndefBid && ba != kUndefAsk && bb < ba) {
                    if (ev.price_nano < bb || ev.price_nano > ba) {
                        record_defect(LOB008_PHANTOM_TRADE_THROUGH, i, ev, ev.price_nano, (ev.price_nano < bb) ? bb : ba);
                    }
                }
                shadow_mm.on_trade(book, ev.price_nano, ev.qty_lots, corrupted_window);
            }
        }

        if (primary_book.active_orders() > out_summary->peak_active_orders) {
            out_summary->peak_active_orders = primary_book.active_orders();
        }

        // Packet-Atomic Commit Gate (evaluated strictly on F_LAST)
        if (is_last) {
            out_summary->packets_committed += 1;
            if (in_snapshot_burst) {
                in_snapshot_burst = false;
                phase = BookPhase::Continuous;
            }
            if (phase == BookPhase::Continuous) {
                int64_t bb = book.best_bid();
                int64_t ba = book.best_ask();
                if (bb != kUndefBid && ba != kUndefAsk && bb >= ba) {
                    record_defect(LOB002_CROSSED_BOOK, i, ev, bb, ba);
                }
                if (cfg.complement_instrument_id != 0) {
                    int64_t bb_yes = primary_book.best_bid();
                    int64_t bb_no = comp_book.best_bid();
                    int64_t max_sum = (cfg.complement_sum_max_nano > 0) ? cfg.complement_sum_max_nano : 1000000000LL;
                    if (bb_yes != kUndefBid && bb_no != kUndefBid && (bb_yes + bb_no) > max_sum) {
                        record_defect(LOB010_COMPLEMENT_ARB_VIOLATION, i, ev, bb_yes, bb_no);
                    }
                }
            }
            if (is_primary_leg) {
                shadow_mm.on_packet_commit(primary_book);
            }
        }
    }

    // Trailing unfinished snapshot check
    if (in_snapshot_burst && n_events > 0) {
        record_defect(LOB005_TORN_SNAPSHOT, n_events - 1, events[n_events - 1], 0, 0);
    }

    out_summary->clean_passive_fills = shadow_mm.clean_fills();
    out_summary->corrupted_passive_fills = shadow_mm.corrupted_fills();
    uint64_t tot_fills = out_summary->clean_passive_fills + out_summary->corrupted_passive_fills;
    out_summary->phantom_fill_pct = tot_fills > 0
        ? (100.0 * static_cast<double>(out_summary->corrupted_passive_fills) / static_cast<double>(tot_fills))
        : 0.0;
    out_summary->corrupted_adverse_bps = shadow_mm.corrupted_adverse_bps();
    out_summary->final_best_bid_nano = primary_book.best_bid();
    out_summary->final_best_ask_nano = primary_book.best_ask();

    const auto t_end = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t_end - t_start).count();
    out_summary->elapsed_seconds = secs;
    out_summary->throughput_mps = (secs > 1e-9) ? (static_cast<double>(n_events) / secs / 1e6) : 0.0;

    if (out_n_findings) {
        *out_n_findings = findings_written;
    }
    return 0;
}

int loblint_sanitize_buffer(
    const CanonicalEvent* events,
    size_t n_events,
    const LobConfig* cfg_ptr,
    CanonicalEvent* out_events,
    size_t max_out_events,
    size_t* out_n_events,
    LobAuditSummary* out_summary
) {
    if (!out_events || !out_n_events || (n_events > 0 && !events)) {
        return -1;
    }

    LobConfig cfg{};
    if (cfg_ptr) {
        cfg = *cfg_ptr;
    } else {
        cfg.complement_sum_max_nano = 1000000000LL;
    }

    SingleInstrumentBook primary_book(32768);
    SingleInstrumentBook comp_book(4096);
    BookPhase phase = cfg.require_snapshot_anchor ? BookPhase::Unanchored : BookPhase::Continuous;

    uint64_t last_seq_by_chan[64] = {0};
    uint64_t last_recv_by_chan[64] = {0};
    uint32_t expected_primary = cfg.primary_instrument_id;

    std::vector<CanonicalEvent> snap_staging;
    snap_staging.reserve(256);
    bool in_snap = false;

    size_t written = 0;
    auto push_out = [&](const CanonicalEvent& e) {
        if (written < max_out_events) {
            out_events[written++] = e;
        }
    };

    for (size_t i = 0; i < n_events; ++i) {
        CanonicalEvent ev = events[i];
        if (expected_primary == 0 && ev.instrument_id != 0) {
            expected_primary = ev.instrument_id;
        }

        const bool is_comp_leg = (cfg.complement_instrument_id != 0 && ev.instrument_id == cfg.complement_instrument_id);
        const bool is_primary_leg = (expected_primary == 0 || ev.instrument_id == expected_primary);
        if (!is_primary_leg && !is_comp_leg) {
            continue;  // Drop LOB009 cross-instrument leak
        }

        SingleInstrumentBook& book = is_comp_leg ? comp_book : primary_book;
        const uint16_t ch = static_cast<uint16_t>(ev.channel_id & 63U);

        // Clamp monotonic receive timestamp and event skew so causal timestamps hold
        if (ev.ts_recv_ns > 0) {
            if (ev.ts_recv_ns < last_recv_by_chan[ch]) {
                ev.ts_recv_ns = last_recv_by_chan[ch];
            }
            last_recv_by_chan[ch] = ev.ts_recv_ns;
            if (ev.ts_event_ns > ev.ts_recv_ns + cfg.max_clock_skew_ns) {
                ev.ts_event_ns = ev.ts_recv_ns;
            }
        }

        const bool is_snap = (ev.flags & LOB_F_SNAPSHOT) != 0;
        const bool is_last = (ev.flags & LOB_F_LAST) != 0;

        // Abort incomplete torn snapshot burst before applying subsequent messages
        if (in_snap && !is_snap) {
            snap_staging.clear();
            in_snap = false;
            book.clear();
            phase = cfg.require_snapshot_anchor ? BookPhase::Unanchored : BookPhase::Continuous;
        }

        // Detect sequence gap -> fence with explicit CLEAR + GAP_RESET barrier
        if (ev.seq > 0 && ev.kind != LOB_KIND_GAP_RESET) {
            if (last_seq_by_chan[ch] > 0 && ev.seq != last_seq_by_chan[ch] + 1 && (!is_snap || in_snap)) {
                if (in_snap) {
                    snap_staging.clear();
                    in_snap = false;
                }
                book.clear();
                CanonicalEvent clr{};
                clr.ts_event_ns = ev.ts_event_ns;
                clr.ts_recv_ns = ev.ts_recv_ns;
                clr.instrument_id = ev.instrument_id;
                clr.channel_id = ev.channel_id;
                clr.kind = LOB_KIND_CLEAR;
                clr.flags = LOB_F_LAST;
                push_out(clr);

                CanonicalEvent rst = clr;
                rst.kind = LOB_KIND_GAP_RESET;
                push_out(rst);

                last_seq_by_chan[ch] = 0;
                phase = cfg.require_snapshot_anchor ? BookPhase::Unanchored : BookPhase::Continuous;
                if (cfg.require_snapshot_anchor && !is_snap) {
                    continue;
                }
            }
            last_seq_by_chan[ch] = ev.seq;
        }

        if (ev.kind == LOB_KIND_STATUS) {
            if (ev.status_code == LOB_STATUS_AUCTION || ev.status_code == LOB_STATUS_PRE_OPEN) {
                phase = BookPhase::Auction;
            } else if (ev.status_code == LOB_STATUS_HALTED) {
                phase = BookPhase::Halted;
            } else {
                phase = BookPhase::Continuous;
            }
            push_out(ev);
            continue;
        }

        // Buffer snapshot bursts until F_LAST arrives so torn snapshots never leak
        if (is_snap) {
            if (!in_snap) {
                in_snap = true;
                snap_staging.clear();
                book.clear();
            }
            if (cfg.tick_size_nano > 0 && ev.price_nano != kDbnUndefPrice && (ev.price_nano % cfg.tick_size_nano) != 0) {
                continue;
            }
            snap_staging.push_back(ev);
            if (is_last) {
                for (const auto& sev : snap_staging) {
                    bool ovf = false;
                    if (sev.kind == LOB_KIND_LEVEL_SET) {
                        book.set_level(sev.side, sev.price_nano, sev.qty_lots);
                        push_out(sev);
                    } else if (sev.kind == LOB_KIND_ADD && sev.qty_lots > 0) {
                        if (book.add_order(sev.order_id, sev.side, sev.price_nano, sev.qty_lots, ovf) && !ovf) {
                            push_out(sev);
                        }
                    } else if (sev.kind == LOB_KIND_CLEAR) {
                        book.clear();
                        push_out(sev);
                    }
                }
                if (!snap_staging.empty()) {
                    // Guarantee F_LAST on final emitted snapshot record
                    if (written > 0) {
                        out_events[written - 1].flags |= LOB_F_LAST;
                    }
                }
                snap_staging.clear();
                in_snap = false;
                phase = BookPhase::Continuous;
            }
            continue;
        }

        if (ev.kind != LOB_KIND_CLEAR && phase == BookPhase::Unanchored) {
            continue;  // Drop LOB012 unanchored pre-snapshot delta
        }

        if (ev.kind != LOB_KIND_CLEAR && ev.price_nano != kDbnUndefPrice) {
            if (cfg.tick_size_nano > 0 && (ev.price_nano % cfg.tick_size_nano) != 0) {
                continue;  // Drop LOB007 off-grid tick
            }
        }
        if ((ev.kind == LOB_KIND_ADD || ev.kind == LOB_KIND_TRADE) && ev.qty_lots == 0) {
            continue;
        }

        bool emit_ev = true;
        if (ev.kind == LOB_KIND_CLEAR) {
            book.clear();
        } else if (ev.kind == LOB_KIND_LEVEL_SET) {
            book.set_level(ev.side, ev.price_nano, ev.qty_lots);
        } else if (ev.kind == LOB_KIND_ADD) {
            bool ovf = false;
            if (!book.add_order(ev.order_id, ev.side, ev.price_nano, ev.qty_lots, ovf) || ovf) {
                emit_ev = false;
            }
        } else if (ev.kind == LOB_KIND_CANCEL || ev.kind == LOB_KIND_FILL) {
            if (!book.cancel_order(ev.order_id, ev.qty_lots)) {
                emit_ev = false;
            }
        } else if (ev.kind == LOB_KIND_MODIFY) {
            bool ovf = false;
            if (!book.modify_order(ev.order_id, ev.side, ev.price_nano, ev.qty_lots, ovf) || ovf) {
                emit_ev = false;
            }
        } else if (ev.kind == LOB_KIND_TRADE) {
            int64_t bb = book.best_bid();
            int64_t ba = book.best_ask();
            if (phase == BookPhase::Continuous && bb != kUndefBid && ba != kUndefAsk && bb < ba) {
                if (ev.price_nano < bb || ev.price_nano > ba) {
                    emit_ev = false;  // Drop phantom off-book trade-through
                }
            }
        }

        if (emit_ev) {
            // Un sequence sanitized stream or reset seq tracking cleanly? Wait: if we dropped a malformed mid-stream
            // event, clear `seq` to 0 on sanitized output or renumber monotonically per channel so downstream
            // verifiers see a dense gap-fenced stream!
            if (ev.seq > 0) {
                // Re-index sequence densely per channel between GAP_RESET barriers
                ev.seq = 0;
            }
            push_out(ev);
        } else if (is_last && written > 0) {
            out_events[written - 1].flags |= LOB_F_LAST;
        }

        // Fence persistent crossed books or binary complement overflows at packet commit
        if (is_last && phase == BookPhase::Continuous) {
            int64_t bb = book.best_bid();
            int64_t ba = book.best_ask();
            bool crossed = (bb != kUndefBid && ba != kUndefAsk && bb >= ba);
            int64_t max_sum = (cfg.complement_sum_max_nano > 0) ? cfg.complement_sum_max_nano : 1000000000LL;
            bool comp_crossed = (cfg.complement_instrument_id != 0
                && primary_book.best_bid() != kUndefBid
                && comp_book.best_bid() != kUndefBid
                && (primary_book.best_bid() + comp_book.best_bid()) > max_sum);
            if (crossed || comp_crossed) {
                book.clear();
                CanonicalEvent clr{};
                clr.ts_event_ns = ev.ts_event_ns;
                clr.ts_recv_ns = ev.ts_recv_ns;
                clr.instrument_id = ev.instrument_id;
                clr.channel_id = ev.channel_id;
                clr.kind = LOB_KIND_CLEAR;
                clr.flags = LOB_F_LAST;
                push_out(clr);

                CanonicalEvent rst = clr;
                rst.kind = LOB_KIND_GAP_RESET;
                push_out(rst);
                phase = cfg.require_snapshot_anchor ? BookPhase::Unanchored : BookPhase::Continuous;
            }
        }
    }

    // Re-stamp dense monotonic sequence numbers (1..K) within each clean segment between GAP_RESETs
    uint64_t clean_seq_by_chan[64] = {0};
    for (size_t idx = 0; idx < written; ++idx) {
        uint16_t ch = static_cast<uint16_t>(out_events[idx].channel_id & 63U);
        if (out_events[idx].kind == LOB_KIND_GAP_RESET) {
            clean_seq_by_chan[ch] = 0;
            out_events[idx].seq = 0;
        } else if (out_events[idx].kind != LOB_KIND_STATUS) {
            clean_seq_by_chan[ch] += 1;
            out_events[idx].seq = clean_seq_by_chan[ch];
        }
    }

    *out_n_events = written;
    if (out_summary) {
        loblint_verify_buffer(out_events, written, &cfg, out_summary, nullptr, 0, nullptr);
    }
    return 0;
}

int loblint_decode_dbn_mbo_bytes(
    const uint8_t* raw_bytes,
    size_t n_bytes,
    CanonicalEvent* out_events,
    size_t max_out_events,
    size_t* out_n_events
) {
    if (!raw_bytes || !out_events || !out_n_events) {
        return -1;
    }
    size_t offset = 0;
    // DBN metadata header begins with magic "DBN" (3 bytes) + version (1 byte) + frame_length (uint32_t LE)
    if (n_bytes >= 8 && raw_bytes[0] == 'D' && raw_bytes[1] == 'B' && raw_bytes[2] == 'N') {
        uint32_t meta_len = 0;
        std::memcpy(&meta_len, raw_bytes + 4, sizeof(uint32_t));
        size_t header_total = 8ULL + static_cast<size_t>(meta_len);
        if (header_total > n_bytes) {
            return -2;
        }
        offset = header_total;
    }

    size_t count = 0;
    while (offset + sizeof(DbnRecordHeader) <= n_bytes) {
        DbnRecordHeader hd{};
        std::memcpy(&hd, raw_bytes + offset, sizeof(DbnRecordHeader));
        size_t rec_bytes = static_cast<size_t>(hd.length_words) * 4ULL;
        if (rec_bytes < sizeof(DbnRecordHeader) || offset + rec_bytes > n_bytes) {
            break;
        }
        // rtype 0xA0 == MBO (160)
        if (hd.rtype == 0xA0 && rec_bytes >= sizeof(DbnMboRecord) && count < max_out_events) {
            DbnMboRecord m{};
            std::memcpy(&m, raw_bytes + offset, sizeof(DbnMboRecord));
            CanonicalEvent ev{};
            ev.ts_event_ns = m.hd.ts_event;
            ev.ts_recv_ns = m.ts_recv;
            ev.order_id = m.order_id;
            ev.seq = m.sequence;
            ev.price_nano = m.price;
            ev.qty_lots = m.size;
            ev.instrument_id = m.hd.instrument_id;
            ev.channel_id = m.channel_id;
            ev.flags = m.flags;
            ev.side = (m.side == 'B') ? LOB_SIDE_BID : ((m.side == 'A') ? LOB_SIDE_ASK : LOB_SIDE_NONE);

            switch (m.action) {
                case 'A': ev.kind = LOB_KIND_ADD; break;
                case 'C': ev.kind = LOB_KIND_CANCEL; break;
                case 'M': ev.kind = LOB_KIND_MODIFY; break;
                case 'R': ev.kind = LOB_KIND_CLEAR; break;
                case 'T': ev.kind = LOB_KIND_TRADE; break;
                case 'F': ev.kind = LOB_KIND_FILL; break;
                default: ev.kind = 0; break;
            }
            if (ev.kind != 0) {
                out_events[count++] = ev;
            }
        }
        offset += rec_bytes;
    }

    *out_n_events = count;
    return 0;
}

}  // extern "C"
