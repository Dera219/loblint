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
constexpr uint64_t kDbnUndefTimestamp = std::numeric_limits<uint64_t>::max();
constexpr uint32_t kNullSlot = 0xFFFFFFFFU;
constexpr size_t kNumChannels = 65536ULL;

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
    uint8_t crossed_on_add;
};

inline bool is_valid_book_side(uint8_t side) noexcept {
    return side == LOB_SIDE_BID || side == LOB_SIDE_ASK;
}

inline bool is_valid_recv_timestamp(uint64_t ts_recv_ns, uint8_t flags) noexcept {
    return ts_recv_ns > 0
        && ts_recv_ns != kDbnUndefTimestamp
        && (flags & LOB_F_BAD_TS_RECV) == 0;
}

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
    // Purges any resting L3 orders at `price` so order_map_ never retains dangling price levels.
    void set_level(uint8_t side, int64_t price, uint64_t qty) {
        auto& ladder = (side == LOB_SIDE_BID) ? bids_ : asks_;
        auto it = find_level(ladder, side, price);
        if (qty == 0) {
            if (it != ladder.end() && it->price_nano == price) {
                purge_level_orders(*it);
                ladder.erase(it);
            }
            return;
        }
        if (it != ladder.end() && it->price_nano == price) {
            purge_level_orders(*it);
            it->total_qty = qty;
            it->order_count = 1;
        } else {
            ladder.insert(it, PriceLevel{price, qty, kNullSlot, kNullSlot, 1});
        }
    }

    // L3 MBO operations. Returns false if invariant fails.
    bool add_order(
        uint64_t order_id,
        uint8_t side,
        int64_t price,
        uint64_t qty,
        bool check_cross_on_add,
        bool& out_overflow
    ) {
        out_overflow = false;
        if (order_map_.find(order_id) != kNullSlot) {
            return false;  // Duplicate order_id (LOB004)
        }
        bool crossed_opp = false;
        if (check_cross_on_add) {
            if (side == LOB_SIDE_BID) {
                int64_t ba = best_ask();
                if (ba != kUndefAsk && price >= ba) {
                    crossed_opp = true;
                }
            } else if (side == LOB_SIDE_ASK) {
                int64_t bb = best_bid();
                if (bb != kUndefBid && price <= bb) {
                    crossed_opp = true;
                }
            }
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
        slot = OrderSlot{
            order_id,
            price,
            qty,
            it->tail_slot,
            kNullSlot,
            side,
            1,
            static_cast<uint8_t>(crossed_opp ? 1 : 0),
        };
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

    bool cancel_order(
        uint64_t order_id,
        uint64_t cancel_qty,
        bool is_explicit_cancel,
        bool& out_transient_cross_hazard,
        int64_t& out_cross_px,
        int64_t& out_opp_bbo
    ) {
        out_transient_cross_hazard = false;
        out_cross_px = 0;
        out_opp_bbo = 0;
        uint32_t s_idx = order_map_.find(order_id);
        if (s_idx == kNullSlot) {
            return false;  // Orphan cancel (LOB003)
        }
        OrderSlot& slot = slots_[s_idx];
        const uint8_t s_side = slot.side;
        const int64_t s_px = slot.price_nano;
        const bool was_crossed_add = (slot.crossed_on_add != 0);

        auto& ladder = (s_side == LOB_SIDE_BID) ? bids_ : asks_;
        auto it = find_level(ladder, s_side, s_px);
        if (it == ladder.end() || it->price_nano != s_px) {
            order_map_.erase(order_id);
            free_slot(s_idx);
            return false;
        }
        const bool full_remove = (cancel_qty == 0 || cancel_qty >= slot.qty_lots);
        if (full_remove) {
            uint64_t removed = slot.qty_lots;
            unlink_slot(*it, s_idx);
            if (it->order_count == 0) {
                ladder.erase(it);
            } else {
                __uint128_t rem128 = static_cast<__uint128_t>(removed);
                it->total_qty = (it->total_qty > rem128) ? (it->total_qty - rem128) : 0;
            }
            order_map_.erase(order_id);
            free_slot(s_idx);

            // Detect hftbacktest#345 hidden-opposite-level hazard:
            // An ADD that crossed the resting opposite BBO is explicitly CANCELed (not FILLED)
            // while opposite depth still rests at or across `s_px`.
            if (is_explicit_cancel && was_crossed_add) {
                if (s_side == LOB_SIDE_BID) {
                    int64_t ba = best_ask();
                    if (ba != kUndefAsk && s_px >= ba) {
                        out_transient_cross_hazard = true;
                        out_cross_px = s_px;
                        out_opp_bbo = ba;
                    }
                } else if (s_side == LOB_SIDE_ASK) {
                    int64_t bb = best_bid();
                    if (bb != kUndefBid && s_px <= bb) {
                        out_transient_cross_hazard = true;
                        out_cross_px = s_px;
                        out_opp_bbo = bb;
                    }
                }
            }
        } else {
            slot.qty_lots -= cancel_qty;
            __uint128_t c128 = static_cast<__uint128_t>(cancel_qty);
            it->total_qty = (it->total_qty > c128) ? (it->total_qty - c128) : 0;
        }
        return true;
    }

    bool modify_order(
        uint64_t order_id,
        uint8_t side,
        int64_t new_price,
        uint64_t new_qty,
        bool check_cross_on_add,
        bool& out_overflow
    ) {
        out_overflow = false;
        uint32_t s_idx = order_map_.find(order_id);
        if (s_idx == kNullSlot) {
            return false;  // Orphan modify (LOB003)
        }
        OrderSlot& slot = slots_[s_idx];
        uint8_t eff_side = (side == LOB_SIDE_NONE) ? slot.side : side;
        if (!is_valid_book_side(eff_side)) {
            return false;
        }
        bool dummy_haz = false;
        int64_t dummy_a = 0;
        int64_t dummy_b = 0;
        if (new_qty == 0) {
            return cancel_order(order_id, slot.qty_lots, false, dummy_haz, dummy_a, dummy_b);
        }
        if (slot.price_nano == new_price && slot.side == eff_side && new_qty <= slot.qty_lots) {
            uint64_t diff = slot.qty_lots - new_qty;
            auto& ladder = (slot.side == LOB_SIDE_BID) ? bids_ : asks_;
            auto it = find_level(ladder, slot.side, slot.price_nano);
            if (it == ladder.end() || it->price_nano != slot.price_nano) {
                order_map_.erase(order_id);
                free_slot(s_idx);
                return false;
            }
            slot.qty_lots = new_qty;
            __uint128_t d128 = static_cast<__uint128_t>(diff);
            it->total_qty = (it->total_qty > d128) ? (it->total_qty - d128) : 0;
            return true;
        }
        cancel_order(order_id, 0, false, dummy_haz, dummy_a, dummy_b);
        return add_order(order_id, eff_side, new_price, new_qty, check_cross_on_add, out_overflow);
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
        slots_[idx].crossed_on_add = 0;
        slots_[idx].next_slot = free_head_;
        free_head_ = idx;
    }

    void purge_level_orders(PriceLevel& lvl) noexcept {
        uint32_t cur = lvl.head_slot;
        while (cur != kNullSlot) {
            uint32_t nxt = slots_[cur].next_slot;
            order_map_.erase(slots_[cur].order_id);
            free_slot(cur);
            cur = nxt;
        }
        lvl.head_slot = kNullSlot;
        lvl.tail_slot = kNullSlot;
        lvl.order_count = 0;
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
        if (lvl.order_count > 0) {
            lvl.order_count -= 1;
        }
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
        if (c <= 13) {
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

    const BookPhase init_phase = cfg.require_snapshot_anchor ? BookPhase::Unanchored : BookPhase::Continuous;
    BookPhase leg_phase[2] = {init_phase, init_phase};
    bool leg_in_snapshot[2] = {false, false};
    size_t leg_last_snap_idx[2] = {0, 0};

    // Direct 65,536-slot tables per uint16_t channel_id eliminate 6-bit channel_id & 63U aliasing (OSS-LOBLINT-01)
    std::vector<uint64_t> last_seq_by_chan(kNumChannels, 0ULL);
    std::vector<uint64_t> last_recv_by_chan(kNumChannels, 0ULL);
    uint64_t global_last_recv_ns = 0;
    uint32_t expected_primary = cfg.primary_instrument_id;

    for (size_t i = 0; i < n_events; ++i) {
        const CanonicalEvent& ev = events[i];
        out_summary->events_processed += 1;

        if (expected_primary == 0 && ev.instrument_id != 0) {
            expected_primary = ev.instrument_id;
        }

        const bool is_comp_leg = (cfg.complement_instrument_id != 0 && ev.instrument_id == cfg.complement_instrument_id);
        const bool is_primary_leg = (expected_primary == 0 || ev.instrument_id == expected_primary);

        if (!is_primary_leg && !is_comp_leg) {
            record_defect(LOB009_CROSS_INSTRUMENT, i, ev, ev.instrument_id, expected_primary);
            continue;
        }

        const size_t leg = is_comp_leg ? 1ULL : 0ULL;
        SingleInstrumentBook& book = is_comp_leg ? comp_book : primary_book;
        BookPhase& phase = leg_phase[leg];
        bool& in_snapshot_burst = leg_in_snapshot[leg];
        const size_t ch = static_cast<size_t>(ev.channel_id);
        const bool has_valid_rx = is_valid_recv_timestamp(ev.ts_recv_ns, ev.flags);

        // LOB011: Heartbeat freeze check during Continuous phase
        if (has_valid_rx) {
            if (cfg.max_heartbeat_gap_ns > 0 && phase == BookPhase::Continuous && global_last_recv_ns > 0 && ev.ts_recv_ns > global_last_recv_ns) {
                if (ev.ts_recv_ns - global_last_recv_ns > cfg.max_heartbeat_gap_ns) {
                    record_defect(LOB011_HEARTBEAT_FREEZE, i, ev, static_cast<int64_t>(ev.ts_recv_ns - global_last_recv_ns), 0);
                }
            }
            if (ev.ts_recv_ns > global_last_recv_ns) {
                global_last_recv_ns = ev.ts_recv_ns;
            }

            // LOB006: Overflow-safe causal timestamp inversion & DBN UNDEF_TIMESTAMP guard (OSS-LOBLINT-02)
            if (ev.ts_event_ns != kDbnUndefTimestamp
                && ev.ts_event_ns > ev.ts_recv_ns
                && (ev.ts_event_ns - ev.ts_recv_ns) > cfg.max_clock_skew_ns) {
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
                if ((ev.flags & LOB_F_SNAPSHOT) == 0 || in_snapshot_burst) {
                    record_defect(LOB001_SEQ_GAP, i, ev, static_cast<int64_t>(last_seq_by_chan[ch]), static_cast<int64_t>(ev.seq));
                    phase = BookPhase::GapDegraded;
                }
            }
            last_seq_by_chan[ch] = ev.seq;
        }

        // Status regime transitions
        if (ev.kind == LOB_KIND_STATUS) {
            BookPhase next_p = BookPhase::Continuous;
            if (ev.status_code == LOB_STATUS_AUCTION || ev.status_code == LOB_STATUS_PRE_OPEN) {
                next_p = BookPhase::Auction;
            } else if (ev.status_code == LOB_STATUS_HALTED) {
                next_p = BookPhase::Halted;
            }
            if (ev.instrument_id == 0) {
                leg_phase[0] = next_p;
                leg_phase[1] = next_p;
            } else {
                phase = next_p;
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

        // LOB005: Torn snapshot burst interrupted by non-snapshot event on the SAME leg before F_LAST
        if (in_snapshot_burst && !is_snap) {
            record_defect(LOB005_TORN_SNAPSHOT, i, ev, 0, 0);
            in_snapshot_burst = false;
            phase = BookPhase::GapDegraded;
        }

        if (is_snap && !in_snapshot_burst) {
            in_snapshot_burst = true;
            leg_last_snap_idx[leg] = i;
            book.clear();
            phase = BookPhase::SnapshotSyncing;
        } else if (is_snap) {
            leg_last_snap_idx[leg] = i;
        }

        // LOB012: Per-leg unanchored delta check (OSS-LOBLINT-03)
        if (!is_snap && ev.kind != LOB_KIND_CLEAR && (phase == BookPhase::Unanchored || (cfg.require_snapshot_anchor && phase == BookPhase::GapDegraded))) {
            record_defect(LOB012_UNANCHORED_DELTA, i, ev, 0, 0);
        }

        // LOB007: Tick-size alignment, zero-quantity, and valid side checks (OSS-LOBLINT-04)
        if (ev.kind != LOB_KIND_CLEAR && ev.price_nano != kDbnUndefPrice) {
            if (cfg.tick_size_nano > 0 && (ev.price_nano % cfg.tick_size_nano) != 0) {
                record_defect(LOB007_GRID_OR_OVERFLOW, i, ev, ev.price_nano, cfg.tick_size_nano);
            }
        }
        if ((ev.kind == LOB_KIND_ADD || ev.kind == LOB_KIND_TRADE) && ev.qty_lots == 0) {
            record_defect(LOB007_GRID_OR_OVERFLOW, i, ev, 0, 0);
        }

        bool valid_side_for_mutation = true;
        if (ev.kind == LOB_KIND_LEVEL_SET || ev.kind == LOB_KIND_ADD) {
            if (!is_valid_book_side(ev.side)) {
                record_defect(LOB007_GRID_OR_OVERFLOW, i, ev, static_cast<int64_t>(ev.side), 0);
                valid_side_for_mutation = false;
            }
        } else if (ev.kind == LOB_KIND_MODIFY && ev.side != LOB_SIDE_NONE && !is_valid_book_side(ev.side)) {
            record_defect(LOB007_GRID_OR_OVERFLOW, i, ev, static_cast<int64_t>(ev.side), 0);
            valid_side_for_mutation = false;
        }

        const bool corrupted_window = (leg_phase[0] == BookPhase::Unanchored || leg_phase[0] == BookPhase::GapDegraded)
            || (leg_phase[0] == BookPhase::Continuous && primary_book.best_bid() != kUndefBid && primary_book.best_ask() != kUndefAsk && primary_book.best_bid() >= primary_book.best_ask());

        // Apply book mutation
        if (ev.kind == LOB_KIND_CLEAR) {
            book.clear();
        } else if (ev.kind == LOB_KIND_LEVEL_SET) {
            if (valid_side_for_mutation) {
                book.set_level(ev.side, ev.price_nano, ev.qty_lots);
            }
        } else if (ev.kind == LOB_KIND_ADD) {
            if (valid_side_for_mutation) {
                bool ovf = false;
                const bool track_cross = (phase == BookPhase::Continuous && !is_snap);
                if (!book.add_order(ev.order_id, ev.side, ev.price_nano, ev.qty_lots, track_cross, ovf)) {
                    record_defect(LOB004_DUPLICATE_OR_GHOST_ORDER, i, ev, static_cast<int64_t>(ev.order_id), 0);
                }
                if (ovf) {
                    record_defect(LOB007_GRID_OR_OVERFLOW, i, ev, ev.price_nano, 0);
                }
            }
        } else if (ev.kind == LOB_KIND_CANCEL || ev.kind == LOB_KIND_FILL) {
            bool cross_haz = false;
            int64_t haz_px = 0;
            int64_t haz_opp = 0;
            const bool is_explicit_cancel = (ev.kind == LOB_KIND_CANCEL && phase == BookPhase::Continuous);
            if (!book.cancel_order(ev.order_id, ev.qty_lots, is_explicit_cancel, cross_haz, haz_px, haz_opp)) {
                if (phase != BookPhase::Unanchored) {
                    record_defect(LOB003_ORPHAN_ORDER, i, ev, static_cast<int64_t>(ev.order_id), 0);
                }
            } else if (cross_haz) {
                record_defect(LOB013_TRANSIENT_CROSS_CANCEL, i, ev, haz_px, haz_opp);
            }
        } else if (ev.kind == LOB_KIND_MODIFY) {
            if (valid_side_for_mutation) {
                bool ovf = false;
                const bool track_cross = (phase == BookPhase::Continuous && !is_snap);
                if (!book.modify_order(ev.order_id, ev.side, ev.price_nano, ev.qty_lots, track_cross, ovf)) {
                    if (phase != BookPhase::Unanchored) {
                        record_defect(LOB003_ORPHAN_ORDER, i, ev, static_cast<int64_t>(ev.order_id), 0);
                    }
                }
                if (ovf) {
                    record_defect(LOB007_GRID_OR_OVERFLOW, i, ev, ev.price_nano, 0);
                }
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
                if (cfg.complement_instrument_id != 0
                    && leg_phase[0] == BookPhase::Continuous
                    && leg_phase[1] == BookPhase::Continuous) {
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

    if (n_events > 0) {
        for (size_t l = 0; l < 2; ++l) {
            if (leg_in_snapshot[l]) {
                size_t sidx = leg_last_snap_idx[l];
                record_defect(LOB005_TORN_SNAPSHOT, sidx, events[sidx], 0, 0);
            }
        }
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
    const BookPhase init_phase = cfg.require_snapshot_anchor ? BookPhase::Unanchored : BookPhase::Continuous;
    BookPhase leg_phase[2] = {init_phase, init_phase};
    bool leg_in_snap[2] = {false, false};
    std::vector<CanonicalEvent> leg_snap_staging[2];
    leg_snap_staging[0].reserve(256);
    leg_snap_staging[1].reserve(256);

    std::vector<uint64_t> last_seq_by_chan(kNumChannels, 0ULL);
    std::vector<uint64_t> last_recv_by_chan(kNumChannels, 0ULL);
    uint32_t expected_primary = cfg.primary_instrument_id;

    // Track output index of crossing ADD orders so unexecuted crossing ADD+CANCEL pairs
    // (LOB013 / hftbacktest#345) can be neutralized before export!
    FlatOrderTable cross_add_out_idx(1024);

    size_t written = 0;
    std::vector<uint8_t> keep_mask(max_out_events, 1U);
    auto push_out = [&](const CanonicalEvent& e) -> size_t {
        if (written < max_out_events) {
            keep_mask[written] = 1U;
            out_events[written] = e;
            return written++;
        }
        return kNullSlot;
    };

    for (size_t i = 0; i < n_events; ++i) {
        CanonicalEvent ev = events[i];
        if (expected_primary == 0 && ev.instrument_id != 0) {
            expected_primary = ev.instrument_id;
        }

        const bool is_comp_leg = (cfg.complement_instrument_id != 0 && ev.instrument_id == cfg.complement_instrument_id);
        const bool is_primary_leg = (expected_primary == 0 || ev.instrument_id == expected_primary);
        if (!is_primary_leg && !is_comp_leg) {
            continue;
        }

        const size_t leg = is_comp_leg ? 1ULL : 0ULL;
        SingleInstrumentBook& book = is_comp_leg ? comp_book : primary_book;
        BookPhase& phase = leg_phase[leg];
        bool& in_snap = leg_in_snap[leg];
        auto& snap_staging = leg_snap_staging[leg];
        const size_t ch = static_cast<size_t>(ev.channel_id);

        if (is_valid_recv_timestamp(ev.ts_recv_ns, ev.flags)) {
            if (ev.ts_recv_ns < last_recv_by_chan[ch]) {
                ev.ts_recv_ns = last_recv_by_chan[ch];
            }
            last_recv_by_chan[ch] = ev.ts_recv_ns;
            if (ev.ts_event_ns != kDbnUndefTimestamp
                && ev.ts_event_ns > ev.ts_recv_ns
                && (ev.ts_event_ns - ev.ts_recv_ns) > cfg.max_clock_skew_ns) {
                ev.ts_event_ns = ev.ts_recv_ns;
            }
        }

        const bool is_snap = (ev.flags & LOB_F_SNAPSHOT) != 0;
        const bool is_last = (ev.flags & LOB_F_LAST) != 0;

        if (in_snap && !is_snap) {
            snap_staging.clear();
            in_snap = false;
            book.clear();
            phase = cfg.require_snapshot_anchor ? BookPhase::Unanchored : BookPhase::Continuous;
        }

        if (ev.seq > 0 && ev.kind != LOB_KIND_GAP_RESET) {
            if (last_seq_by_chan[ch] > 0 && ev.seq != last_seq_by_chan[ch] + 1 && (!is_snap || in_snap)) {
                if (in_snap) {
                    snap_staging.clear();
                    in_snap = false;
                }
                book.clear();
                cross_add_out_idx.clear();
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
            BookPhase next_p = BookPhase::Continuous;
            if (ev.status_code == LOB_STATUS_AUCTION || ev.status_code == LOB_STATUS_PRE_OPEN) {
                next_p = BookPhase::Auction;
            } else if (ev.status_code == LOB_STATUS_HALTED) {
                next_p = BookPhase::Halted;
            }
            if (ev.instrument_id == 0) {
                leg_phase[0] = next_p;
                leg_phase[1] = next_p;
            } else {
                phase = next_p;
            }
            push_out(ev);
            continue;
        }

        if (ev.kind == LOB_KIND_GAP_RESET) {
            last_seq_by_chan[ch] = 0;
            in_snap = false;
            snap_staging.clear();
            phase = cfg.require_snapshot_anchor ? BookPhase::Unanchored : BookPhase::Continuous;
            push_out(ev);
            continue;
        }

        if (is_snap) {
            if (!in_snap) {
                in_snap = true;
                snap_staging.clear();
                book.clear();
            }
            if (cfg.tick_size_nano > 0 && ev.price_nano != kDbnUndefPrice && (ev.price_nano % cfg.tick_size_nano) != 0) {
                continue;
            }
            if ((ev.kind == LOB_KIND_LEVEL_SET || ev.kind == LOB_KIND_ADD) && !is_valid_book_side(ev.side)) {
                continue;
            }
            snap_staging.push_back(ev);
            if (is_last) {
                size_t emitted_snap = 0;
                for (const auto& sev : snap_staging) {
                    bool ovf = false;
                    if (sev.kind == LOB_KIND_LEVEL_SET && is_valid_book_side(sev.side)) {
                        book.set_level(sev.side, sev.price_nano, sev.qty_lots);
                        push_out(sev);
                        ++emitted_snap;
                    } else if (sev.kind == LOB_KIND_ADD && sev.qty_lots > 0 && is_valid_book_side(sev.side)) {
                        if (book.add_order(sev.order_id, sev.side, sev.price_nano, sev.qty_lots, false, ovf) && !ovf) {
                            push_out(sev);
                            ++emitted_snap;
                        }
                    } else if (sev.kind == LOB_KIND_CLEAR) {
                        book.clear();
                        push_out(sev);
                        ++emitted_snap;
                    }
                }
                if (emitted_snap > 0 && written > 0) {
                    out_events[written - 1].flags |= LOB_F_LAST;
                    phase = BookPhase::Continuous;
                } else {
                    phase = cfg.require_snapshot_anchor ? BookPhase::Unanchored : BookPhase::Continuous;
                }
                snap_staging.clear();
                in_snap = false;
            }
            continue;
        }

        if (ev.kind != LOB_KIND_CLEAR && phase == BookPhase::Unanchored) {
            continue;
        }

        if (ev.kind != LOB_KIND_CLEAR && ev.price_nano != kDbnUndefPrice) {
            if (cfg.tick_size_nano > 0 && (ev.price_nano % cfg.tick_size_nano) != 0) {
                continue;
            }
        }
        if ((ev.kind == LOB_KIND_ADD || ev.kind == LOB_KIND_TRADE) && ev.qty_lots == 0) {
            continue;
        }
        if ((ev.kind == LOB_KIND_LEVEL_SET || ev.kind == LOB_KIND_ADD) && !is_valid_book_side(ev.side)) {
            continue;
        }
        if (ev.kind == LOB_KIND_MODIFY && ev.side != LOB_SIDE_NONE && !is_valid_book_side(ev.side)) {
            continue;
        }

        bool emit_ev = true;
        bool was_cross_add = false;
        if (ev.kind == LOB_KIND_CLEAR) {
            book.clear();
            cross_add_out_idx.clear();
        } else if (ev.kind == LOB_KIND_LEVEL_SET) {
            book.set_level(ev.side, ev.price_nano, ev.qty_lots);
        } else if (ev.kind == LOB_KIND_ADD) {
            bool ovf = false;
            const bool track_cross = (phase == BookPhase::Continuous);
            if (track_cross) {
                if (ev.side == LOB_SIDE_BID && book.best_ask() != kUndefAsk && ev.price_nano >= book.best_ask()) {
                    was_cross_add = true;
                } else if (ev.side == LOB_SIDE_ASK && book.best_bid() != kUndefBid && ev.price_nano <= book.best_bid()) {
                    was_cross_add = true;
                }
            }
            if (!book.add_order(ev.order_id, ev.side, ev.price_nano, ev.qty_lots, track_cross, ovf) || ovf) {
                emit_ev = false;
            }
        } else if (ev.kind == LOB_KIND_CANCEL || ev.kind == LOB_KIND_FILL) {
            bool cross_haz = false;
            int64_t haz_px = 0;
            int64_t haz_opp = 0;
            const bool is_explicit_cancel = (ev.kind == LOB_KIND_CANCEL && phase == BookPhase::Continuous);
            if (!book.cancel_order(ev.order_id, ev.qty_lots, is_explicit_cancel, cross_haz, haz_px, haz_opp)) {
                emit_ev = false;
            } else if (cross_haz) {
                // Elide the unexecuted crossing ADD+CANCEL pair so hftbacktest never hides opposite depth!
                uint32_t add_pos = cross_add_out_idx.find(ev.order_id);
                if (add_pos != kNullSlot && add_pos < written) {
                    keep_mask[add_pos] = 0U;
                    cross_add_out_idx.erase(ev.order_id);
                    emit_ev = false;
                }
            } else {
                cross_add_out_idx.erase(ev.order_id);
            }
        } else if (ev.kind == LOB_KIND_MODIFY) {
            bool ovf = false;
            cross_add_out_idx.erase(ev.order_id);
            if (!book.modify_order(ev.order_id, ev.side, ev.price_nano, ev.qty_lots, phase == BookPhase::Continuous, ovf) || ovf) {
                emit_ev = false;
            }
        } else if (ev.kind == LOB_KIND_TRADE) {
            int64_t bb = book.best_bid();
            int64_t ba = book.best_ask();
            if (phase == BookPhase::Continuous && bb != kUndefBid && ba != kUndefAsk && bb < ba) {
                if (ev.price_nano < bb || ev.price_nano > ba) {
                    emit_ev = false;
                }
            }
        }

        if (emit_ev) {
            if (ev.seq > 0) {
                ev.seq = 0;
            }
            size_t out_pos = push_out(ev);
            if (was_cross_add && out_pos != kNullSlot) {
                cross_add_out_idx.erase(ev.order_id);
                cross_add_out_idx.insert(ev.order_id, static_cast<uint32_t>(out_pos));
            }
        } else if (is_last) {
            // Propagate F_LAST backward to last surviving record if current record was dropped
            for (size_t back = written; back > 0; --back) {
                if (keep_mask[back - 1] != 0U) {
                    out_events[back - 1].flags |= LOB_F_LAST;
                    break;
                }
            }
        }

        if (is_last && phase == BookPhase::Continuous) {
            int64_t bb = book.best_bid();
            int64_t ba = book.best_ask();
            bool crossed = (bb != kUndefBid && ba != kUndefAsk && bb >= ba);
            int64_t max_sum = (cfg.complement_sum_max_nano > 0) ? cfg.complement_sum_max_nano : 1000000000LL;
            bool comp_crossed = (cfg.complement_instrument_id != 0
                && leg_phase[0] == BookPhase::Continuous
                && leg_phase[1] == BookPhase::Continuous
                && primary_book.best_bid() != kUndefBid
                && comp_book.best_bid() != kUndefBid
                && (primary_book.best_bid() + comp_book.best_bid()) > max_sum);
            if (crossed || comp_crossed) {
                book.clear();
                cross_add_out_idx.clear();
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

    // Compact elided LOB013 crossing ADD records and re-stamp dense per-channel sequence numbers
    size_t compacted = 0;
    std::vector<uint64_t> clean_seq_by_chan(kNumChannels, 0ULL);
    for (size_t idx = 0; idx < written; ++idx) {
        if (keep_mask[idx] == 0U) {
            continue;
        }
        CanonicalEvent e = out_events[idx];
        const size_t ch = static_cast<size_t>(e.channel_id);
        if (e.kind == LOB_KIND_GAP_RESET) {
            clean_seq_by_chan[ch] = 0;
            e.seq = 0;
        } else if (e.kind != LOB_KIND_STATUS) {
            clean_seq_by_chan[ch] += 1;
            e.seq = clean_seq_by_chan[ch];
        }
        out_events[compacted++] = e;
    }

    *out_n_events = compacted;
    if (out_summary) {
        loblint_verify_buffer(out_events, compacted, &cfg, out_summary, nullptr, 0, nullptr);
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
