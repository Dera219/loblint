#include "loblint_core.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0) {
        size_t n = (argc >= 3) ? static_cast<size_t>(std::strtoull(argv[2], nullptr, 10)) : 1000000ULL;
        std::vector<CanonicalEvent> evs(n);
        size_t half = n / 2;
        for (size_t i = 0; i < n; ++i) {
            evs[i].ts_event_ns = 1700000000000000000ULL + i * 100ULL;
            evs[i].ts_recv_ns = evs[i].ts_event_ns + 50ULL;
            evs[i].seq = i + 1;
            evs[i].instrument_id = 1;
            evs[i].flags = LOB_F_LAST;
            if (i < half) {
                uint64_t oid = i + 1;
                bool is_bid = (oid & 1ULL) == 1ULL;
                int64_t off = static_cast<int64_t>(oid % 64ULL) * 10000000LL;
                evs[i].order_id = oid;
                evs[i].kind = LOB_KIND_ADD;
                evs[i].side = is_bid ? LOB_SIDE_BID : LOB_SIDE_ASK;
                evs[i].price_nano = is_bid ? (100000000000LL - off) : (100010000000LL + off);
                evs[i].qty_lots = 10;
            } else {
                evs[i].order_id = (i - half) + 1;
                evs[i].kind = LOB_KIND_CANCEL;
                evs[i].qty_lots = 10;
            }
        }
        LobConfig cfg{};
        LobAuditSummary sum{};
        loblint_verify_buffer(evs.data(), evs.size(), &cfg, &sum, nullptr, 0, nullptr);
        std::printf(
            "loblint native C++20 bench: %llu events | %.4f s | %.2f M msgs/sec | defects=%llu | peak_orders=%llu\n",
            static_cast<unsigned long long>(sum.events_processed),
            sum.elapsed_seconds,
            sum.throughput_mps,
            static_cast<unsigned long long>(sum.total_defects),
            static_cast<unsigned long long>(sum.peak_active_orders)
        );
        return sum.total_defects == 0 ? 0 : 1;
    }

    if (argc < 2) {
        std::fprintf(stderr, "Usage: loblint_native <file.dbn> | --bench [num_events]\n");
        return 2;
    }

    std::ifstream ifs(argv[1], std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open DBN file: %s\n", argv[1]);
        return 2;
    }
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
        std::fprintf(stderr, "Failed reading DBN file: %s\n", argv[1]);
        return 2;
    }

    size_t max_recs = (raw.size() / 56ULL) + 1ULL;
    std::vector<CanonicalEvent> evs(max_recs);
    size_t n_evs = 0;
    if (loblint_decode_dbn_mbo_bytes(raw.data(), raw.size(), evs.data(), max_recs, &n_evs) != 0) {
        std::fprintf(stderr, "Invalid DBN MBO header in: %s\n", argv[1]);
        return 2;
    }

    LobConfig cfg{};
    LobAuditSummary sum{};
    std::vector<LobFinding> findings(64);
    size_t n_f = 0;
    loblint_verify_buffer(evs.data(), n_evs, &cfg, &sum, findings.data(), findings.size(), &n_f);
    std::printf(
        "[%s] %s | events=%llu | packets=%llu | throughput=%.2f M/s | defects=%llu | phantom_fills=%.2f%%\n",
        sum.total_defects == 0 ? "PASS" : "FAIL",
        argv[1],
        static_cast<unsigned long long>(sum.events_processed),
        static_cast<unsigned long long>(sum.packets_committed),
        sum.throughput_mps,
        static_cast<unsigned long long>(sum.total_defects),
        sum.phantom_fill_pct
    );
    return sum.total_defects == 0 ? 0 : 1;
}
