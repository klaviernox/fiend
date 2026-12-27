#pragma once

#include <cstdint>
#include <vector>

#include "fiend/types.hpp"

namespace fiend {

// Reusable scratch buffer for zero-allocation move generation across steps.
struct MoveGenScratch {
    // Open-addressing hash table for deduplicating 52-bit natural keys per BUTTERFLY M_logic.
    // Capacity is always a power of two; generation counter avoids O(cap) clears.
    std::vector<uint64_t> keys;
    std::vector<uint32_t> stamps;
    uint32_t current_stamp = 1;
    size_t count = 0;

    MoveGenScratch() {
        keys.resize(256, 0);
        stamps.resize(256, 0);
    }

    void clear_set() noexcept {
        count = 0;
        ++current_stamp;
        if (current_stamp == 0) {
            std::fill(stamps.begin(), stamps.end(), 0);
            current_stamp = 1;
        }
    }

    void grow() {
        size_t new_cap = keys.size() * 2;
        std::vector<uint64_t> new_keys(new_cap, 0);
        std::vector<uint32_t> new_stamps(new_cap, 0);
        size_t mask = new_cap - 1;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (stamps[i] == current_stamp) {
                uint64_t k = keys[i];
                size_t idx = hash_u64(k) & mask;
                while (new_stamps[idx] == current_stamp) {
                    idx = (idx + 1) & mask;
                }
                new_keys[idx] = k;
                new_stamps[idx] = current_stamp;
            }
        }
        keys.swap(new_keys);
        stamps.swap(new_stamps);
    }

    // Returns true if inserted (new key), false if already present.
    bool insert_key(uint64_t k) {
        if ((count + 1) * 10 >= keys.size() * 7) {
            grow();
        }
        size_t mask = keys.size() - 1;
        size_t idx = hash_u64(k) & mask;
        while (stamps[idx] == current_stamp) {
            if (keys[idx] == k) return false;
            idx = (idx + 1) & mask;
        }
        keys[idx] = k;
        stamps[idx] = current_stamp;
        ++count;
        return true;
    }

private:
    static inline uint64_t hash_u64(uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }
};

// Generates ALL legal actions for `hand` against `last_move` (last_move.is_pass() => free play).
// Zero heuristic pruning by default (max_voluntary_wild = 4); strictly enforces rules.md section 3
// equivalence deduplication. Writes logic-level voluntary wildcard count e in [0..4] into Action::logic.pad.
// Actions are emitted contiguously grouped by M_logic (type, rank, length).
void generate_legal_actions(
    const CardCount& hand,
    const Move& last_move,
    std::vector<Action>& out,
    MoveGenScratch& scratch,
    int max_voluntary_wild = 4);

// Convenience overload with thread-local scratch.
void generate_legal_actions(
    const CardCount& hand,
    const Move& last_move,
    std::vector<Action>& out,
    int max_voluntary_wild = 4);

// Independent specification-level legality validator (rules.md section 2 & 3).
// Checks hand containment, wildcard rules, target existence, and beats(action.logic, last_move).
bool is_legal_action(
    const CardCount& hand,
    const Move& last_move,
    const Action& action);

}  // namespace fiend
