#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace fiend {

constexpr int NUM_PLAYERS = 4;
constexpr int NUM_RANKS = 15;
constexpr int NUM_NATURAL_RANKS = 13;
constexpr int RANK_SJ = 13;
constexpr int RANK_BJ = 14;
constexpr int SEQ_LEN = 14;
constexpr int DECK_SIZE = 108;
constexpr int HAND_INIT_SIZE = 25;
constexpr int BOTTOM_SIZE = 8;

using CardCount = std::array<uint8_t, NUM_RANKS>;

constexpr CardCount MAX_COUNTS = {
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 2, 2
};

// SEQ_IDX:   0   1   2   3   4   5   6   7   8   9  10  11  12  13
// CARD:      A   2   3   4   5   6   7   8   9  10   J   Q   K   A
// RANK_IDX: 11  12   0   1   2   3   4   5   6   7   8   9  10  11
constexpr std::array<uint8_t, SEQ_LEN> SEQ_TO_RANK = {
    11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};

enum class MoveType : uint8_t {
    PASS = 0,
    SINGLE = 1,
    PAIR = 2,
    TRIPLE = 3,
    TRIPLE_PAIR = 4,
    PAIR_STRAIGHT = 5,
    TRIPLE_STRAIGHT = 6,
    BUTTERFLY = 7,
    BOMB = 8,
    JOKER_BOMB = 9,
};

struct Move {
    MoveType type = MoveType::PASS;
    uint8_t rank = 0;    // rank index [0..14] or sequence start index [0..14-k]
    uint8_t length = 0;  // k or total card count per rules.md section 2.1
    uint8_t pad = 0;

    constexpr bool is_pass() const noexcept { return type == MoveType::PASS; }
    constexpr bool operator==(const Move& o) const noexcept {
        return type == o.type && rank == o.rank && length == o.length;
    }
    constexpr bool operator!=(const Move& o) const noexcept { return !(*this == o); }
};

inline constexpr int move_card_count(const Move& m) noexcept {
    switch (m.type) {
        case MoveType::SINGLE: return 1;
        case MoveType::PAIR: return 2;
        case MoveType::TRIPLE: return 3;
        case MoveType::TRIPLE_PAIR: return 5;
        case MoveType::PAIR_STRAIGHT: return 2 * static_cast<int>(m.length);
        case MoveType::TRIPLE_STRAIGHT: return 3 * static_cast<int>(m.length);
        case MoveType::BUTTERFLY: return 5 * static_cast<int>(m.length);
        case MoveType::BOMB: return static_cast<int>(m.length);
        case MoveType::JOKER_BOMB: return 4;
        default: return 0;
    }
}

struct alignas(4) Action {
    CardCount phys{};    // 15 bytes: physical cards consumed
    uint8_t total = 0;   // cached total physical card count
    Move logic{};        // 4 bytes: declared logical move

    constexpr bool operator==(const Action& o) const noexcept {
        return phys == o.phys && logic == o.logic;
    }
    constexpr bool operator!=(const Action& o) const noexcept { return !(*this == o); }
};

static_assert(sizeof(Move) == 4, "Move must be 4 bytes");
static_assert(sizeof(Action) == 20, "Action must be 20 bytes");

inline constexpr int natural_count(const CardCount& c) noexcept {
    int sum = 0;
    for (int r = 0; r < NUM_NATURAL_RANKS; ++r) {
        sum += c[r];
    }
    return sum;
}

inline constexpr int wild_count(const CardCount& c) noexcept {
    return static_cast<int>(c[RANK_SJ]) + static_cast<int>(c[RANK_BJ]);
}

inline constexpr int total_cards(const CardCount& c) noexcept {
    return natural_count(c) + wild_count(c);
}

inline constexpr bool contains_cards(const CardCount& hand, const CardCount& sub) noexcept {
    for (int r = 0; r < NUM_RANKS; ++r) {
        if (sub[r] > hand[r]) return false;
    }
    return true;
}

// Bijective 52-bit key for natural card counts c[0..12] (each in 0..8 -> 4 bits)
inline constexpr uint64_t pack_natural_key(const CardCount& c) noexcept {
    uint64_t key = 0;
    for (int r = 0; r < NUM_NATURAL_RANKS; ++r) {
        key |= (static_cast<uint64_t>(c[r]) << (r * 4));
    }
    return key;
}

// Bijective 56-bit key for full physical card vector c[0..14]
inline constexpr uint64_t pack_phys_key(const CardCount& c) noexcept {
    uint64_t key = pack_natural_key(c);
    key |= (static_cast<uint64_t>(c[RANK_SJ]) << 52);
    key |= (static_cast<uint64_t>(c[RANK_BJ]) << 54);
    return key;
}

// Partial order comparison: does m_new beat m_last? (rules.md section 2.2)
// Assumes m_last is not PASS (if m_last is PASS, any non-PASS m_new beats it).
inline constexpr bool beats(const Move& m_new, const Move& m_last) noexcept {
    if (m_new.type == MoveType::PASS) {
        return false;
    }
    if (m_last.type == MoveType::PASS) {
        return true;
    }
    if (m_new.type == MoveType::JOKER_BOMB) {
        return m_last.type != MoveType::JOKER_BOMB;
    }
    if (m_last.type == MoveType::JOKER_BOMB) {
        return false;
    }
    if (m_new.type == MoveType::BOMB) {
        if (m_last.type != MoveType::BOMB) {
            return true;
        }
        if (m_new.length != m_last.length) {
            return m_new.length > m_last.length;
        }
        return m_new.rank > m_last.rank;
    }
    if (m_last.type == MoveType::BOMB) {
        return false;
    }
    return m_new.type == m_last.type &&
           m_new.length == m_last.length &&
           m_new.rank > m_last.rank;
}

std::string rank_to_string(uint8_t r);
std::string move_type_to_string(MoveType t);
std::string move_to_string(const Move& m);
std::string cards_to_string(const CardCount& c);
std::string action_to_string(const Action& a);

}  // namespace fiend
