#include "fiend/types.hpp"

#include <sstream>

namespace fiend {

std::string rank_to_string(uint8_t r) {
    static constexpr const char* NAMES[NUM_RANKS] = {
        "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "SJ", "BJ"
    };
    if (r < NUM_RANKS) {
        return NAMES[r];
    }
    return "?";
}

std::string move_type_to_string(MoveType t) {
    switch (t) {
        case MoveType::PASS: return "PASS";
        case MoveType::SINGLE: return "SINGLE";
        case MoveType::PAIR: return "PAIR";
        case MoveType::TRIPLE: return "TRIPLE";
        case MoveType::TRIPLE_PAIR: return "TRIPLE_PAIR";
        case MoveType::PAIR_STRAIGHT: return "PAIR_STRAIGHT";
        case MoveType::TRIPLE_STRAIGHT: return "TRIPLE_STRAIGHT";
        case MoveType::BUTTERFLY: return "BUTTERFLY";
        case MoveType::BOMB: return "BOMB";
        case MoveType::JOKER_BOMB: return "JOKER_BOMB";
    }
    return "UNKNOWN";
}

std::string move_to_string(const Move& m) {
    std::ostringstream oss;
    oss << move_type_to_string(m.type);
    if (m.type == MoveType::PASS || m.type == MoveType::JOKER_BOMB) {
        return oss.str();
    }
    oss << "(rank=" << static_cast<int>(m.rank)
        << ",len=" << static_cast<int>(m.length) << ")";
    return oss.str();
}

std::string cards_to_string(const CardCount& c) {
    std::ostringstream oss;
    oss << "[";
    bool first = true;
    for (int r = 0; r < NUM_RANKS; ++r) {
        if (c[r] > 0) {
            if (!first) oss << " ";
            first = false;
            oss << rank_to_string(static_cast<uint8_t>(r)) << ":" << static_cast<int>(c[r]);
        }
    }
    oss << "]";
    return oss.str();
}

std::string action_to_string(const Action& a) {
    return cards_to_string(a.phys) + " -> " + move_to_string(a.logic);
}

}  // namespace fiend
