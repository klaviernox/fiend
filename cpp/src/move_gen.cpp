#include "fiend/move_gen.hpp"

#include <algorithm>
#include <array>

namespace fiend {

namespace {

inline void emit_wild_splits(
    CardCount& phys,
    int total_cnt,
    int w,
    int h_sj,
    int h_bj,
    const Move& logic,
    std::vector<Action>& out) {
    const int sj_min = std::max(0, w - h_bj);
    const int sj_max = std::min(w, h_sj);
    for (int sj = sj_min; sj <= sj_max; ++sj) {
        phys[RANK_SJ] = static_cast<uint8_t>(sj);
        phys[RANK_BJ] = static_cast<uint8_t>(w - sj);
        out.push_back(Action{phys, static_cast<uint8_t>(total_cnt), logic});
    }
    phys[RANK_SJ] = 0;
    phys[RANK_BJ] = 0;
}

// Enumerate all physical natural subsets c_phys[0..12] <= u[0..12]
// where sum(u[r] - c_phys[r]) = e in [0, e_max] (e_max <= 4).
// Calls `callback(phys, nat_key, w)` for each valid combination.
template <typename Callback>
inline void enumerate_substitutions(
    const CardCount& u,
    const uint8_t* active_ranks,
    int num_active,
    int d_min,
    int e_max,
    Callback&& callback) {
    CardCount phys = u;
    const uint64_t base_key = pack_natural_key(u);

    // e = 0
    callback(phys, base_key, d_min);
    if (e_max <= 0) return;

    // e = 1
    for (int a = 0; a < num_active; ++a) {
        const uint8_t ra = active_ranks[a];
        --phys[ra];
        const uint64_t ka = base_key - (1ULL << (ra * 4));
        callback(phys, ka, d_min + 1);

        if (e_max >= 2) {
            // e = 2
            for (int b = a; b < num_active; ++b) {
                const uint8_t rb = active_ranks[b];
                if (phys[rb] == 0) continue;
                --phys[rb];
                const uint64_t kb = ka - (1ULL << (rb * 4));
                callback(phys, kb, d_min + 2);

                if (e_max >= 3) {
                    // e = 3
                    for (int c = b; c < num_active; ++c) {
                        const uint8_t rc = active_ranks[c];
                        if (phys[rc] == 0) continue;
                        --phys[rc];
                        const uint64_t kc = kb - (1ULL << (rc * 4));
                        callback(phys, kc, d_min + 3);

                        if (e_max >= 4) {
                            // e = 4
                            for (int d = c; d < num_active; ++d) {
                                const uint8_t rd = active_ranks[d];
                                if (phys[rd] == 0) continue;
                                --phys[rd];
                                const uint64_t kd = kc - (1ULL << (rd * 4));
                                callback(phys, kd, d_min + 4);
                                ++phys[rd];
                            }
                        }
                        ++phys[rc];
                    }
                }
                ++phys[rb];
            }
        }
        ++phys[ra];
    }
}

inline bool matches_single_target(
    const CardCount& phys,
    const std::array<uint8_t, NUM_NATURAL_RANKS>& target,
    int w) noexcept {
    int diff = 0;
    for (int r = 0; r < NUM_NATURAL_RANKS; ++r) {
        if (phys[r] > target[r]) return false;
        diff += static_cast<int>(target[r]) - static_cast<int>(phys[r]);
    }
    return diff == w;
}

}  // namespace

void generate_legal_actions(
    const CardCount& hand,
    const Move& last_move,
    std::vector<Action>& out,
    MoveGenScratch& scratch,
    int max_voluntary_wild) {
    out.clear();

    const int max_vol = std::clamp(max_voluntary_wild, 0, 4);
    const bool free_play = last_move.is_pass();
    const int h_sj = hand[RANK_SJ];
    const int h_bj = hand[RANK_BJ];
    const int W = h_sj + h_bj;
    const int nat_total = natural_count(hand);
    const int hand_total = nat_total + W;

    // 1. PASS (only allowed in follow state)
    if (!free_play) {
        out.push_back(Action{CardCount{}, 0, Move{MoveType::PASS, 0, 0, 0}});
    }

    // Nothing beats JOKER_BOMB
    if (last_move.type == MoveType::JOKER_BOMB) {
        return;
    }

    // 2. Pure-Joker moves (n(c_phys) == 0): only 5 legal forms, e = 0
    if (h_sj >= 1) {
        const Move m{MoveType::SINGLE, RANK_SJ, 1, 0};
        if (free_play || beats(m, last_move)) {
            CardCount p{};
            p[RANK_SJ] = 1;
            out.push_back(Action{p, 1, m});
        }
    }
    if (h_bj >= 1) {
        const Move m{MoveType::SINGLE, RANK_BJ, 1, 0};
        if (free_play || beats(m, last_move)) {
            CardCount p{};
            p[RANK_BJ] = 1;
            out.push_back(Action{p, 1, m});
        }
    }
    if (h_sj >= 2) {
        const Move m{MoveType::PAIR, RANK_SJ, 2, 0};
        if (free_play || beats(m, last_move)) {
            CardCount p{};
            p[RANK_SJ] = 2;
            out.push_back(Action{p, 2, m});
        }
    }
    if (h_bj >= 2) {
        const Move m{MoveType::PAIR, RANK_BJ, 2, 0};
        if (free_play || beats(m, last_move)) {
            CardCount p{};
            p[RANK_BJ] = 2;
            out.push_back(Action{p, 2, m});
        }
    }
    if (h_sj == 2 && h_bj == 2) {
        const Move m{MoveType::JOKER_BOMB, 0, 4, 0};
        if (free_play || beats(m, last_move)) {
            CardCount p{};
            p[RANK_SJ] = 2;
            p[RANK_BJ] = 2;
            out.push_back(Action{p, 4, m});
        }
    }

    // All remaining moves require at least 1 natural card
    if (nat_total == 0) {
        return;
    }

    // 3. BOMB (length m in [4, 12], rank r in [0, 12])
    {
        CardCount phys{};
        for (int r = 0; r < NUM_NATURAL_RANKS; ++r) {
            const int hr = hand[r];
            if (hr == 0) continue;
            const int m_max = std::min(12, hr + W);
            if (m_max < 4) continue;

            int m_min = 4;
            if (!free_play && last_move.type == MoveType::BOMB) {
                m_min = (r > last_move.rank) ? static_cast<int>(last_move.length)
                                             : static_cast<int>(last_move.length) + 1;
                if (m_min < 4) m_min = 4;
            }
            for (int m = m_min; m <= m_max; ++m) {
                const int d_min = std::max(0, m - hr);
                const int w_max = std::min({W, m - 1, d_min + max_vol});
                const int c_min = std::max(1, m - w_max);
                const int c_max = std::min(hr, m);
                for (int c = c_min; c <= c_max; ++c) {
                    const int w = m - c;
                    const uint8_t e = static_cast<uint8_t>(w - d_min);
                    const Move logic{MoveType::BOMB, static_cast<uint8_t>(r), static_cast<uint8_t>(m), e};
                    phys[r] = static_cast<uint8_t>(c);
                    emit_wild_splits(phys, m, w, h_sj, h_bj, logic, out);
                }
                phys[r] = 0;
            }
        }
    }

    // If last_move is a BOMB, only bigger bombs or JOKER_BOMB can beat it
    if (!free_play && last_move.type == MoveType::BOMB) {
        return;
    }

    // 4. SINGLE (natural, rank in [0, 12], e = 0)
    if (free_play || last_move.type == MoveType::SINGLE) {
        const int r_start = free_play ? 0 : static_cast<int>(last_move.rank) + 1;
        CardCount phys{};
        for (int r = r_start; r < NUM_NATURAL_RANKS; ++r) {
            if (hand[r] >= 1) {
                phys[r] = 1;
                out.push_back(Action{
                    phys, 1, Move{MoveType::SINGLE, static_cast<uint8_t>(r), 1, 0}
                });
                phys[r] = 0;
            }
        }
    }

    // 5. PAIR (natural, rank in [0, 12])
    if (free_play || last_move.type == MoveType::PAIR) {
        const int r_start = free_play ? 0 : static_cast<int>(last_move.rank) + 1;
        CardCount phys{};
        for (int r = r_start; r < NUM_NATURAL_RANKS; ++r) {
            const int hr = hand[r];
            if (hr == 0 || hr + W < 2) continue;
            const int d_min = std::max(0, 2 - hr);
            const int w_max = std::min({W, 1, d_min + max_vol});
            const int c_min = std::max(1, 2 - w_max);
            const int c_max = std::min(hr, 2);
            for (int c = c_min; c <= c_max; ++c) {
                const int w = 2 - c;
                const uint8_t e = static_cast<uint8_t>(w - d_min);
                const Move logic{MoveType::PAIR, static_cast<uint8_t>(r), 2, e};
                phys[r] = static_cast<uint8_t>(c);
                emit_wild_splits(phys, 2, w, h_sj, h_bj, logic, out);
            }
            phys[r] = 0;
        }
    }

    // 6. TRIPLE (natural, rank in [0, 12])
    if (free_play || last_move.type == MoveType::TRIPLE) {
        const int r_start = free_play ? 0 : static_cast<int>(last_move.rank) + 1;
        CardCount phys{};
        for (int r = r_start; r < NUM_NATURAL_RANKS; ++r) {
            const int hr = hand[r];
            if (hr == 0 || hr + W < 3) continue;
            const int d_min = std::max(0, 3 - hr);
            const int w_max = std::min({W, 2, d_min + max_vol});
            const int c_min = std::max(1, 3 - w_max);
            const int c_max = std::min(hr, 3);
            for (int c = c_min; c <= c_max; ++c) {
                const int w = 3 - c;
                const uint8_t e = static_cast<uint8_t>(w - d_min);
                const Move logic{MoveType::TRIPLE, static_cast<uint8_t>(r), 3, e};
                phys[r] = static_cast<uint8_t>(c);
                emit_wild_splits(phys, 3, w, h_sj, h_bj, logic, out);
            }
            phys[r] = 0;
        }
    }

    // 7. TRIPLE_PAIR (3*r1 + 2*r2, r1 != r2, length = 5)
    // Analytically deduplicated across all 12 r2 != r1 without any hash table.
    // Logic-level d_min(r1) = max(0, 3 - hand[r1]) + max(0, 2 - min(2, max_{r2!=r1} hand[r2])).
    if ((free_play || last_move.type == MoveType::TRIPLE_PAIR) && hand_total >= 5) {
        int top1_cnt = 0, top1_rank = -1, top2_cnt = 0;
        for (int r = 0; r < NUM_NATURAL_RANKS; ++r) {
            const int hr = hand[r];
            if (hr > top1_cnt) {
                top2_cnt = top1_cnt;
                top1_cnt = hr;
                top1_rank = r;
            } else if (hr > top2_cnt) {
                top2_cnt = hr;
            }
        }

        const int r1_start = free_play ? 0 : static_cast<int>(last_move.rank) + 1;
        CardCount phys{};
        for (int r1 = r1_start; r1 < NUM_NATURAL_RANKS; ++r1) {
            const int h1 = hand[r1];
            const int best_r2_cnt = (r1 == top1_rank) ? top2_cnt : top1_cnt;
            const int d_min_logic = std::max(0, 3 - h1) + std::max(0, 2 - std::min(2, best_r2_cnt));
            if (d_min_logic > W) continue;

            const int w_max = std::min({W, 4, d_min_logic + max_vol});
            const int max_c1 = std::min(3, h1);

            // Case A: 0 natural cards on any r2 != r1 (pure r1 + wildcards; w >= 2)
            if (h1 >= 1 && w_max >= 2) {
                const int c1_min = std::max(1, 5 - w_max);
                for (int c1 = c1_min; c1 <= max_c1; ++c1) {
                    const int w = 5 - c1;
                    const uint8_t e = static_cast<uint8_t>(w - d_min_logic);
                    const Move logic{MoveType::TRIPLE_PAIR, static_cast<uint8_t>(r1), 5, e};
                    phys[r1] = static_cast<uint8_t>(c1);
                    emit_wild_splits(phys, 5, w, h_sj, h_bj, logic, out);
                }
                phys[r1] = 0;
            }

            // Case B: specific r2 != r1 with c2 >= 1 natural cards
            for (int r2 = 0; r2 < NUM_NATURAL_RANKS; ++r2) {
                if (r2 == r1) continue;
                const int h2 = hand[r2];
                if (h2 == 0) continue;
                const int max_c2 = std::min(2, h2);
                if (max_c1 + max_c2 + w_max < 5) continue;

                for (int c2 = 1; c2 <= max_c2; ++c2) {
                    phys[r2] = static_cast<uint8_t>(c2);
                    const int c1_lo = std::max(0, 5 - c2 - w_max);
                    for (int c1 = c1_lo; c1 <= max_c1; ++c1) {
                        const int w = 5 - c1 - c2;
                        const uint8_t e = static_cast<uint8_t>(w - d_min_logic);
                        const Move logic{MoveType::TRIPLE_PAIR, static_cast<uint8_t>(r1), 5, e};
                        phys[r1] = static_cast<uint8_t>(c1);
                        emit_wild_splits(phys, 5, w, h_sj, h_bj, logic, out);
                    }
                    phys[r1] = 0;
                }
                phys[r2] = 0;
            }
        }
    }

    // 8. PAIR_STRAIGHT (k in [3, 13], s in [0, 14-k])
    if (free_play || last_move.type == MoveType::PAIR_STRAIGHT) {
        const int k_min = free_play ? 3 : static_cast<int>(last_move.length);
        const int k_max = std::min(free_play ? 13 : static_cast<int>(last_move.length), hand_total / 2);
        for (int k = k_min; k <= k_max; ++k) {
            const int N = 2 * k;
            const int s_min = free_play ? 0 : static_cast<int>(last_move.rank) + 1;
            const int s_max = SEQ_LEN - k;
            for (int s = s_min; s <= s_max; ++s) {
                CardCount u{};
                uint8_t active_ranks[13];
                int num_active = 0;
                int U = 0;
                for (int i = 0; i < k; ++i) {
                    const uint8_t r = SEQ_TO_RANK[s + i];
                    const uint8_t ur = std::min<uint8_t>(hand[r], 2);
                    if (ur > 0) {
                        u[r] = ur;
                        active_ranks[num_active++] = r;
                        U += ur;
                    }
                }
                const int d_min = N - U;
                if (d_min > W || U == 0) continue;
                const int e_max = std::min({W, N - 1, d_min + max_vol}) - d_min;
                enumerate_substitutions(u, active_ranks, num_active, d_min, e_max,
                    [&](CardCount& phys, uint64_t, int w) {
                        const uint8_t e = static_cast<uint8_t>(w - d_min);
                        const Move logic{MoveType::PAIR_STRAIGHT, static_cast<uint8_t>(s), static_cast<uint8_t>(k), e};
                        emit_wild_splits(phys, N, w, h_sj, h_bj, logic, out);
                    });
            }
        }
    }

    // 9. TRIPLE_STRAIGHT (k in [2, 13], s in [0, 14-k])
    if (free_play || last_move.type == MoveType::TRIPLE_STRAIGHT) {
        const int k_min = free_play ? 2 : static_cast<int>(last_move.length);
        const int k_max = std::min(free_play ? 13 : static_cast<int>(last_move.length), hand_total / 3);
        for (int k = k_min; k <= k_max; ++k) {
            const int N = 3 * k;
            const int s_min = free_play ? 0 : static_cast<int>(last_move.rank) + 1;
            const int s_max = SEQ_LEN - k;
            for (int s = s_min; s <= s_max; ++s) {
                CardCount u{};
                uint8_t active_ranks[13];
                int num_active = 0;
                int U = 0;
                for (int i = 0; i < k; ++i) {
                    const uint8_t r = SEQ_TO_RANK[s + i];
                    const uint8_t ur = std::min<uint8_t>(hand[r], 3);
                    if (ur > 0) {
                        u[r] = ur;
                        active_ranks[num_active++] = r;
                        U += ur;
                    }
                }
                const int d_min = N - U;
                if (d_min > W || U == 0) continue;
                const int e_max = std::min({W, N - 1, d_min + max_vol}) - d_min;
                enumerate_substitutions(u, active_ranks, num_active, d_min, e_max,
                    [&](CardCount& phys, uint64_t, int w) {
                        const uint8_t e = static_cast<uint8_t>(w - d_min);
                        const Move logic{MoveType::TRIPLE_STRAIGHT, static_cast<uint8_t>(s), static_cast<uint8_t>(k), e};
                        emit_wild_splits(phys, N, w, h_sj, h_bj, logic, out);
                    });
            }
        }
    }

    // 10. BUTTERFLY (k in [2, 6], s_body in [0, 14-k], s_wing in [0, 14-k], overlap allowed)
    if (free_play || last_move.type == MoveType::BUTTERFLY) {
        const int k_min = free_play ? 2 : static_cast<int>(last_move.length);
        const int k_max = std::min(free_play ? 6 : static_cast<int>(last_move.length), hand_total / 5);
        for (int k = k_min; k <= k_max; ++k) {
            const int N = 5 * k;
            const int s_min = free_play ? 0 : static_cast<int>(last_move.rank) + 1;
            const int s_max = SEQ_LEN - k;

            // Precompute wing feasibility lower bound: wing alone deficit <= W
            bool wing_possible[SEQ_LEN]{};
            for (int sw = 0; sw <= s_max; ++sw) {
                int d_wing = 0;
                for (int i = 0; i < k; ++i) {
                    const uint8_t r = SEQ_TO_RANK[sw + i];
                    if (hand[r] < 2) d_wing += (2 - hand[r]);
                }
                wing_possible[sw] = (d_wing <= W);
            }

            for (int sb = s_min; sb <= s_max; ++sb) {
                int d_body = 0;
                std::array<uint8_t, NUM_NATURAL_RANKS> body_target{};
                for (int i = 0; i < k; ++i) {
                    const uint8_t r = SEQ_TO_RANK[sb + i];
                    body_target[r] = 3;
                    if (hand[r] < 3) d_body += (3 - hand[r]);
                }
                if (d_body > W) continue;

                // Pass 1: find logic-level minimum wildcard deficit across all wings sw
                int wing_dmin[SEQ_LEN];
                int d_min_logic = 99;
                for (int sw = 0; sw <= s_max; ++sw) {
                    if (!wing_possible[sw]) {
                        wing_dmin[sw] = 99;
                        continue;
                    }
                    std::array<uint8_t, NUM_NATURAL_RANKS> target = body_target;
                    for (int i = 0; i < k; ++i) {
                        const uint8_t r = SEQ_TO_RANK[sw + i];
                        target[r] = static_cast<uint8_t>(target[r] + 2);
                    }
                    int U = 0;
                    for (int r = 0; r < NUM_NATURAL_RANKS; ++r) {
                        if (target[r] > 0) U += std::min(hand[r], target[r]);
                    }
                    const int d = (U > 0) ? (N - U) : 99;
                    wing_dmin[sw] = d;
                    if (d < d_min_logic) d_min_logic = d;
                }
                if (d_min_logic > W) continue;

                const int w_max = std::min({W, N - 1, d_min_logic + max_vol});
                if (w_max > 0) {
                    scratch.clear_set();
                }

                // Pass 2: enumerate valid wings with d_min <= w_max
                for (int sw = 0; sw <= s_max; ++sw) {
                    if (wing_dmin[sw] > w_max) continue;

                    std::array<uint8_t, NUM_NATURAL_RANKS> target = body_target;
                    for (int i = 0; i < k; ++i) {
                        const uint8_t r = SEQ_TO_RANK[sw + i];
                        target[r] = static_cast<uint8_t>(target[r] + 2);
                    }

                    CardCount u{};
                    uint8_t active_ranks[13];
                    int num_active = 0;
                    for (int r = 0; r < NUM_NATURAL_RANKS; ++r) {
                        if (target[r] == 0) continue;
                        const uint8_t ur = std::min(hand[r], target[r]);
                        if (ur > 0) {
                            u[r] = ur;
                            active_ranks[num_active++] = static_cast<uint8_t>(r);
                        }
                    }

                    if (w_max == 0) {
                        const Move logic{MoveType::BUTTERFLY, static_cast<uint8_t>(sb), static_cast<uint8_t>(k), 0};
                        out.push_back(Action{u, static_cast<uint8_t>(N), logic});
                    } else {
                        const int e_max_local = w_max - wing_dmin[sw];
                        enumerate_substitutions(u, active_ranks, num_active, wing_dmin[sw], e_max_local,
                            [&](CardCount& phys, uint64_t nat_key, int w) {
                                if (scratch.insert_key(nat_key)) {
                                    const uint8_t e = static_cast<uint8_t>(w - d_min_logic);
                                    const Move logic{MoveType::BUTTERFLY, static_cast<uint8_t>(sb), static_cast<uint8_t>(k), e};
                                    emit_wild_splits(phys, N, w, h_sj, h_bj, logic, out);
                                }
                            });
                    }
                }
            }
        }
    }
}

void generate_legal_actions(
    const CardCount& hand,
    const Move& last_move,
    std::vector<Action>& out,
    int max_voluntary_wild) {
    thread_local MoveGenScratch scratch;
    generate_legal_actions(hand, last_move, out, scratch, max_voluntary_wild);
}

bool is_legal_action(
    const CardCount& hand,
    const Move& last_move,
    const Action& action) {
    // 1. Hand containment & total count consistency
    if (!contains_cards(hand, action.phys)) return false;
    const int n = natural_count(action.phys);
    const int w = wild_count(action.phys);
    if (action.total != n + w) return false;

    const Move& m = action.logic;

    // PASS
    if (m.type == MoveType::PASS) {
        return !last_move.is_pass() && n == 0 && w == 0 && m.rank == 0 && m.length == 0;
    }

    // Must beat last_move if in follow state
    if (!last_move.is_pass() && !beats(m, last_move)) {
        return false;
    }

    // 2. Pure-joker rule (n == 0)
    if (n == 0) {
        const uint8_t sj = action.phys[RANK_SJ];
        const uint8_t bj = action.phys[RANK_BJ];
        if (m.type == MoveType::SINGLE && m.length == 1) {
            return (m.rank == RANK_SJ && sj == 1 && bj == 0) ||
                   (m.rank == RANK_BJ && sj == 0 && bj == 1);
        }
        if (m.type == MoveType::PAIR && m.length == 2) {
            return (m.rank == RANK_SJ && sj == 2 && bj == 0) ||
                   (m.rank == RANK_BJ && sj == 0 && bj == 2);
        }
        if (m.type == MoveType::JOKER_BOMB && m.length == 4 && m.rank == 0) {
            return sj == 2 && bj == 2;
        }
        return false;
    }

    // 3. Natural-containing moves (n >= 1): pure-joker logical types forbidden
    std::array<uint8_t, NUM_NATURAL_RANKS> target{};
    switch (m.type) {
        case MoveType::SINGLE:
            if (m.length != 1 || m.rank >= NUM_NATURAL_RANKS) return false;
            target[m.rank] = 1;
            return matches_single_target(action.phys, target, w);

        case MoveType::PAIR:
            if (m.length != 2 || m.rank >= NUM_NATURAL_RANKS) return false;
            target[m.rank] = 2;
            return matches_single_target(action.phys, target, w);

        case MoveType::TRIPLE:
            if (m.length != 3 || m.rank >= NUM_NATURAL_RANKS) return false;
            target[m.rank] = 3;
            return matches_single_target(action.phys, target, w);

        case MoveType::BOMB:
            if (m.length < 4 || m.length > 12 || m.rank >= NUM_NATURAL_RANKS) return false;
            target[m.rank] = m.length;
            return matches_single_target(action.phys, target, w);

        case MoveType::TRIPLE_PAIR:
            if (m.length != 5 || m.rank >= NUM_NATURAL_RANKS) return false;
            for (int r2 = 0; r2 < NUM_NATURAL_RANKS; ++r2) {
                if (r2 == m.rank) continue;
                target.fill(0);
                target[m.rank] = 3;
                target[r2] = 2;
                if (matches_single_target(action.phys, target, w)) return true;
            }
            return false;

        case MoveType::PAIR_STRAIGHT:
            if (m.length < 3 || m.length > 13 || m.rank + m.length > SEQ_LEN) return false;
            for (int i = 0; i < m.length; ++i) {
                target[SEQ_TO_RANK[m.rank + i]] = 2;
            }
            return matches_single_target(action.phys, target, w);

        case MoveType::TRIPLE_STRAIGHT:
            if (m.length < 2 || m.length > 13 || m.rank + m.length > SEQ_LEN) return false;
            for (int i = 0; i < m.length; ++i) {
                target[SEQ_TO_RANK[m.rank + i]] = 3;
            }
            return matches_single_target(action.phys, target, w);

        case MoveType::BUTTERFLY:
            if (m.length < 2 || m.length > 6 || m.rank + m.length > SEQ_LEN) return false;
            for (int sw = 0; sw <= SEQ_LEN - m.length; ++sw) {
                target.fill(0);
                for (int i = 0; i < m.length; ++i) {
                    target[SEQ_TO_RANK[m.rank + i]] = static_cast<uint8_t>(target[SEQ_TO_RANK[m.rank + i]] + 3);
                }
                for (int i = 0; i < m.length; ++i) {
                    target[SEQ_TO_RANK[sw + i]] = static_cast<uint8_t>(target[SEQ_TO_RANK[sw + i]] + 2);
                }
                if (matches_single_target(action.phys, target, w)) return true;
            }
            return false;

        case MoveType::PASS:
        case MoveType::JOKER_BOMB:
            return false;
    }
    return false;
}

}  // namespace fiend
