#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "fiend/game_state.hpp"
#include "fiend/move_gen.hpp"
#include "fiend/types.hpp"

using namespace fiend;

namespace {

#define ASSERT_TRUE(cond, msg)                                                       \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::ostringstream _oss;                                                 \
            _oss << "ASSERTION FAILED at line " << __LINE__ << ": " << (msg);        \
            throw std::runtime_error(_oss.str());                                    \
        }                                                                            \
    } while (0)

struct ActionKey {
    uint64_t phys_key;
    uint32_t logic_key;
    bool operator==(const ActionKey& o) const = default;
    bool operator<(const ActionKey& o) const {
        if (phys_key != o.phys_key) return phys_key < o.phys_key;
        return logic_key < o.logic_key;
    }
};

struct ActionKeyHash {
    size_t operator()(const ActionKey& k) const noexcept {
        uint64_t x = k.phys_key ^ (static_cast<uint64_t>(k.logic_key) * 0x9e3779b97f4a7c15ULL);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        return static_cast<size_t>(x);
    }
};

ActionKey make_key(const Action& a) {
    uint32_t lk = (static_cast<uint32_t>(a.logic.type) << 16) |
                  (static_cast<uint32_t>(a.logic.rank) << 8) |
                  static_cast<uint32_t>(a.logic.length);
    return ActionKey{pack_phys_key(a.phys), lk};
}

void verify_no_duplicates_and_all_legal(
    const CardCount& hand,
    const Move& last_move,
    const std::vector<Action>& actions) {
    std::unordered_set<ActionKey, ActionKeyHash> seen;
    seen.reserve(actions.size() * 2 + 16);
    for (const auto& a : actions) {
        ASSERT_TRUE(is_legal_action(hand, last_move, a),
                    "Generated illegal action: " + action_to_string(a) +
                    " for hand=" + cards_to_string(hand) +
                    " last=" + move_to_string(last_move));
        auto k = make_key(a);
        ASSERT_TRUE(seen.insert(k).second,
                    "Duplicate action generated: " + action_to_string(a));
    }
}

bool contains_action(const std::vector<Action>& actions, const Action& target) {
    return std::find(actions.begin(), actions.end(), target) != actions.end();
}

bool contains_logic(const std::vector<Action>& actions, const Move& logic) {
    for (const auto& a : actions) {
        if (a.logic == logic) return true;
    }
    return false;
}

int count_logic(const std::vector<Action>& actions, const Move& logic) {
    int cnt = 0;
    for (const auto& a : actions) {
        if (a.logic == logic) ++cnt;
    }
    return cnt;
}

// =========================================================================
// 8 Sanity Checks from rules.md section 5
// =========================================================================
void run_sanity_checks() {
    std::cout << "[1/4] Running 8 Sanity Checks (rules.md section 5)..." << std::endl;
    MoveGenScratch scratch;
    std::vector<Action> acts;
    const Move FREE{};

    // Case 1: Pure Joker restriction
    {
        CardCount hand{};
        hand[RANK_SJ] = 1;
        hand[RANK_BJ] = 1;
        generate_legal_actions(hand, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand, FREE, acts);
        ASSERT_TRUE(acts.size() == 2, "Case 1: [SJ:1, BJ:1] should have exactly 2 actions");
        ASSERT_TRUE(contains_logic(acts, Move{MoveType::SINGLE, RANK_SJ, 1, 0}), "Case 1: missing SINGLE(SJ)");
        ASSERT_TRUE(contains_logic(acts, Move{MoveType::SINGLE, RANK_BJ, 1, 0}), "Case 1: missing SINGLE(BJ)");
        for (const auto& a : acts) {
            ASSERT_TRUE(a.logic.type != MoveType::PAIR, "Case 1: PAIR forbidden for SJ+BJ");
        }

        // Extra check: [SJ:2, BJ:1] -> SINGLE(SJ), SINGLE(BJ), PAIR(SJ) only (3 actions)
        hand[RANK_SJ] = 2;
        hand[RANK_BJ] = 1;
        generate_legal_actions(hand, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand, FREE, acts);
        ASSERT_TRUE(acts.size() == 3, "Case 1b: [SJ:2, BJ:1] should have 3 actions");

        // Extra check: [SJ:2, BJ:2] -> 5 pure-joker actions only
        hand[RANK_SJ] = 2;
        hand[RANK_BJ] = 2;
        generate_legal_actions(hand, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand, FREE, acts);
        ASSERT_TRUE(acts.size() == 5, "Case 1c: [SJ:2, BJ:2] should have exactly 5 actions");
        ASSERT_TRUE(contains_logic(acts, Move{MoveType::JOKER_BOMB, 0, 4, 0}), "Case 1c: missing JOKER_BOMB");
    }

    // Case 2: Sequence extremes
    {
        Move aa2233{MoveType::PAIR_STRAIGHT, 0, 3, 0};  // SEQ 0..2 = A,2,3
        Move _223344{MoveType::PAIR_STRAIGHT, 1, 3, 0}; // SEQ 1..3 = 2,3,4
        Move qqkkaa{MoveType::PAIR_STRAIGHT, 11, 3, 0}; // SEQ 11..13 = Q,K,A
        ASSERT_TRUE(beats(_223344, aa2233), "Case 2: 223344 must beat AA2233");
        ASSERT_TRUE(!beats(aa2233, _223344), "Case 2: AA2233 must not beat 223344");

        // Q,K,A pairs -> legal QQKKAA
        CardCount hand_qka{};
        hand_qka[9] = 2;   // Q
        hand_qka[10] = 2;  // K
        hand_qka[11] = 2;  // A
        generate_legal_actions(hand_qka, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand_qka, FREE, acts);
        ASSERT_TRUE(contains_logic(acts, qqkkaa), "Case 2: QQKKAA must be legal");

        // K,A,2 pairs -> NO pair straight (KKAA22 illegal!)
        CardCount hand_ka2{};
        hand_ka2[10] = 2;  // K
        hand_ka2[11] = 2;  // A
        hand_ka2[12] = 2;  // 2
        generate_legal_actions(hand_ka2, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand_ka2, FREE, acts);
        for (const auto& a : acts) {
            ASSERT_TRUE(a.logic.type != MoveType::PAIR_STRAIGHT, "Case 2: KKAA22 must be illegal");
        }

        // All 13 ranks x 2 + 2 extra A (4 A total) -> max PAIR_STRAIGHT length is 13, never 14
        CardCount hand_all{};
        for (int r = 0; r < NUM_NATURAL_RANKS; ++r) hand_all[r] = 2;
        hand_all[11] = 4;  // 4 Aces
        generate_legal_actions(hand_all, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand_all, FREE, acts);
        int max_ps_len = 0;
        for (const auto& a : acts) {
            if (a.logic.type == MoveType::PAIR_STRAIGHT) {
                max_ps_len = std::max<int>(max_ps_len, a.logic.length);
            }
        }
        ASSERT_TRUE(max_ps_len == 13, "Case 2: max PAIR_STRAIGHT length must be 13, not 14");
        Action bad14{};
        bad14.logic = Move{MoveType::PAIR_STRAIGHT, 0, 14, 0};
        ASSERT_TRUE(!is_legal_action(hand_all, FREE, bad14), "Case 2: 14-pair-straight must be rejected");
    }

    // Case 3: Butterfly overlaps (half, full, and forbidden scattered pairs)
    {
        // Half-overlap: 333 44444 55 -> BUTTERFLY(s_body=2, k=2) (3,4 body; 4,5 wing)
        CardCount hand_half{};
        hand_half[0] = 3; // 3
        hand_half[1] = 5; // 4
        hand_half[2] = 2; // 5
        generate_legal_actions(hand_half, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand_half, FREE, acts);
        ASSERT_TRUE(contains_action(acts, Action{hand_half, 10, Move{MoveType::BUTTERFLY, 2, 2, 0}}),
                    "Case 3a: half-overlap butterfly missing");

        // Full-overlap: 33333 44444 -> BUTTERFLY(s_body=2, k=2) (3,4 body; 3,4 wing)
        CardCount hand_full{};
        hand_full[0] = 5; // 3
        hand_full[1] = 5; // 4
        generate_legal_actions(hand_full, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand_full, FREE, acts);
        ASSERT_TRUE(contains_action(acts, Action{hand_full, 10, Move{MoveType::BUTTERFLY, 2, 2, 0}}),
                    "Case 3b: full-overlap butterfly missing");

        // Scattered pairs: 333 444 77 99 (no wildcards) -> NO butterfly
        CardCount hand_scatter{};
        hand_scatter[0] = 3; // 3
        hand_scatter[1] = 3; // 4
        hand_scatter[4] = 2; // 7
        hand_scatter[6] = 2; // 9
        generate_legal_actions(hand_scatter, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand_scatter, FREE, acts);
        for (const auto& a : acts) {
            ASSERT_TRUE(a.logic.type != MoveType::BUTTERFLY,
                        "Case 3c: scattered pairs must not form BUTTERFLY");
        }
    }

    // Case 4: Super-long bomb (len=12) and JOKER_BOMB
    {
        CardCount hand{};
        hand[2] = 8; // 8 x '5'
        hand[RANK_SJ] = 2;
        hand[RANK_BJ] = 2;
        generate_legal_actions(hand, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand, FREE, acts);
        ASSERT_TRUE(contains_action(acts, Action{hand, 12, Move{MoveType::BOMB, 2, 12, 0}}),
                    "Case 4: BOMB(rank=5, len=12) missing");
        CardCount jb{};
        jb[RANK_SJ] = 2;
        jb[RANK_BJ] = 2;
        ASSERT_TRUE(contains_action(acts, Action{jb, 4, Move{MoveType::JOKER_BOMB, 0, 4, 0}}),
                    "Case 4: JOKER_BOMB missing");
        ASSERT_TRUE(beats(Move{MoveType::JOKER_BOMB, 0, 4, 0}, Move{MoveType::BOMB, 12, 12, 0}),
                    "Case 4: JOKER_BOMB must beat BOMB(2, 12)");
    }

    // Case 5: Soft vs Hard bomb equality
    {
        CardCount hand{};
        hand[2] = 3; // 3 x '5'
        hand[RANK_SJ] = 1;
        Move hard_5_bomb{MoveType::BOMB, 2, 4, 0};
        generate_legal_actions(hand, hard_5_bomb, acts, scratch);
        verify_no_duplicates_and_all_legal(hand, hard_5_bomb, acts);
        ASSERT_TRUE(acts.size() == 1 && acts[0].logic.is_pass(),
                    "Case 5: soft BOMB(5,4) must NOT beat hard BOMB(5,4)");
    }

    // Case 6: Wildcard ambiguity & equivalence deduplication
    {
        // Ambiguity: 33 44 + 2SJ
        CardCount hand_amb{};
        hand_amb[0] = 2; // 3
        hand_amb[1] = 2; // 4
        hand_amb[RANK_SJ] = 2;
        generate_legal_actions(hand_amb, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand_amb, FREE, acts);
        // PAIR_STRAIGHT(334455) => s=2, k=3
        ASSERT_TRUE(contains_action(acts, Action{hand_amb, 6, Move{MoveType::PAIR_STRAIGHT, 2, 3, 0}}),
                    "Case 6a: missing PAIR_STRAIGHT(334455)");
        // PAIR_STRAIGHT(223344) => s=1, k=3
        ASSERT_TRUE(contains_action(acts, Action{hand_amb, 6, Move{MoveType::PAIR_STRAIGHT, 1, 3, 0}}),
                    "Case 6a: missing PAIR_STRAIGHT(223344)");
        // TRIPLE_STRAIGHT(333444) => s=2, k=2
        ASSERT_TRUE(contains_action(acts, Action{hand_amb, 6, Move{MoveType::TRIPLE_STRAIGHT, 2, 2, 0}}),
                    "Case 6a: missing TRIPLE_STRAIGHT(333444)");

        // Equivalence deduplication: 333 + 2SJ as TRIPLE_PAIR(rank=0, len=5) -> exactly 1 action
        CardCount hand_dedup{};
        hand_dedup[0] = 3; // 3
        hand_dedup[RANK_SJ] = 2;
        generate_legal_actions(hand_dedup, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand_dedup, FREE, acts);
        int tp_cnt = count_logic(acts, Move{MoveType::TRIPLE_PAIR, 0, 5, 0});
        ASSERT_TRUE(tp_cnt == 1,
                    "Case 6b: 333+2SJ as TRIPLE_PAIR(3,5) must produce exactly 1 action, got " + std::to_string(tp_cnt));

        // Butterfly deduplication: 333 444 55 + 2SJ as BUTTERFLY(s_body=2, k=2)
        // phys={3:3, 4:3, 5:2, SJ:2} matches both s_wing=3 (4,5) and s_wing=4 (5,6) -> must appear once!
        CardCount hand_bf{};
        hand_bf[0] = 3;
        hand_bf[1] = 3;
        hand_bf[2] = 2;
        hand_bf[RANK_SJ] = 2;
        generate_legal_actions(hand_bf, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand_bf, FREE, acts);
        int exact_bf_cnt = 0;
        for (const auto& a : acts) {
            if (a.phys == hand_bf && a.logic == Move{MoveType::BUTTERFLY, 2, 2, 0}) {
                ++exact_bf_cnt;
            }
        }
        ASSERT_TRUE(exact_bf_cnt == 1, "Case 6c: butterfly multi-wing match must be deduplicated to 1");
    }

    // Case 7: Keeping natural cards & substituting jokers
    {
        CardCount hand{};
        hand[3] = 2; // 6
        hand[4] = 2; // 7
        hand[5] = 2; // 8
        hand[RANK_SJ] = 1;
        hand[RANK_BJ] = 1;
        Move ps_345{MoveType::PAIR_STRAIGHT, 2, 3, 0}; // 334455
        Move ps_678{MoveType::PAIR_STRAIGHT, 5, 3, 0}; // 667788
        generate_legal_actions(hand, ps_345, acts, scratch);
        verify_no_duplicates_and_all_legal(hand, ps_345, acts);

        CardCount p_nat{}; p_nat[3] = 2; p_nat[4] = 2; p_nat[5] = 2;
        CardCount p_sj{};  p_sj[3] = 2;  p_sj[4] = 2;  p_sj[5] = 1; p_sj[RANK_SJ] = 1;
        CardCount p_bj{};  p_bj[3] = 2;  p_bj[4] = 2;  p_bj[5] = 1; p_bj[RANK_BJ] = 1;
        CardCount p_both{}; p_both[3] = 2; p_both[4] = 2; p_both[RANK_SJ] = 1; p_both[RANK_BJ] = 1;
        ASSERT_TRUE(contains_action(acts, Action{p_nat, 6, ps_678}), "Case 7: missing 667788");
        ASSERT_TRUE(contains_action(acts, Action{p_sj, 6, ps_678}), "Case 7: missing 66778+SJ");
        ASSERT_TRUE(contains_action(acts, Action{p_bj, 6, ps_678}), "Case 7: missing 66778+BJ");
        ASSERT_TRUE(contains_action(acts, Action{p_both, 6, ps_678}), "Case 7: missing 6677+SJ+BJ");
    }

    // Case 8: Free play forbids PASS; follow state always includes PASS
    {
        CardCount hand{};
        hand[0] = 1;
        generate_legal_actions(hand, FREE, acts, scratch);
        verify_no_duplicates_and_all_legal(hand, FREE, acts);
        ASSERT_TRUE(!contains_logic(acts, Move{MoveType::PASS, 0, 0, 0}),
                    "Case 8: free play must NOT include PASS");

        Move last_single{MoveType::SINGLE, 5, 1, 0};
        generate_legal_actions(hand, last_single, acts, scratch);
        verify_no_duplicates_and_all_legal(hand, last_single, acts);
        ASSERT_TRUE(contains_logic(acts, Move{MoveType::PASS, 0, 0, 0}),
                    "Case 8: follow state MUST include PASS");
    }

    std::cout << "  -> All 8 Sanity Checks PASSED!" << std::endl;
}

// =========================================================================
// Brute-force Completeness & Soundness Verification on Random Small Hands
// =========================================================================
void run_bruteforce_verification() {
    std::cout << "[2/4] Running Brute-Force Completeness & Soundness Cross-Check..." << std::endl;

    // Precompute list of all possible valid Move descriptors M_logic
    std::vector<Move> all_moves;
    all_moves.push_back(Move{MoveType::PASS, 0, 0, 0});
    for (int r = 0; r < NUM_RANKS; ++r) all_moves.push_back(Move{MoveType::SINGLE, (uint8_t)r, 1, 0});
    for (int r = 0; r < NUM_RANKS; ++r) all_moves.push_back(Move{MoveType::PAIR, (uint8_t)r, 2, 0});
    for (int r = 0; r < NUM_NATURAL_RANKS; ++r) all_moves.push_back(Move{MoveType::TRIPLE, (uint8_t)r, 3, 0});
    for (int r = 0; r < NUM_NATURAL_RANKS; ++r) all_moves.push_back(Move{MoveType::TRIPLE_PAIR, (uint8_t)r, 5, 0});
    for (int k = 3; k <= 13; ++k)
        for (int s = 0; s <= SEQ_LEN - k; ++s)
            all_moves.push_back(Move{MoveType::PAIR_STRAIGHT, (uint8_t)s, (uint8_t)k, 0});
    for (int k = 2; k <= 13; ++k)
        for (int s = 0; s <= SEQ_LEN - k; ++s)
            all_moves.push_back(Move{MoveType::TRIPLE_STRAIGHT, (uint8_t)s, (uint8_t)k, 0});
    for (int k = 2; k <= 6; ++k)
        for (int s = 0; s <= SEQ_LEN - k; ++s)
            all_moves.push_back(Move{MoveType::BUTTERFLY, (uint8_t)s, (uint8_t)k, 0});
    for (int m = 4; m <= 12; ++m)
        for (int r = 0; r < NUM_NATURAL_RANKS; ++r)
            all_moves.push_back(Move{MoveType::BOMB, (uint8_t)r, (uint8_t)m, 0});
    all_moves.push_back(Move{MoveType::JOKER_BOMB, 0, 4, 0});

    Rng rng(0x123456789ABCDEF0ULL);
    MoveGenScratch scratch;
    std::vector<Action> fast_acts;

    constexpr int NUM_TRIALS = 200;
    uint64_t total_verified_actions = 0;

    for (int trial = 0; trial < NUM_TRIALS; ++trial) {
        // Generate small tricky hand with 2..4 distinct natural ranks (counts up to 6) + 0..4 jokers
        // Total subsets = prod(h[r]+1) kept <= 1500 so brute force is fast
        CardCount hand{};
        int num_distinct = 1 + static_cast<int>(rng.next_bound(4));
        int prod = 1;
        for (int i = 0; i < num_distinct; ++i) {
            int r = static_cast<int>(rng.next_bound(NUM_NATURAL_RANKS));
            int add = 1 + static_cast<int>(rng.next_bound(4));
            int new_cnt = std::min<int>(MAX_COUNTS[r], hand[r] + add);
            int next_prod = (prod / (hand[r] + 1)) * (new_cnt + 1);
            if (next_prod <= 400) {
                hand[r] = static_cast<uint8_t>(new_cnt);
                prod = next_prod;
            }
        }
        // Bias toward high joker counts (0..2 SJ, 0..2 BJ)
        hand[RANK_SJ] = static_cast<uint8_t>(rng.next_bound(3));
        hand[RANK_BJ] = static_cast<uint8_t>(rng.next_bound(3));

        // Pick last_move: 50% FREE, 50% random move
        Move last_move{};
        if (trial % 2 == 1) {
            last_move = all_moves[1 + rng.next_bound(static_cast<uint32_t>(all_moves.size() - 1))];
        }

        // Fast generator
        generate_legal_actions(hand, last_move, fast_acts, scratch);
        verify_no_duplicates_and_all_legal(hand, last_move, fast_acts);

        std::set<ActionKey> fast_set;
        for (const auto& a : fast_acts) fast_set.insert(make_key(a));

        // Enumerate ALL subsets c_phys <= hand
        std::vector<int> present_ranks;
        for (int r = 0; r < NUM_RANKS; ++r) {
            if (hand[r] > 0) present_ranks.push_back(r);
        }

        std::set<ActionKey> brute_set;
        CardCount cur{};
        auto dfs = [&](auto&& self, size_t idx) -> void {
            if (idx == present_ranks.size()) {
                uint8_t tot = static_cast<uint8_t>(total_cards(cur));
                for (const auto& mv : all_moves) {
                    Action a{cur, tot, mv};
                    if (is_legal_action(hand, last_move, a)) {
                        brute_set.insert(make_key(a));
                    }
                }
                return;
            }
            int r = present_ranks[idx];
            for (uint8_t c = 0; c <= hand[r]; ++c) {
                cur[r] = c;
                self(self, idx + 1);
            }
            cur[r] = 0;
        };
        dfs(dfs, 0);

        if (fast_set != brute_set) {
            std::ostringstream oss;
            oss << "Brute-force mismatch on trial " << trial
                << " hand=" << cards_to_string(hand)
                << " last=" << move_to_string(last_move)
                << " fast_size=" << fast_set.size()
                << " brute_size=" << brute_set.size();
            throw std::runtime_error(oss.str());
        }
        total_verified_actions += fast_set.size();
    }

    std::cout << "  -> Brute-force cross-check PASSED across " << NUM_TRIALS
              << " tricky wildcard hands (" << total_verified_actions
              << " exact action matches, 0 missing, 0 extra)!" << std::endl;
}

// =========================================================================
// Bidding Phase & Zero-Sum Reward Tests
// =========================================================================
void run_bidding_and_state_tests() {
    std::cout << "[3/4] Running Bidding State Machine & Zero-Sum Tests..." << std::endl;

    // Test forced bid 3 when wild_count >= 2
    {
        GameState st;
        st.reset(42, BiddingMode::STANDARD, 0);
        // Manually check across 200 seeds that whenever wild_count >= 2, legal_bids() == {3}
        int forced_seen = 0;
        for (uint64_t seed = 1; seed <= 200; ++seed) {
            st.reset(seed, BiddingMode::STANDARD, 0);
            ASSERT_TRUE(st.check_card_conservation(), "Conservation failed at reset");
            while (st.phase == Phase::BIDDING) {
                auto lb = st.legal_bids();
                int w = wild_count(st.hands[st.current_player]);
                if (w >= 2) {
                    ASSERT_TRUE(lb.size() == 1 && lb[0] == 3,
                                "Player with >=2 jokers must only be allowed to bid 3");
                    ++forced_seen;
                } else {
                    ASSERT_TRUE(lb[0] == 0, "Player with <2 jokers must be allowed to bid 0");
                }
                // Pick highest legal bid or 0 alternately
                int chosen = (seed % 3 == 0) ? lb.front() : lb.back();
                ASSERT_TRUE(st.step_bid(chosen), "step_bid failed on legal bid");
                ASSERT_TRUE(st.check_card_conservation(), "Conservation failed after step_bid");
            }
            ASSERT_TRUE(st.landlord >= 0 && st.landlord < 4, "Invalid landlord");
            ASSERT_TRUE(total_cards(st.hands[st.landlord]) == 33, "Landlord must have 33 cards");
            for (int p = 0; p < 4; ++p) {
                if (p != st.landlord) {
                    ASSERT_TRUE(total_cards(st.hands[p]) == 25, "Peasant must have 25 cards");
                }
            }
        }
        ASSERT_TRUE(forced_seen > 0, "Expected to observe forced bid 3 cases");
    }

    // Test all-zero pass-out: default web-game rule forces first_bidder as 1-pt landlord;
    // legacy mode (force_first_bidder_on_passout=false) triggers redeal.
    {
        GameState st;
        // Find a seed where all 4 players have < 2 jokers
        uint64_t good_seed = 0;
        for (uint64_t seed = 1; seed < 10000; ++seed) {
            st.reset(seed, BiddingMode::STANDARD, 0);
            bool all_lt2 = true;
            for (int p = 0; p < 4; ++p) {
                if (wild_count(st.hands[p]) >= 2) all_lt2 = false;
            }
            if (all_lt2) {
                good_seed = seed;
                break;
            }
        }
        ASSERT_TRUE(good_seed > 0, "Failed to find seed with all players <2 jokers");

        // 1) Default web-game rule: all-zero bidding forces first_bidder (0) as 1-pt landlord
        st.reset(good_seed, BiddingMode::STANDARD, 0);
        ASSERT_TRUE(st.force_first_bidder_on_passout, "Default pass-out policy must force first_bidder");
        for (int i = 0; i < 4; ++i) {
            ASSERT_TRUE(st.step_bid(0), "Bid 0 must succeed");
        }
        ASSERT_TRUE(st.redeal_count == 0, "Forced first-bidder rule must NOT redeal");
        ASSERT_TRUE(st.phase == Phase::PLAYING, "Forced first-bidder must enter PLAYING");
        ASSERT_TRUE(st.landlord == 0 && st.highest_bid == 1, "First bidder must become 1-pt landlord");
        ASSERT_TRUE(total_cards(st.hands[0]) == 33, "Forced landlord must receive 8 bottom cards");
        ASSERT_TRUE(st.check_card_conservation(), "Conservation failed after forced first-bidder");

        // 2) Legacy redeal mode: force_first_bidder_on_passout=false triggers redeal
        st.force_first_bidder_on_passout = false;
        st.reset(good_seed, BiddingMode::STANDARD, 0);
        ASSERT_TRUE(st.redeal_count == 0, "Initial redeal_count must be 0");
        for (int i = 0; i < 4; ++i) {
            ASSERT_TRUE(st.step_bid(0), "Bid 0 must succeed");
        }
        ASSERT_TRUE(st.redeal_count == 1, "Legacy all-zero bidding must trigger redeal");
        ASSERT_TRUE(st.phase == Phase::BIDDING, "After redeal must still be in BIDDING");
        ASSERT_TRUE(st.bidding_turns == 0 && st.highest_bid == 0, "Bidding state must reset on redeal");
        ASSERT_TRUE(st.check_card_conservation(), "Conservation failed after redeal");

        // Regression test: reset_with_rng must reseed internal_rng_ independently and reset redeal_count
        auto setup_passout_with_rng = [](GameState& gs, Rng& ext_rng) {
            gs.force_first_bidder_on_passout = false;
            for (int tries = 0; tries < 10000; ++tries) {
                gs.reset_with_rng(ext_rng, BiddingMode::STANDARD, 0);
                ASSERT_TRUE(gs.redeal_count == 0, "reset_with_rng must reset redeal_count to 0");
                bool all_lt2 = true;
                for (int p = 0; p < 4; ++p) {
                    if (wild_count(gs.hands[p]) >= 2) all_lt2 = false;
                }
                if (all_lt2) {
                    for (int i = 0; i < 4; ++i) ASSERT_TRUE(gs.step_bid(0), "Bid 0 must succeed");
                    ASSERT_TRUE(gs.redeal_count == 1, "Pass-out redeal must increment redeal_count");
                    return;
                }
            }
            throw std::runtime_error("Failed to trigger pass-out in reset_with_rng regression test");
        };

        GameState gs1, gs2;
        Rng r1(11111ULL), r2(22222ULL);
        setup_passout_with_rng(gs1, r1);
        setup_passout_with_rng(gs2, r2);
        ASSERT_TRUE(gs1.hands != gs2.hands,
                    "Two GameStates reset via distinct external Rngs must NOT clone hands on redeal");
        // Subsequent reset_with_rng must clear redeal_count back to 0
        gs1.reset_with_rng(r1, BiddingMode::STANDARD, 0);
        ASSERT_TRUE(gs1.redeal_count == 0, "redeal_count must reset to 0 on next reset_with_rng");
    }

    std::cout << "  -> Bidding & Zero-Sum State Machine Tests PASSED!" << std::endl;
}

// =========================================================================
// 1,000,000-Game Multi-Threaded Fuzz + Action Count Profiling + Benchmark
// =========================================================================
struct FuzzStats {
    uint64_t games = 0;
    uint64_t total_steps = 0;
    uint64_t forced_steps = 0;      // legal_actions.size() == 1
    uint64_t decision_steps = 0;    // legal_actions.size() >= 2
    uint64_t free_steps = 0;
    uint64_t follow_steps = 0;
    uint64_t landlord_wins = 0;
    uint64_t total_actions_sum = 0;
    uint64_t free_actions_sum = 0;
    uint64_t follow_actions_sum = 0;
    uint64_t max_actions_overall = 0;
    uint64_t max_actions_free = 0;
    uint64_t max_actions_follow = 0;
    CardCount worst_hand{};
    Move worst_last_move{};
    uint64_t free_steps_by_w[5]{};
    uint64_t free_actions_sum_by_w[5]{};
    uint64_t free_max_by_w[5]{};
    // Exact histogram up to 20000, overflow bucket at 20000
    static constexpr size_t HIST_MAX = 20001;
    std::vector<uint64_t> hist_decision;
    std::vector<uint64_t> hist_free;
    std::vector<uint64_t> hist_follow;

    FuzzStats()
        : hist_decision(HIST_MAX, 0),
          hist_free(HIST_MAX, 0),
          hist_follow(HIST_MAX, 0) {}

    void merge(const FuzzStats& o) {
        games += o.games;
        total_steps += o.total_steps;
        forced_steps += o.forced_steps;
        decision_steps += o.decision_steps;
        free_steps += o.free_steps;
        follow_steps += o.follow_steps;
        landlord_wins += o.landlord_wins;
        total_actions_sum += o.total_actions_sum;
        free_actions_sum += o.free_actions_sum;
        follow_actions_sum += o.follow_actions_sum;
        if (o.max_actions_overall > max_actions_overall) {
            max_actions_overall = o.max_actions_overall;
            worst_hand = o.worst_hand;
            worst_last_move = o.worst_last_move;
        }
        max_actions_free = std::max(max_actions_free, o.max_actions_free);
        max_actions_follow = std::max(max_actions_follow, o.max_actions_follow);
        for (int w = 0; w < 5; ++w) {
            free_steps_by_w[w] += o.free_steps_by_w[w];
            free_actions_sum_by_w[w] += o.free_actions_sum_by_w[w];
            free_max_by_w[w] = std::max(free_max_by_w[w], o.free_max_by_w[w]);
        }
        for (size_t i = 0; i < HIST_MAX; ++i) {
            hist_decision[i] += o.hist_decision[i];
            hist_free[i] += o.hist_free[i];
            hist_follow[i] += o.hist_follow[i];
        }
    }
};

uint64_t percentile_from_hist(const std::vector<uint64_t>& hist, uint64_t total, double p) {
    if (total == 0) return 0;
    uint64_t target = static_cast<uint64_t>(p * static_cast<double>(total));
    if (target == 0) target = 1;
    uint64_t acc = 0;
    for (size_t i = 0; i < hist.size(); ++i) {
        acc += hist[i];
        if (acc >= target) return i;
    }
    return hist.size() - 1;
}

void run_games_worker(
    uint64_t start_game,
    uint64_t num_games,
    bool collect_profile,
    bool deep_validate_first_n,
    uint64_t deep_validate_limit,
    FuzzStats& stats,
    std::atomic<bool>& has_error,
    std::string& error_msg,
    std::mutex& err_mtx) {
    try {
        Rng rng(0xDEADBEEFCAFEBABEULL ^ (start_game * 0x9e3779b97f4a7c15ULL + 1));
        GameState st;
        MoveGenScratch scratch;
        std::vector<Action> acts;
        acts.reserve(4096);

        for (uint64_t g = 0; g < num_games; ++g) {
            if (has_error.load(std::memory_order_relaxed)) return;

            const uint64_t gid = start_game + g;
            const BiddingMode mode = (gid % 10 == 0) ? BiddingMode::STANDARD : BiddingMode::RANDOM;
            st.reset_with_rng(rng, mode);

            // Finish bidding phase if STANDARD
            int bid_guard = 0;
            while (st.phase == Phase::BIDDING) {
                auto lb = st.legal_bids();
                int chosen = lb[rng.next_bound(static_cast<uint32_t>(lb.size()))];
                if (!st.step_bid(chosen)) {
                    throw std::runtime_error("step_bid failed in fuzz test");
                }
                if (++bid_guard > 200) {
                    throw std::runtime_error("Infinite bidding loop detected");
                }
            }

            const bool deep_val = deep_validate_first_n && (gid < deep_validate_limit);
            int step_guard = 0;

            while (!st.done) {
                const bool is_free = st.last_move.is_pass();
                const int p = st.current_player;
                st.legal_actions(acts, scratch);

                if (acts.empty()) {
                    throw std::runtime_error("Empty legal action set in non-terminal state");
                }
                if (deep_val) {
                    verify_no_duplicates_and_all_legal(st.hands[p], st.last_move, acts);
                }

                const size_t n_act = acts.size();
                ++stats.total_steps;

                if (collect_profile) {
                    stats.total_actions_sum += n_act;
                    if (n_act == 1) {
                        ++stats.forced_steps;
                    } else {
                        ++stats.decision_steps;
                        ++stats.hist_decision[std::min(n_act, FuzzStats::HIST_MAX - 1)];
                    }
                    if (is_free) {
                        ++stats.free_steps;
                        stats.free_actions_sum += n_act;
                        ++stats.hist_free[std::min(n_act, FuzzStats::HIST_MAX - 1)];
                        if (n_act > stats.max_actions_free) stats.max_actions_free = n_act;
                        const int w = wild_count(st.hands[p]);
                        ++stats.free_steps_by_w[w];
                        stats.free_actions_sum_by_w[w] += n_act;
                        if (n_act > stats.free_max_by_w[w]) stats.free_max_by_w[w] = n_act;
                    } else {
                        ++stats.follow_steps;
                        stats.follow_actions_sum += n_act;
                        ++stats.hist_follow[std::min(n_act, FuzzStats::HIST_MAX - 1)];
                        if (n_act > stats.max_actions_follow) stats.max_actions_follow = n_act;
                    }
                    if (n_act > stats.max_actions_overall) {
                        stats.max_actions_overall = n_act;
                        stats.worst_hand = st.hands[p];
                        stats.worst_last_move = st.last_move;
                    }
                }

                const Action& chosen = acts[rng.next_bound(static_cast<uint32_t>(n_act))];
                if (!st.step_play(chosen, /*validate=*/deep_val)) {
                    throw std::runtime_error("step_play failed on generated action");
                }

                if (++step_guard > 5000) {
                    throw std::runtime_error("Game exceeded 5000 steps (possible deadlock)");
                }
            }

            // Terminal invariants
            if (!st.check_card_conservation()) {
                throw std::runtime_error("Card conservation violated at terminal state");
            }
            auto rew = st.rewards();
            int rsum = rew[0] + rew[1] + rew[2] + rew[3];
            if (rsum != 0) {
                throw std::runtime_error("Non-zero-sum rewards at terminal state");
            }
            if (total_cards(st.hands[st.winner_player]) != 0) {
                throw std::runtime_error("Winner hand is not empty");
            }
            for (int p = 0; p < NUM_PLAYERS; ++p) {
                if (p != st.winner_player && total_cards(st.hands[p]) == 0) {
                    throw std::runtime_error("Non-winner hand is empty");
                }
            }

            ++stats.games;
            if (st.winner_team == WinnerTeam::LANDLORD) {
                ++stats.landlord_wins;
            }
        }
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(err_mtx);
        if (!has_error.exchange(true)) {
            error_msg = e.what();
        }
    }
}

void run_fuzz_and_benchmark(uint64_t total_games, int num_threads) {
    std::cout << "[4/4] Running Benchmarks & " << total_games
              << "-Game Fuzz Stress Test..." << std::endl;

    // 4a. Single-thread benchmark (10,000 games)
    {
        constexpr uint64_t ST_GAMES = 10000;
        FuzzStats st_stats;
        std::atomic<bool> has_err{false};
        std::string err_msg;
        std::mutex err_mtx;

        auto t0 = std::chrono::steady_clock::now();
        run_games_worker(0, ST_GAMES, /*collect_profile=*/false,
                         /*deep_validate=*/false, 0, st_stats, has_err, err_msg, err_mtx);
        auto t1 = std::chrono::steady_clock::now();
        if (has_err) throw std::runtime_error("Single-thread bench error: " + err_msg);

        double sec = std::chrono::duration<double>(t1 - t0).count();
        std::cout << std::fixed << std::setprecision(1);
        std::cout << "  [1-Thread Bench]  " << ST_GAMES << " games, " << st_stats.total_steps
                  << " steps in " << std::setprecision(3) << sec << " s -> "
                  << std::setprecision(0) << (st_stats.total_steps / sec) << " steps/s, "
                  << (ST_GAMES / sec) << " games/s" << std::endl;
    }

    // 4b. Multi-thread 1,000,000-game Fuzz + Action Count Profiling
    {
        std::vector<std::thread> threads;
        std::vector<FuzzStats> per_thread(num_threads);
        std::atomic<bool> has_err{false};
        std::string err_msg;
        std::mutex err_mtx;

        auto t0 = std::chrono::steady_clock::now();
        uint64_t base = total_games / num_threads;
        uint64_t rem = total_games % num_threads;
        uint64_t cursor = 0;
        for (int t = 0; t < num_threads; ++t) {
            uint64_t cnt = base + (static_cast<uint64_t>(t) < rem ? 1 : 0);
            threads.emplace_back(
                run_games_worker,
                cursor, cnt,
                /*collect_profile=*/true,
                /*deep_validate_first_n=*/true,
                /*deep_validate_limit=*/5000,
                std::ref(per_thread[t]),
                std::ref(has_err),
                std::ref(err_msg),
                std::ref(err_mtx));
            cursor += cnt;
        }
        for (auto& th : threads) th.join();
        auto t1 = std::chrono::steady_clock::now();

        if (has_err) {
            throw std::runtime_error("Multi-thread fuzz error: " + err_msg);
        }

        FuzzStats total;
        for (const auto& s : per_thread) total.merge(s);

        double sec = std::chrono::duration<double>(t1 - t0).count();
        std::cout << std::fixed;
        std::cout << "  [" << num_threads << "-Thread Fuzz]  " << total.games << " games, "
                  << total.total_steps << " steps in " << std::setprecision(3) << sec << " s -> "
                  << std::setprecision(0) << (total.total_steps / sec) << " steps/s, "
                  << (total.games / sec) << " games/s" << std::endl;

        std::cout << std::setprecision(2);
        std::cout << "  Avg steps/game: " << (double)total.total_steps / total.games
                  << " | Forced-move (|A|==1) ratio: "
                  << (100.0 * total.forced_steps / total.total_steps) << "%"
                  << " | Random Landlord win rate: "
                  << (100.0 * total.landlord_wins / total.games) << "%" << std::endl;

        std::cout << "\n  === Legal Action Count Profile (" << total.total_steps
                  << " steps across " << total.games << " games) ===" << std::endl;
        std::cout << "  Decision steps (|A|>=2): count=" << total.decision_steps
                  << ", mean=" << (double)(total.total_actions_sum - total.forced_steps) / total.decision_steps
                  << ", P50=" << percentile_from_hist(total.hist_decision, total.decision_steps, 0.50)
                  << ", P90=" << percentile_from_hist(total.hist_decision, total.decision_steps, 0.90)
                  << ", P99=" << percentile_from_hist(total.hist_decision, total.decision_steps, 0.99)
                  << ", P99.9=" << percentile_from_hist(total.hist_decision, total.decision_steps, 0.999)
                  << ", Max=" << total.max_actions_overall << std::endl;

        std::cout << "  Free-play steps:         count=" << total.free_steps
                  << ", mean=" << (double)total.free_actions_sum / total.free_steps
                  << ", P50=" << percentile_from_hist(total.hist_free, total.free_steps, 0.50)
                  << ", P90=" << percentile_from_hist(total.hist_free, total.free_steps, 0.90)
                  << ", P99=" << percentile_from_hist(total.hist_free, total.free_steps, 0.99)
                  << ", P99.9=" << percentile_from_hist(total.hist_free, total.free_steps, 0.999)
                  << ", Max=" << total.max_actions_free << std::endl;

        std::cout << "  Follow-state steps:      count=" << total.follow_steps
                  << ", mean=" << (double)total.follow_actions_sum / total.follow_steps
                  << ", P50=" << percentile_from_hist(total.hist_follow, total.follow_steps, 0.50)
                  << ", P90=" << percentile_from_hist(total.hist_follow, total.follow_steps, 0.90)
                  << ", P99=" << percentile_from_hist(total.hist_follow, total.follow_steps, 0.99)
                  << ", P99.9=" << percentile_from_hist(total.hist_follow, total.follow_steps, 0.999)
                  << ", Max=" << total.max_actions_follow << std::endl;

        std::cout << "  Free-play breakdown by wildcard count W:" << std::endl;
        for (int w = 0; w < 5; ++w) {
            if (total.free_steps_by_w[w] > 0) {
                std::cout << "    W=" << w
                          << ": steps=" << total.free_steps_by_w[w]
                          << " (" << (100.0 * total.free_steps_by_w[w] / total.free_steps) << "%)"
                          << ", mean=" << (double)total.free_actions_sum_by_w[w] / total.free_steps_by_w[w]
                          << ", max=" << total.free_max_by_w[w] << std::endl;
            }
        }
        std::cout << "  Worst-case hand (" << total.max_actions_overall << " legal actions, "
                  << total_cards(total.worst_hand) << " cards, last="
                  << move_to_string(total.worst_last_move) << "): "
                  << cards_to_string(total.worst_hand) << std::endl;
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        uint64_t total_games = 1000000;
        int num_threads = static_cast<int>(std::thread::hardware_concurrency());
        if (num_threads <= 0) num_threads = 8;
        if (argc >= 2) total_games = std::stoull(argv[1]);
        if (argc >= 3) num_threads = std::stoi(argv[2]);

        run_sanity_checks();
        run_bruteforce_verification();
        run_bidding_and_state_tests();
        run_fuzz_and_benchmark(total_games, num_threads);

        std::cout << "\nALL TESTS & BENCHMARKS PASSED SUCCESSFULLY!" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nERROR: " << e.what() << std::endl;
        return 1;
    }
}
