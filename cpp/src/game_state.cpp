#include "fiend/game_state.hpp"

#include <algorithm>
#include <array>

namespace fiend {

void GameState::reset(uint64_t seed, BiddingMode mode, int first_bidder_override) {
    internal_rng_.reseed(seed);
    reset_with_rng(internal_rng_, mode, first_bidder_override);
}

void GameState::reset_with_rng(Rng& rng, BiddingMode mode, int first_bidder_override) {
    redeal_count = 0;
    if (&rng != &internal_rng_) {
        internal_rng_.reseed(rng.next_u64());
    }
    bidding_mode = mode;
    deal_cards(rng, first_bidder_override);
}

void GameState::setup_custom_playing(
    const std::array<CardCount, NUM_PLAYERS>& custom_hands,
    const CardCount& custom_bottom,
    int landlord_idx,
    int current_player_idx,
    const Move& desktop_last_move,
    int desktop_last_player,
    int desktop_pass_count,
    int bid_val,
    const std::optional<std::array<CardCount, NUM_PLAYERS>>& custom_played) {
    phase = Phase::PLAYING;
    bidding_mode = BiddingMode::RANDOM;
    hands = custom_hands;
    bottom_cards = custom_bottom;
    highest_bid = static_cast<int8_t>(std::clamp(bid_val, 1, 3));
    landlord = static_cast<int8_t>(landlord_idx);
    highest_bidder = landlord;
    first_bidder = landlord;
    bidding_turns = NUM_PLAYERS;
    bids = {-1, -1, -1, -1};
    current_player = static_cast<int8_t>(current_player_idx);
    last_move = desktop_last_move;
    last_player = static_cast<int8_t>(desktop_last_player);
    pass_count = static_cast<int8_t>(desktop_pass_count);
    history.clear();
    done = false;
    winner_team = WinnerTeam::NONE;
    winner_player = -1;
    redeal_count = 0;

    for (int p = 0; p < NUM_PLAYERS; ++p) {
        played_cards[p].fill(0);
        passed_min_strength[p].fill(255);
        passed_counts[p].fill(0);
    }

    if (custom_played.has_value()) {
        played_cards = *custom_played;
        return;
    }

    // Distribute missing cards across all 4 seats according to initial hand quotas
    // (33 for landlord, 25 for each peasant) while preserving unplayed bottom-card constraints.
    std::array<int, NUM_PLAYERS> quota{};
    for (int p = 0; p < NUM_PLAYERS; ++p) {
        const int init_sz = (p == landlord_idx) ? (HAND_INIT_SIZE + BOTTOM_SIZE) : HAND_INIT_SIZE;
        const int cur_sz = static_cast<int>(total_cards(hands[p]));
        quota[p] = std::max(0, init_sz - cur_sz);
    }

    std::array<int, NUM_RANKS> missing{};
    for (int r = 0; r < NUM_RANKS; ++r) {
        int in_hands = 0;
        for (int p = 0; p < NUM_PLAYERS; ++p) in_hands += hands[p][r];
        missing[r] = std::max(0, static_cast<int>(MAX_COUNTS[r]) - in_hands);
    }

    // Pass 1: Any bottom cards no longer held by landlord must have been played by landlord.
    for (int r = 0; r < NUM_RANKS; ++r) {
        if (missing[r] <= 0) continue;
        const int must_ll = std::max(0, static_cast<int>(bottom_cards[r]) - static_cast<int>(hands[landlord_idx][r]));
        const int assign_ll = std::min(missing[r], must_ll);
        if (assign_ll > 0) {
            played_cards[landlord_idx][r] = static_cast<uint8_t>(played_cards[landlord_idx][r] + assign_ll);
            missing[r] -= assign_ll;
            quota[landlord_idx] = std::max(0, quota[landlord_idx] - assign_ll);
        }
    }

    // Helper: pick seat with largest remaining quota (optionally excluding landlord when protecting bottom cards).
    auto pick_seat = [&](bool exclude_ll) -> int {
        int best_p = -1;
        int best_q = 0;
        for (int p = 0; p < NUM_PLAYERS; ++p) {
            if (exclude_ll && p == landlord_idx) continue;
            if (quota[p] > best_q) {
                best_q = quota[p];
                best_p = p;
            }
        }
        return best_p;
    };

    // Pass 2: First assign ranks present in bottom_cards to peasants so landlord's still-held
    // bottom cards are not falsely marked as played (preserves bottom-card hard constraint).
    for (int r = 0; r < NUM_RANKS; ++r) {
        if (missing[r] <= 0 || bottom_cards[r] == 0) continue;
        while (missing[r] > 0) {
            int p = pick_seat(true);
            if (p < 0) p = pick_seat(false);
            if (p < 0) p = (landlord_idx + 1) % NUM_PLAYERS;
            ++played_cards[p][r];
            --missing[r];
            if (quota[p] > 0) --quota[p];
        }
    }

    // Pass 3: Distribute all remaining missing cards by largest remaining played-card quota.
    for (int r = 0; r < NUM_RANKS; ++r) {
        while (missing[r] > 0) {
            int p = pick_seat(false);
            if (p < 0) p = (landlord_idx + 1) % NUM_PLAYERS;
            ++played_cards[p][r];
            --missing[r];
            if (quota[p] > 0) --quota[p];
        }
    }
}

namespace {

inline void update_pass_neg_info(
    std::array<std::array<uint8_t, GameState::NUM_PASS_CATS>, NUM_PLAYERS>& passed_min_strength,
    std::array<std::array<uint8_t, GameState::NUM_PASS_CATS>, NUM_PLAYERS>& passed_counts,
    int8_t p,
    int8_t landlord,
    int8_t last_player,
    const Move& last_move,
    int passer_cards) noexcept {
    if (last_move.is_pass() || landlord < 0 || last_player < 0) return;
    const bool is_enemy = (p == landlord) != (last_player == landlord);
    const int mt = static_cast<int>(last_move.type);
    if (!is_enemy || mt < 1 || mt > GameState::NUM_PASS_CATS) return;
    if (passer_cards < move_card_count(last_move)) return;

    const int cat = mt - 1;
    int eff_strength = 0;
    if (last_move.type == MoveType::BOMB) {
        eff_strength = static_cast<int>(last_move.length);
    } else if (last_move.type == MoveType::PAIR_STRAIGHT) {
        const int excess = std::max(0, static_cast<int>(last_move.length) - 3);
        eff_strength = std::min(14, static_cast<int>(last_move.rank) + 4 * excess);
    } else if (last_move.type == MoveType::TRIPLE_STRAIGHT ||
               last_move.type == MoveType::BUTTERFLY) {
        const int excess = std::max(0, static_cast<int>(last_move.length) - 2);
        eff_strength = std::min(14, static_cast<int>(last_move.rank) + 6 * excess);
    } else {
        eff_strength = static_cast<int>(last_move.rank);
    }
    const uint8_t strength = static_cast<uint8_t>(eff_strength);
    if (strength < passed_min_strength[p][cat]) {
        passed_min_strength[p][cat] = strength;
    }
    if (passed_counts[p][cat] < 255) {
        ++passed_counts[p][cat];
    }
}

}  // namespace

void GameState::setup_live_bidding(
    int my_seat,
    const CardCount& my_hand,
    int first_bidder_idx,
    const std::array<int8_t, NUM_PLAYERS>& seat_bids,
    int turns_taken,
    int cur_highest_bid,
    int cur_highest_bidder) {
    phase = Phase::BIDDING;
    bidding_mode = BiddingMode::STANDARD;
    first_bidder = static_cast<int8_t>(first_bidder_idx);
    bids = seat_bids;
    bidding_turns = static_cast<int8_t>(turns_taken);
    highest_bid = static_cast<int8_t>(cur_highest_bid);
    highest_bidder = static_cast<int8_t>(cur_highest_bidder);
    landlord = -1;
    current_player = static_cast<int8_t>(my_seat);
    last_move = Move{};
    last_player = -1;
    pass_count = 0;
    history.clear();
    done = false;
    winner_team = WinnerTeam::NONE;
    winner_player = -1;
    redeal_count = 0;

    for (int p = 0; p < NUM_PLAYERS; ++p) {
        hands[p].fill(0);
        played_cards[p].fill(0);
        passed_min_strength[p].fill(255);
        passed_counts[p].fill(0);
    }
    bottom_cards.fill(0);
    hands[my_seat] = my_hand;

    // Fill conservation-valid placeholder cards into the other 3 hands (25 each) + bottom (8)
    std::array<int, NUM_RANKS> pool{};
    for (int r = 0; r < NUM_RANKS; ++r) {
        pool[r] = std::max(0, static_cast<int>(MAX_COUNTS[r]) - static_cast<int>(my_hand[r]));
    }
    int r_cur = 0;
    auto take_next = [&]() -> int {
        while (r_cur < NUM_RANKS && pool[r_cur] <= 0) ++r_cur;
        if (r_cur >= NUM_RANKS) return -1;
        --pool[r_cur];
        return r_cur;
    };
    for (int p = 0; p < NUM_PLAYERS; ++p) {
        if (p == my_seat) continue;
        for (int k = 0; k < HAND_INIT_SIZE; ++k) {
            int r = take_next();
            if (r >= 0) ++hands[p][r];
        }
    }
    for (int k = 0; k < BOTTOM_SIZE; ++k) {
        int r = take_next();
        if (r >= 0) ++bottom_cards[r];
    }
}

void GameState::setup_live_playing(
    int my_seat,
    const CardCount& my_hand,
    const std::array<int, NUM_PLAYERS>& rem_counts,
    const CardCount& pub_bottom,
    int landlord_idx,
    int bid_val,
    const std::array<int8_t, NUM_PLAYERS>& seat_bids,
    const std::array<CardCount, NUM_PLAYERS>& pub_played,
    int current_player_idx,
    const Move& desktop_last_move,
    int desktop_last_player,
    int desktop_pass_count,
    const std::vector<int8_t>& hist_players,
    const std::vector<Action>& hist_actions) {
    phase = Phase::PLAYING;
    bidding_mode = BiddingMode::STANDARD;
    bottom_cards = pub_bottom;
    landlord = static_cast<int8_t>(landlord_idx);
    highest_bid = static_cast<int8_t>(std::max(1, bid_val));
    highest_bidder = static_cast<int8_t>(landlord_idx);
    first_bidder = static_cast<int8_t>(landlord_idx);
    bidding_turns = NUM_PLAYERS;
    bids = seat_bids;
    played_cards = pub_played;
    current_player = static_cast<int8_t>(current_player_idx);
    last_move = desktop_last_move;
    last_player = static_cast<int8_t>(desktop_last_player);
    pass_count = static_cast<int8_t>(desktop_pass_count);
    done = false;
    winner_team = WinnerTeam::NONE;
    winner_player = -1;
    redeal_count = 0;

    for (int p = 0; p < NUM_PLAYERS; ++p) {
        hands[p].fill(0);
        passed_min_strength[p].fill(255);
        passed_counts[p].fill(0);
    }
    hands[my_seat] = my_hand;

    // Reconstruct conservation-valid placeholder hands for the 3 unknown seats matching exact rem_counts[q]
    std::array<int, NUM_RANKS> unseen{};
    for (int r = 0; r < NUM_RANKS; ++r) {
        int seen = static_cast<int>(my_hand[r]);
        for (int p = 0; p < NUM_PLAYERS; ++p) seen += static_cast<int>(pub_played[p][r]);
        unseen[r] = std::max(0, static_cast<int>(MAX_COUNTS[r]) - seen);
    }
    std::array<int, NUM_PLAYERS> need = rem_counts;
    need[my_seat] = 0;

    // Place still-unplayed public bottom cards into landlord's placeholder hand first (if landlord != my_seat)
    if (landlord_idx >= 0 && landlord_idx != my_seat) {
        for (int r = 0; r < NUM_RANKS && need[landlord_idx] > 0; ++r) {
            int known_ll = std::max(0, static_cast<int>(pub_bottom[r]) - static_cast<int>(pub_played[landlord_idx][r]));
            int take = std::min({known_ll, unseen[r], need[landlord_idx]});
            if (take > 0) {
                hands[landlord_idx][r] = static_cast<uint8_t>(hands[landlord_idx][r] + take);
                unseen[r] -= take;
                need[landlord_idx] -= take;
            }
        }
    }
    int r_cur = 0;
    for (int p = 0; p < NUM_PLAYERS; ++p) {
        if (p == my_seat) continue;
        while (need[p] > 0) {
            while (r_cur < NUM_RANKS && unseen[r_cur] <= 0) ++r_cur;
            if (r_cur >= NUM_RANKS) break;
            int take = std::min(unseen[r_cur], need[p]);
            hands[p][r_cur] = static_cast<uint8_t>(hands[p][r_cur] + take);
            unseen[r_cur] -= take;
            need[p] -= take;
        }
    }

    // Restore full history and replay pass negative-info identically to step_play
    const size_t h_len = std::min(hist_players.size(), hist_actions.size());
    history.clear();
    history.reserve(h_len);
    std::array<int, NUM_PLAYERS> sim_rem{};
    for (int p = 0; p < NUM_PLAYERS; ++p) {
        sim_rem[p] = (p == landlord_idx) ? (HAND_INIT_SIZE + BOTTOM_SIZE) : HAND_INIT_SIZE;
    }
    Move sim_last{};
    int8_t sim_last_p = -1;
    int sim_passes = 0;
    for (size_t i = 0; i < h_len; ++i) {
        const int8_t hp = hist_players[i];
        const Action& ha = hist_actions[i];
        history.push_back(HistoryEntry{hp, ha});
        if (ha.logic.is_pass()) {
            update_pass_neg_info(passed_min_strength, passed_counts, hp, landlord, sim_last_p, sim_last, sim_rem[hp]);
            ++sim_passes;
            if (sim_passes == NUM_PLAYERS - 1) {
                sim_last = Move{};
                sim_last_p = -1;
                sim_passes = 0;
            }
        } else {
            sim_rem[hp] = std::max(0, sim_rem[hp] - static_cast<int>(ha.total));
            sim_last = ha.logic;
            sim_last_p = hp;
            sim_passes = 0;
        }
    }
}

void GameState::deal_cards(Rng& rng, int first_bidder_override) {
    // Build 108-card deck
    std::array<uint8_t, DECK_SIZE> deck{};
    int idx = 0;
    for (int r = 0; r < NUM_RANKS; ++r) {
        for (int c = 0; c < MAX_COUNTS[r]; ++c) {
            deck[idx++] = static_cast<uint8_t>(r);
        }
    }

    // Fisher-Yates shuffle
    for (int i = DECK_SIZE - 1; i > 0; --i) {
        int j = static_cast<int>(rng.next_bound(static_cast<uint32_t>(i + 1)));
        std::swap(deck[i], deck[j]);
    }

    for (int p = 0; p < NUM_PLAYERS; ++p) {
        hands[p].fill(0);
        played_cards[p].fill(0);
        passed_min_strength[p].fill(255);
        passed_counts[p].fill(0);
    }
    bottom_cards.fill(0);

    for (int p = 0; p < NUM_PLAYERS; ++p) {
        for (int i = 0; i < HAND_INIT_SIZE; ++i) {
            ++hands[p][deck[p * HAND_INIT_SIZE + i]];
        }
    }
    for (int i = 0; i < BOTTOM_SIZE; ++i) {
        ++bottom_cards[deck[NUM_PLAYERS * HAND_INIT_SIZE + i]];
    }

    history.clear();
    done = false;
    winner_team = WinnerTeam::NONE;
    winner_player = -1;
    last_move = Move{};
    last_player = -1;
    pass_count = 0;
    bids = {-1, -1, -1, -1};

    if (bidding_mode == BiddingMode::RANDOM) {
        int8_t ll = static_cast<int8_t>(rng.next_bound(NUM_PLAYERS));
        first_bidder = ll;
        bidding_turns = NUM_PLAYERS;
        finalize_landlord(ll, 1);
    } else {
        phase = Phase::BIDDING;
        highest_bid = 0;
        highest_bidder = -1;
        bidding_turns = 0;
        landlord = -1;
        if (first_bidder_override >= 0 && first_bidder_override < NUM_PLAYERS) {
            first_bidder = static_cast<int8_t>(first_bidder_override);
        } else {
            first_bidder = static_cast<int8_t>(rng.next_bound(NUM_PLAYERS));
        }
        current_player = first_bidder;
    }
}

void GameState::finalize_landlord(int8_t ll, int8_t bid_val) {
    landlord = ll;
    highest_bid = bid_val;
    highest_bidder = ll;
    for (int r = 0; r < NUM_RANKS; ++r) {
        hands[ll][r] = static_cast<uint8_t>(hands[ll][r] + bottom_cards[r]);
    }
    phase = Phase::PLAYING;
    current_player = ll;
    last_move = Move{};
    last_player = -1;
    pass_count = 0;
}

std::vector<int8_t> GameState::legal_bids() const {
    if (phase != Phase::BIDDING || done) {
        return {};
    }
    // Forced rule: w(h_p) >= 2 => unique legal bid is 3
    if (wild_count(hands[current_player]) >= 2) {
        return {3};
    }
    std::vector<int8_t> res;
    res.reserve(4);
    res.push_back(0);
    for (int8_t b = static_cast<int8_t>(highest_bid + 1); b <= 3; ++b) {
        res.push_back(b);
    }
    return res;
}

bool GameState::step_bid(int bid) {
    if (phase != Phase::BIDDING || done) return false;
    auto legal = legal_bids();
    if (std::find(legal.begin(), legal.end(), static_cast<int8_t>(bid)) == legal.end()) {
        return false;
    }

    bids[current_player] = static_cast<int8_t>(bid);
    ++bidding_turns;
    if (bid > highest_bid) {
        highest_bid = static_cast<int8_t>(bid);
        highest_bidder = current_player;
    }

    if (bid == 3) {
        finalize_landlord(current_player, 3);
        return true;
    }

    if (bidding_turns == NUM_PLAYERS) {
        if (highest_bid > 0) {
            finalize_landlord(highest_bidder, highest_bid);
        } else if (force_first_bidder_on_passout) {
            // Web-game rule: all-zero pass-out forces first_bidder as 1-pt landlord
            finalize_landlord(first_bidder, 1);
        } else {
            // Legacy pass-out (流局): redeal automatically preserving first_bidder
            ++redeal_count;
            deal_cards(internal_rng_, first_bidder);
        }
        return true;
    }

    current_player = static_cast<int8_t>((current_player + 1) % NUM_PLAYERS);
    return true;
}

void GameState::legal_actions(
    std::vector<Action>& out,
    MoveGenScratch& scratch,
    int max_voluntary_wild) const {
    if (phase != Phase::PLAYING || done) {
        out.clear();
        return;
    }
    generate_legal_actions(hands[current_player], last_move, out, scratch, max_voluntary_wild);
}

std::vector<Action> GameState::legal_actions(int max_voluntary_wild) const {
    std::vector<Action> out;
    if (phase != Phase::PLAYING || done) {
        return out;
    }
    generate_legal_actions(hands[current_player], last_move, out, max_voluntary_wild);
    return out;
}

bool GameState::step_play(const Action& action, bool validate) {
    if (phase != Phase::PLAYING || done) return false;
    if (validate && !is_legal_action(hands[current_player], last_move, action)) {
        return false;
    }

    const int8_t p = current_player;
    history.push_back(HistoryEntry{p, action});

    if (action.logic.is_pass()) {
        update_pass_neg_info(
            passed_min_strength, passed_counts, p, landlord, last_player, last_move, total_cards(hands[p])
        );
        ++pass_count;
        if (pass_count == NUM_PLAYERS - 1) {
            last_move = Move{};
            current_player = last_player;
            last_player = -1;
            pass_count = 0;
        } else {
            current_player = static_cast<int8_t>((p + 1) % NUM_PLAYERS);
        }
        return true;
    }

    // Non-PASS move: deduct physical cards and accumulate played_cards
    int remaining = 0;
    for (int r = 0; r < NUM_RANKS; ++r) {
        hands[p][r] = static_cast<uint8_t>(hands[p][r] - action.phys[r]);
        played_cards[p][r] = static_cast<uint8_t>(played_cards[p][r] + action.phys[r]);
        remaining += hands[p][r];
    }

    if (remaining == 0) {
        done = true;
        winner_player = p;
        winner_team = (p == landlord) ? WinnerTeam::LANDLORD : WinnerTeam::PEASANTS;
        last_move = action.logic;
        last_player = p;
        pass_count = 0;
        return true;
    }

    last_move = action.logic;
    last_player = p;
    pass_count = 0;
    current_player = static_cast<int8_t>((p + 1) % NUM_PLAYERS);
    return true;
}

std::array<int, NUM_PLAYERS> GameState::rewards() const noexcept {
    std::array<int, NUM_PLAYERS> r{0, 0, 0, 0};
    if (!done || landlord < 0) return r;
    const int M = static_cast<int>(highest_bid);
    if (winner_team == WinnerTeam::LANDLORD) {
        for (int p = 0; p < NUM_PLAYERS; ++p) {
            r[p] = (p == landlord) ? (3 * M) : (-M);
        }
    } else if (winner_team == WinnerTeam::PEASANTS) {
        for (int p = 0; p < NUM_PLAYERS; ++p) {
            r[p] = (p == landlord) ? (-3 * M) : (M);
        }
    }
    return r;
}

bool GameState::check_card_conservation() const noexcept {
    CardCount sum{};
    for (int p = 0; p < NUM_PLAYERS; ++p) {
        for (int r = 0; r < NUM_RANKS; ++r) {
            sum[r] = static_cast<uint8_t>(sum[r] + hands[p][r] + played_cards[p][r]);
        }
    }
    if (phase == Phase::BIDDING) {
        for (int r = 0; r < NUM_RANKS; ++r) {
            sum[r] = static_cast<uint8_t>(sum[r] + bottom_cards[r]);
        }
    }
    return sum == MAX_COUNTS;
}

}  // namespace fiend
