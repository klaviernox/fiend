#include "fiend/encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fiend {

void encode_cards_thermo(const CardCount& c, float* dst) noexcept {
    int offset = 0;
    for (int r = 0; r < NUM_NATURAL_RANKS; ++r) {
        const uint8_t cnt = c[r];
        for (int k = 0; k < 8; ++k) {
            dst[offset++] = (k < cnt) ? 1.0f : 0.0f;
        }
    }
    // SJ (max 2)
    dst[offset++] = (c[RANK_SJ] >= 1) ? 1.0f : 0.0f;
    dst[offset++] = (c[RANK_SJ] >= 2) ? 1.0f : 0.0f;
    // BJ (max 2)
    dst[offset++] = (c[RANK_BJ] >= 1) ? 1.0f : 0.0f;
    dst[offset++] = (c[RANK_BJ] >= 2) ? 1.0f : 0.0f;
}

void encode_state_feature(const GameState& st, float* out) noexcept {
    std::memset(out, 0, sizeof(float) * STATE_FEAT_DIM);

    const int p = st.current_player;
    int off = 0;

    // 1. Own hand [0..108)
    encode_cards_thermo(st.hands[p], out + off);
    off += THERMO_DIM;

    // 2. Public bottom_cards [108..216) (only revealed once PLAYING)
    if (st.phase == Phase::PLAYING) {
        encode_cards_thermo(st.bottom_cards, out + off);
    }
    off += THERMO_DIM;

    // 3. Unseen remaining cards [216..324): MAX_COUNTS - hands[p] - sum_q played_cards[q]
    CardCount unseen{};
    for (int r = 0; r < NUM_RANKS; ++r) {
        int rem = static_cast<int>(MAX_COUNTS[r]) - static_cast<int>(st.hands[p][r]);
        for (int q = 0; q < NUM_PLAYERS; ++q) {
            rem -= static_cast<int>(st.played_cards[q][r]);
        }
        unseen[r] = static_cast<uint8_t>(std::max(0, rem));
    }
    encode_cards_thermo(unseen, out + off);
    off += THERMO_DIM;

    // 4. Rotated played_cards for all 4 players [324..756)
    for (int rel = 0; rel < NUM_PLAYERS; ++rel) {
        const int q = (p + rel) % NUM_PLAYERS;
        encode_cards_thermo(st.played_cards[q], out + off);
        off += THERMO_DIM;
    }

    // 5. Remaining card count & alert features per relative player [756..776) (4 * 5 = 20)
    for (int rel = 0; rel < NUM_PLAYERS; ++rel) {
        const int q = (p + rel) % NUM_PLAYERS;
        const int cnt = total_cards(st.hands[q]);
        out[off + 0] = static_cast<float>(cnt) / 33.0f;
        out[off + 1] = (cnt == 1) ? 1.0f : 0.0f;
        out[off + 2] = (cnt == 2) ? 1.0f : 0.0f;
        out[off + 3] = (cnt <= 5) ? 1.0f : 0.0f;
        out[off + 4] = (q == st.landlord) ? 1.0f : 0.0f;
        off += 5;
    }

    // 6. Current player's relative seat to landlord one-hot [776..780) (4)
    if (st.landlord >= 0 && st.landlord < NUM_PLAYERS) {
        const int my_role = (p - st.landlord + NUM_PLAYERS) % NUM_PLAYERS;
        out[off + my_role] = 1.0f;
    }
    off += 4;

    // 7. Desktop last_move & round state [780..802) (22)
    const int mt = static_cast<int>(st.last_move.type);
    if (mt >= 0 && mt < 10) {
        out[off + mt] = 1.0f;
    }
    off += 10;

    out[off++] = static_cast<float>(st.last_move.rank) / 14.0f;
    out[off++] = static_cast<float>(st.last_move.length) / 13.0f;

    if (!st.last_move.is_pass() && st.last_player >= 0 && st.last_player < NUM_PLAYERS) {
        const int rel_last = (st.last_player - p + NUM_PLAYERS) % NUM_PLAYERS;
        out[off + rel_last] = 1.0f;
    }
    off += 4;

    if (st.pass_count >= 0 && st.pass_count < 4) {
        out[off + st.pass_count] = 1.0f;
    }
    off += 4;

    out[off++] = static_cast<float>(st.highest_bid) / 3.0f;
    out[off++] = st.last_move.is_pass() ? 1.0f : 0.0f;

    // 8. Relative 4-player bidding history [802..822) (4 * 5 = 20 dims)
    //    For each rel seat: [has_bid, bid==0, bid==1, bid==2, bid==3] (all 0 in RANDOM mode)
    for (int rel = 0; rel < NUM_PLAYERS; ++rel) {
        const int q = (p + rel) % NUM_PLAYERS;
        const int8_t b = st.bids[q];
        if (b >= 0 && b <= 3) {
            out[off + 0] = 1.0f;
            out[off + 1 + b] = 1.0f;
        }
        off += 5;
    }

    // 9. Public pass negative-information summary [822..886) (4 * 8 * 2 = 64 dims)
    //    For each rel seat and each move category (SINGLE..BOMB):
    //      [weakness_signal in (0, 1] (0 if never passed; higher = passed on smaller rank/bomb),
    //       pass_freq = min(count, 8) / 8.0]
    for (int rel = 0; rel < NUM_PLAYERS; ++rel) {
        const int q = (p + rel) % NUM_PLAYERS;
        for (int cat = 0; cat < GameState::NUM_PASS_CATS; ++cat) {
            const uint8_t min_s = st.passed_min_strength[q][cat];
            const uint8_t cnt = st.passed_counts[q][cat];
            if (min_s < 255) {
                const float max_s = (cat == 7) ? 12.0f : 14.0f;
                const float clamped = std::min(static_cast<float>(min_s), max_s);
                out[off + 0] = (max_s + 1.0f - clamped) / (max_s + 1.0f);
            }
            out[off + 1] = std::min(static_cast<float>(cnt), 8.0f) / 8.0f;
            off += 2;
        }
    }
}

void encode_bidding_feature(const GameState& st, float* out) noexcept {
    std::memset(out, 0, sizeof(float) * BID_FEAT_DIM);

    const int p = st.current_player;
    int off = 0;

    // 1. Own 25-card hand [0..108)
    encode_cards_thermo(st.hands[p], out + off);
    off += THERMO_DIM;

    // 2. Bidding turn order one-hot [108..112) (0=1st bidder .. 3=4th bidder)
    if (st.bidding_turns >= 0 && st.bidding_turns < NUM_PLAYERS) {
        out[off + st.bidding_turns] = 1.0f;
    }
    off += 4;

    // 3. Current highest_bid one-hot [112..116)
    if (st.highest_bid >= 0 && st.highest_bid <= 3) {
        out[off + st.highest_bid] = 1.0f;
    }
    off += 4;

    // 4. Relative players' prior bids [116..132) (4 players * 4 dims: [has_bid, b==1, b==2, b==3])
    for (int rel = 0; rel < NUM_PLAYERS; ++rel) {
        const int q = (p + rel) % NUM_PLAYERS;
        const int8_t b = st.bids[q];
        if (b >= 0) {
            out[off + 0] = 1.0f;
            if (b == 1) out[off + 1] = 1.0f;
            else if (b == 2) out[off + 2] = 1.0f;
            else if (b == 3) out[off + 3] = 1.0f;
        }
        off += 4;
    }

    // 5. Hand strength summary scalars [132..136)
    int w_cnt = wild_count(st.hands[p]);
    int bombs = 0;
    for (int r = 0; r < NUM_NATURAL_RANKS; ++r) {
        if (st.hands[p][r] >= 4) ++bombs;
    }
    int high_cards = static_cast<int>(st.hands[p][11]) + static_cast<int>(st.hands[p][12]);
    out[off++] = static_cast<float>(w_cnt) / 4.0f;
    out[off++] = static_cast<float>(bombs) / 4.0f;
    out[off++] = static_cast<float>(high_cards) / 16.0f;
    out[off++] = (st.bidding_turns == 3 && st.highest_bid == 0) ? 1.0f : 0.0f;
}

void encode_oracle_feature(
    const GameState& st,
    float* out,
    const float* state_already_encoded) noexcept {
    if (state_already_encoded != nullptr) {
        std::memcpy(out, state_already_encoded, sizeof(float) * STATE_FEAT_DIM);
    } else {
        encode_state_feature(st, out);
    }

    const int p = st.current_player;
    int off = STATE_FEAT_DIM;
    for (int rel = 1; rel < NUM_PLAYERS; ++rel) {
        const int q = (p + rel) % NUM_PLAYERS;
        encode_cards_thermo(st.hands[q], out + off);
        off += THERMO_DIM;
    }
}

int32_t encode_history_raw(
    const GameState& st,
    uint8_t* out,
    int history_window) noexcept {
    if (history_window <= 0) return 0;
    std::memset(out, 0, static_cast<size_t>(history_window) * HISTORY_ENTRY_BYTES);

    const int hist_size = static_cast<int>(st.history.size());
    const int valid_len = std::min(hist_size, history_window);
    const int start_hist = hist_size - valid_len;
    const int start_slot = history_window - valid_len;
    const int p = st.current_player;

    for (int i = 0; i < valid_len; ++i) {
        const HistoryEntry& entry = st.history[start_hist + i];
        uint8_t* dst = out + static_cast<size_t>(start_slot + i) * HISTORY_ENTRY_BYTES;
        dst[0] = 1;  // valid
        dst[1] = static_cast<uint8_t>((entry.player - p + NUM_PLAYERS) % NUM_PLAYERS);
        std::memcpy(dst + 2, &entry.action, ACTION_BYTES);
    }
    return valid_len;
}

void unpack_action_feature_cpu(
    const Action& action,
    const CardCount& hand,
    int32_t group_count,
    float* out) noexcept {
    std::memset(out, 0, sizeof(float) * ACTION_FEAT_DIM);

    // 1. phys thermometer [0..108)
    encode_cards_thermo(action.phys, out);

    // 2. post-state hand thermometer [108..216)
    CardCount post{};
    for (int r = 0; r < NUM_RANKS; ++r) {
        post[r] = static_cast<uint8_t>(hand[r] - action.phys[r]);
    }
    encode_cards_thermo(post, out + THERMO_DIM);

    // 3. move type one-hot [216..226)
    const int mt = static_cast<int>(action.logic.type);
    if (mt >= 0 && mt < 10) {
        out[216 + mt] = 1.0f;
    }

    // 4. scalars [226..236)
    const int w = wild_count(action.phys);
    const int e = static_cast<int>(action.logic.pad);
    const bool is_bomb = (action.logic.type == MoveType::BOMB);
    const bool is_jb = (action.logic.type == MoveType::JOKER_BOMB);
    const float gc = static_cast<float>(std::max<int32_t>(1, group_count));

    out[226] = static_cast<float>(action.total) / 33.0f;
    out[227] = static_cast<float>(w) / 4.0f;
    out[228] = static_cast<float>(e) / 4.0f;
    out[229] = (e > 0) ? 1.0f : 0.0f;
    out[230] = static_cast<float>(action.logic.rank) / 14.0f;
    out[231] = static_cast<float>(action.logic.length) / 13.0f;
    out[232] = (is_bomb && w == 0) ? 1.0f : 0.0f;
    out[233] = (is_bomb && w > 0) ? 1.0f : 0.0f;
    out[234] = is_jb ? 1.0f : 0.0f;
    out[235] = std::log(gc) / 10.0f;
}

}  // namespace fiend
