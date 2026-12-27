#pragma once

#include <cstdint>

#include "fiend/game_state.hpp"
#include "fiend/types.hpp"

namespace fiend {

constexpr int THERMO_DIM = 108;          // 13 * 8 + 2 * 2
constexpr int STATE_FEAT_DIM_V1 = 802;   // Legacy v1 prefix (preserved bit-for-bit)
constexpr int STATE_FEAT_DIM = 886;      // 802 + 20 (4x5 rel bids) + 64 (4x8x2 pass negative info)
constexpr int ORACLE_FEAT_DIM = 1210;    // STATE_FEAT_DIM + 3 * 108 (other 3 private hands)
constexpr int BID_FEAT_DIM = 136;        // Bidding observation for BiddingNet
constexpr int ACTION_BYTES = 20;         // sizeof(Action)
constexpr int HISTORY_ENTRY_BYTES = 22;  // [valid(1B), rel_player(1B), Action(20B)]
constexpr int ACTION_FEAT_DIM = 236;     // Unpacked action feature dim (108 + 108 + 10 + 10)

static_assert(sizeof(Action) == ACTION_BYTES, "Action layout must stay 20 bytes");

// Encode 15-dim card count vector into 108-dim Thermometer floats.
void encode_cards_thermo(const CardCount& c, float* dst) noexcept;

// Encode Actor local state feature (802 floats) for st.current_player.
void encode_state_feature(const GameState& st, float* out) noexcept;

// Encode BiddingNet observation feature (136 floats) for st.current_player during Phase::BIDDING.
void encode_bidding_feature(const GameState& st, float* out) noexcept;

// Encode Oracle Critic global feature (1126 floats) for st.current_player.
// If state_already_encoded != nullptr, copies the first 802 floats directly from it.
void encode_oracle_feature(
    const GameState& st,
    float* out,
    const float* state_already_encoded = nullptr) noexcept;

// Encode the last `history_window` moves of st.history as compact 22-byte records
// (right-aligned: leading slots are zero-padded with valid=0; oldest valid first, newest last).
// Returns the number of valid entries in [0, history_window].
int32_t encode_history_raw(
    const GameState& st,
    uint8_t* out,
    int history_window) noexcept;

// Reference CPU action unpacker matching the PyTorch GPU unpacker bit-for-bit (236 floats).
void unpack_action_feature_cpu(
    const Action& action,
    const CardCount& hand,
    int32_t group_count,
    float* out) noexcept;

}  // namespace fiend
