#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "fiend/move_gen.hpp"
#include "fiend/types.hpp"

namespace fiend {

enum class Phase : uint8_t {
    BIDDING = 0,
    PLAYING = 1,
};

enum class BiddingMode : uint8_t {
    STANDARD = 0,
    RANDOM = 1,
};

enum class WinnerTeam : uint8_t {
    NONE = 0,
    LANDLORD = 1,
    PEASANTS = 2,
};

struct HistoryEntry {
    int8_t player = -1;
    Action action{};
};

// Fast deterministic PRNG (xoshiro256**)
struct Rng {
    uint64_t s[4]{};

    explicit Rng(uint64_t seed = 0x9e3779b97f4a7c15ULL) { reseed(seed); }

    void reseed(uint64_t seed) noexcept {
        uint64_t z = seed;
        for (int i = 0; i < 4; ++i) {
            z += 0x9e3779b97f4a7c15ULL;
            uint64_t x = z;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            s[i] = x ^ (x >> 31);
        }
    }

    uint64_t next_u64() noexcept {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    uint32_t next_bound(uint32_t bound) noexcept {
        // Lemire's fast unbiased bounded random
        return static_cast<uint32_t>((static_cast<uint64_t>(static_cast<uint32_t>(next_u64())) * bound) >> 32);
    }

private:
    static inline uint64_t rotl(uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }
};

class GameState {
public:
    Phase phase = Phase::PLAYING;
    BiddingMode bidding_mode = BiddingMode::RANDOM;
    std::array<CardCount, NUM_PLAYERS> hands{};
    CardCount bottom_cards{};
    int8_t highest_bid = 0;
    int8_t highest_bidder = -1;
    int8_t bidding_turns = 0;
    int8_t first_bidder = 0;
    std::array<int8_t, NUM_PLAYERS> bids{-1, -1, -1, -1};
    int8_t landlord = -1;
    int8_t current_player = 0;
    Move last_move{};
    int8_t last_player = -1;
    int8_t pass_count = 0;
    std::array<CardCount, NUM_PLAYERS> played_cards{};
    // Public negative-information tracking across the full game (MoveType 1..8 -> cat 0..7):
    // passed_min_strength[p][cat]: smallest rank (0..14) or bomb length (4..12) passed by player p (255 = never)
    // passed_counts[p][cat]: number of times player p passed on category cat
    static constexpr int NUM_PASS_CATS = 8;
    std::array<std::array<uint8_t, NUM_PASS_CATS>, NUM_PLAYERS> passed_min_strength{};
    std::array<std::array<uint8_t, NUM_PASS_CATS>, NUM_PLAYERS> passed_counts{};
    std::vector<HistoryEntry> history;
    bool done = false;
    WinnerTeam winner_team = WinnerTeam::NONE;
    int8_t winner_player = -1;
    uint32_t redeal_count = 0;
    // Web-game Ningbo Doudizhu rule (default true): if all 4 players bid 0, first_bidder
    // becomes 1-pt landlord immediately instead of redealing.
    bool force_first_bidder_on_passout = true;

    GameState() = default;

    // Reset and deal a new game.
    // first_bidder_override in [0..3] pins first bidder; -1 chooses randomly.
    void reset(
        uint64_t seed,
        BiddingMode mode = BiddingMode::RANDOM,
        int first_bidder_override = -1);

    // Reset using an external Rng (useful for high-throughput simulations).
    void reset_with_rng(
        Rng& rng,
        BiddingMode mode = BiddingMode::RANDOM,
        int first_bidder_override = -1);

    // Initialize a custom playing state (e.g., for endgame puzzles or CLI replay).
    // If custom_played is omitted, distributes missing cards across players by their
    // initial hand quotas (33 for landlord, 25 for peasants) while preserving unplayed
    // bottom-card hard constraints.
    void setup_custom_playing(
        const std::array<CardCount, NUM_PLAYERS>& custom_hands,
        const CardCount& custom_bottom,
        int landlord_idx,
        int current_player_idx,
        const Move& desktop_last_move = Move{},
        int desktop_last_player = -1,
        int desktop_pass_count = 0,
        int bid_val = 1,
        const std::optional<std::array<CardCount, NUM_PLAYERS>>& custom_played = std::nullopt);

    // Initialize an imperfect-information live observer state during Phase::BIDDING.
    // Only `hands[my_seat]` is real; other hands + bottom are arbitrary conservation-valid placeholders.
    void setup_live_bidding(
        int my_seat,
        const CardCount& my_hand,
        int first_bidder_idx,
        const std::array<int8_t, NUM_PLAYERS>& seat_bids,
        int turns_taken,
        int cur_highest_bid,
        int cur_highest_bidder);

    // Initialize an imperfect-information live observer state during Phase::PLAYING.
    // Only `hands[my_seat]` is real; other seats receive conservation-valid placeholder hands matching
    // exact `rem_counts[q]`. Full `bids`, `played_cards`, `history`, and pass negative-info are restored
    // identically to simulated play so `encode_state_feature` and `RolloutBatch` are bit-for-bit exact.
    void setup_live_playing(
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
        const std::vector<Action>& hist_actions);

    // Legal bids during Phase::BIDDING (returns 1..4 elements from {0, 1, 2, 3}).
    std::vector<int8_t> legal_bids() const;

    // Apply a bid in Phase::BIDDING. Automatically redeals on all-zero pass-out.
    // Returns false if bid is illegal or phase != BIDDING.
    bool step_bid(int bid);

    // Generate all legal actions for current_player during Phase::PLAYING.
    void legal_actions(
        std::vector<Action>& out,
        MoveGenScratch& scratch,
        int max_voluntary_wild = 4) const;
    std::vector<Action> legal_actions(int max_voluntary_wild = 4) const;

    // Apply an action during Phase::PLAYING.
    // If validate == true, checks full legality before applying.
    bool step_play(const Action& action, bool validate = true);

    // 4-player zero-sum terminal rewards (+3M / -M or -3M / +M; 0 if not done).
    std::array<int, NUM_PLAYERS> rewards() const noexcept;

    // Sanity invariant check: sum of all hands + all played_cards (+ bottom_cards if bidding) == MAX_COUNTS.
    bool check_card_conservation() const noexcept;

private:
    Rng internal_rng_{};

    void deal_cards(Rng& rng, int first_bidder_override);
    void finalize_landlord(int8_t ll, int8_t bid_val);
};

}  // namespace fiend
