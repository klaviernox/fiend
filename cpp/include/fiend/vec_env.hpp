#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "fiend/encoder.hpp"
#include "fiend/game_state.hpp"
#include "fiend/move_gen.hpp"
#include "fiend/types.hpp"

namespace fiend {

struct VecStepBatch {
    int num_envs = 0;
    int history_window = 24;
    bool include_oracle = true;
    int total_actions = 0;
    int total_groups = 0;

    std::vector<float> state_feats;             // [B * STATE_FEAT_DIM]
    std::vector<float> oracle_feats;            // [B * ORACLE_FEAT_DIM] if include_oracle else empty
    std::vector<float> bid_feats;               // [B * BID_FEAT_DIM]
    std::vector<uint8_t> phases;                // [B] (0=BIDDING, 1=PLAYING)
    std::vector<uint8_t> legal_bid_masks;       // [B * 4] (1 if bid b in {0..3} legal in BIDDING)
    std::vector<uint8_t> history_raw;           // [B * L * HISTORY_ENTRY_BYTES]
    std::vector<int32_t> history_lens;          // [B]
    std::vector<uint8_t> hands;                 // [B * 15]
    std::vector<uint8_t> hand_counts;           // [B * 4]
    std::vector<int8_t> current_players;        // [B]
    std::vector<int8_t> landlords;              // [B]
    std::vector<int8_t> relative_seats;         // [B] (0=LL, 1=Down, 2=Across, 3=Up)
    std::vector<int8_t> last_players;           // [B]
    std::vector<uint8_t> last_moves;            // [B * 4]
    std::vector<uint8_t> raw_actions;           // [total_actions * 20]
    std::vector<int32_t> env_ids;               // [total_actions]
    std::vector<int32_t> offsets;               // [B + 1]
    std::vector<int32_t> logic_group_ids;       // [total_actions]
    std::vector<int32_t> action_group_counts;   // [total_actions]
    std::vector<int32_t> group_env_ids;         // [total_groups]
    std::vector<int32_t> num_logic_groups;      // [B]
    std::vector<uint8_t> dones;                 // [B]
    std::vector<uint8_t> redealed;              // [B] (1 if pass-out redeal occurred during this step)
    std::vector<int32_t> rewards;               // [B * 4]
    std::vector<int8_t> terminal_landlords;     // [B]
    std::vector<uint8_t> terminal_winner_teams; // [B]
    std::vector<int8_t> terminal_bids;          // [B]
    std::vector<int32_t> forced_steps;          // [B]
};

class VecEnv {
public:
    VecEnv(
        int num_envs,
        int num_threads = 0,
        uint64_t seed = 42,
        BiddingMode mode = BiddingMode::RANDOM,
        int history_window = 24,
        int max_voluntary_wild = 4,
        bool auto_advance_forced = true,
        bool auto_reset = true,
        bool include_oracle = true,
        bool force_first_bidder_on_passout = true);

    ~VecEnv();

    VecEnv(const VecEnv&) = delete;
    VecEnv& operator=(const VecEnv&) = delete;

    // Reset all environments using their internal independent RNG streams.
    VecStepBatch reset();

    // Reset all environments with explicit per-env seeds (length == num_envs).
    // Ideal for deterministic Duplicate Deal evaluation.
    VecStepBatch reset_with_seeds(const std::vector<uint64_t>& seeds);

    // Step all active environments by selecting cached_actions[action_indices[i]].
    // If auto_reset == false and env i is already done, action_indices[i] is ignored.
    VecStepBatch step(const int32_t* action_indices, size_t count);
    VecStepBatch step(const std::vector<int32_t>& action_indices) {
        return step(action_indices.data(), action_indices.size());
    }

    int num_envs() const noexcept { return num_envs_; }
    int num_threads() const noexcept { return num_threads_; }
    int history_window() const noexcept { return history_window_; }
    int max_voluntary_wild() const noexcept { return max_voluntary_wild_; }
    bool include_oracle() const noexcept { return include_oracle_; }

    void set_max_voluntary_wild(int v) noexcept {
        max_voluntary_wild_ = (v < 0) ? 0 : ((v > 4) ? 4 : v);
    }

    // Probability [0.0, 1.0] that a newly reset episode uses BiddingMode::STANDARD (else RANDOM).
    // Enables smooth M3->M4 distribution annealing without recreating VecEnv.
    void set_standard_bid_prob(float prob) noexcept {
        standard_bid_prob_ = (prob < 0.0f) ? 0.0f : ((prob > 1.0f) ? 1.0f : prob);
    }
    float standard_bid_prob() const noexcept { return standard_bid_prob_; }

    void set_force_first_bidder_on_passout(bool enable) noexcept {
        force_first_bidder_on_passout_ = enable;
        for (auto& sl : slots_) {
            sl.state.force_first_bidder_on_passout = enable;
        }
    }
    bool force_first_bidder_on_passout() const noexcept { return force_first_bidder_on_passout_; }

    // Access read-only state for debugging/testing.
    const GameState& state(int env_idx) const { return slots_.at(env_idx).state; }

private:
    struct EnvSlot {
        GameState state;
        Rng rng;
        MoveGenScratch scratch;
        std::vector<Action> actions;
        int32_t num_groups = 0;
        std::vector<int32_t> local_group_ids;
        std::vector<int32_t> local_group_counts;
    };

    int num_envs_;
    int num_threads_;
    BiddingMode mode_;
    float standard_bid_prob_;
    int history_window_;
    int max_voluntary_wild_;
    bool auto_advance_forced_;
    bool auto_reset_;
    bool include_oracle_;
    bool force_first_bidder_on_passout_;

    std::vector<EnvSlot> slots_;

    // Lightweight persistent worker pool (active only when num_threads_ > 1)
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::function<void(int)> current_job_;
    uint64_t generation_ = 0;
    int pending_workers_ = 0;
    bool stop_ = false;

    BiddingMode sample_episode_mode(Rng& rng) const noexcept;
    void run_parallel(const std::function<void(int)>& fn);
    void prepare_slot_actions_and_groups(EnvSlot& slot, int32_t& forced_counter);
    void encode_slot(int i, VecStepBatch& batch);
    void pack_ragged_actions(VecStepBatch& batch);
    VecStepBatch allocate_batch() const;
};

}  // namespace fiend
