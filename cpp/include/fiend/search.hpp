#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "fiend/encoder.hpp"
#include "fiend/game_state.hpp"
#include "fiend/move_gen.hpp"
#include "fiend/types.hpp"

namespace fiend {

// Sample `num_worlds` exact-count opponent hand completions (for rel opponents 1, 2, 3)
// weighted by BeliefNet/AuxHead ownership_probs [15][3] (row-major 45 floats), optional
// per-opponent joker upper bounds `max_wild_cap` (enforcing "w>=2 must bid 3"), and optional
// calibrated `bomb_probs_3x13` (row-major [3][13], P(y[j,r] >= 4)) for bomb-cluster preservation.
// Guarantees 100% card conservation and exact hand sizes in a single zero-rejection pass.
std::vector<std::array<CardCount, 3>> sample_belief_worlds(
    const CardCount& unseen,
    const std::array<uint8_t, 3>& opp_counts,
    const float* ownership_probs_15x3,
    int num_worlds,
    uint64_t seed,
    const std::array<uint8_t, 3>* max_wild_cap = nullptr,
    const float* bomb_probs_3x13 = nullptr,
    const CardCount* locked_ll_cards = nullptr,
    int ll_opp_slot = -1);

struct RolloutObsBatch {
    int num_worlds = 0;
    int history_window = 24;
    int total_actions = 0;

    std::vector<float> state_feats;        // [M * STATE_FEAT_DIM]
    std::vector<float> oracle_feats;       // [M * ORACLE_FEAT_DIM]
    std::vector<uint8_t> history_raw;      // [M * L * HISTORY_ENTRY_BYTES]
    std::vector<int32_t> history_lens;     // [M]
    std::vector<uint8_t> hands;            // [M * 15]
    std::vector<int8_t> relative_seats;    // [M]
    std::vector<uint8_t> raw_actions;      // [total_actions * 20]
    std::vector<int32_t> env_ids;          // [total_actions]
    std::vector<int32_t> offsets;          // [M + 1]
    std::vector<int32_t> action_group_counts; // [total_actions]
    std::vector<uint8_t> dones;            // [M]
    std::vector<uint8_t> winner_teams;     // [M] (0=NONE, 1=LANDLORD, 2=PEASANTS)
};

// Multi-world rollout batch for GPU-batched Belief-Guided Search & Endgame Solving.
// Initializes M = K * W worlds from a root GameState + BeliefNet ownership probs + Top-K candidate actions.
class RolloutBatch {
public:
    RolloutBatch(
        const GameState& root_state,
        const std::vector<Action>& candidate_actions,
        const float* ownership_probs_15x3,
        int num_worlds_per_action,
        uint64_t seed = 42,
        int history_window = 24,
        int max_voluntary_wild = 4,
        int num_threads = 0,
        const float* bomb_probs_3x13 = nullptr);

    // Return current observation batch for all M = K * W worlds.
    RolloutObsBatch observe(bool include_actions = true, bool include_oracle = true);

    // Step all non-done worlds using local action indices [M] (ignored for done worlds).
    // Auto-advances forced moves (|A| == 1) until decision state or terminal.
    RolloutObsBatch step(
        const int32_t* action_indices,
        size_t count,
        bool include_actions = true,
        bool include_oracle = true);

    // Solve all M worlds in parallel with C++ Endgame Alpha-Beta Solver.
    // Returns int8[M]: +1 = Landlord guaranteed win, -1 = Peasants guaranteed win, 0 = unknown (budget hit).
    std::vector<int8_t> solve_endgame_all(int max_nodes = 100000, int max_voluntary_wild = 1);

    int num_candidates() const noexcept { return num_candidates_; }
    int num_worlds_per_action() const noexcept { return num_worlds_per_action_; }
    int total_worlds() const noexcept { return static_cast<int>(states_.size()); }
    int active_count() const noexcept;
    const GameState& state(int idx) const { return states_.at(idx); }

private:
    int num_candidates_;
    int num_worlds_per_action_;
    int history_window_;
    int max_voluntary_wild_;
    int num_threads_;

    std::vector<GameState> states_;
    std::vector<std::vector<Action>> cached_actions_;
    std::vector<std::vector<int32_t>> cached_group_counts_;

    void prepare_world(int idx, MoveGenScratch& scratch);
};

// Exact 2-team zero-sum Alpha-Beta endgame solver with transposition table.
// Returns: +1 (Landlord wins), -1 (Peasants win), 0 (node budget exceeded / unresolved).
struct EndgameSolveResult {
    int8_t outcome = 0;     // +1 = LANDLORD win, -1 = PEASANTS win, 0 = UNKNOWN
    int32_t nodes = 0;      // Visited search nodes
    Action best_action{};   // Best winning move if outcome favors current player
    bool has_best_action = false;
};

EndgameSolveResult solve_endgame_state(
    const GameState& state,
    int max_nodes = 200000,
    int max_voluntary_wild = 1);

// Gracefully stop the reusable static search thread pool (called via Python atexit).
void shutdown_search_thread_pool() noexcept;

}  // namespace fiend
