#include "fiend/vec_env.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace fiend {

VecEnv::VecEnv(
    int num_envs,
    int num_threads,
    uint64_t seed,
    BiddingMode mode,
    int history_window,
    int max_voluntary_wild,
    bool auto_advance_forced,
    bool auto_reset,
    bool include_oracle,
    bool force_first_bidder_on_passout)
    : num_envs_(num_envs),
      num_threads_(num_threads),
      mode_(mode),
      standard_bid_prob_(mode == BiddingMode::STANDARD ? 1.0f : 0.0f),
      history_window_(history_window),
      max_voluntary_wild_(std::clamp(max_voluntary_wild, 0, 4)),
      auto_advance_forced_(auto_advance_forced),
      auto_reset_(auto_reset),
      include_oracle_(include_oracle),
      force_first_bidder_on_passout_(force_first_bidder_on_passout) {
    if (num_envs_ <= 0) {
        throw std::invalid_argument("VecEnv: num_envs must be positive");
    }
    if (history_window_ < 0) {
        throw std::invalid_argument("VecEnv: history_window must be >= 0");
    }
    if (num_threads_ <= 0) {
        int hc = static_cast<int>(std::thread::hardware_concurrency());
        if (hc <= 0) hc = 4;
        num_threads_ = std::min(hc, num_envs_);
    } else {
        num_threads_ = std::min(num_threads_, num_envs_);
    }

    slots_.resize(num_envs_);
    Rng master_rng(seed);
    for (int i = 0; i < num_envs_; ++i) {
        slots_[i].rng.reseed(master_rng.next_u64());
        slots_[i].state.force_first_bidder_on_passout = force_first_bidder_on_passout_;
        slots_[i].actions.reserve(512);
        slots_[i].local_group_ids.reserve(512);
        slots_[i].local_group_counts.reserve(512);
    }

    if (num_threads_ > 1) {
        workers_.reserve(num_threads_);
        for (int t = 0; t < num_threads_; ++t) {
            workers_.emplace_back([this, t]() {
                uint64_t seen_gen = 0;
                while (true) {
                    std::unique_lock<std::mutex> lk(mtx_);
                    cv_start_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
                    if (stop_) return;
                    seen_gen = generation_;
                    auto job = current_job_;
                    lk.unlock();

                    job(t);

                    lk.lock();
                    if (--pending_workers_ == 0) {
                        cv_done_.notify_one();
                    }
                }
            });
        }
    }
}

VecEnv::~VecEnv() {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }
}

void VecEnv::run_parallel(const std::function<void(int)>& fn) {
    if (num_threads_ <= 1) {
        fn(0);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mtx_);
        current_job_ = fn;
        pending_workers_ = num_threads_;
        ++generation_;
    }
    cv_start_.notify_all();

    std::unique_lock<std::mutex> lk(mtx_);
    cv_done_.wait(lk, [&]() { return pending_workers_ == 0; });
}

BiddingMode VecEnv::sample_episode_mode(Rng& rng) const noexcept {
    if (standard_bid_prob_ <= 0.0f) return BiddingMode::RANDOM;
    if (standard_bid_prob_ >= 1.0f) return BiddingMode::STANDARD;
    const uint32_t threshold = static_cast<uint32_t>(standard_bid_prob_ * 1000000.0f);
    return (rng.next_bound(1000000U) < threshold) ? BiddingMode::STANDARD : BiddingMode::RANDOM;
}

VecStepBatch VecEnv::allocate_batch() const {
    VecStepBatch b;
    b.num_envs = num_envs_;
    b.history_window = history_window_;
    b.include_oracle = include_oracle_;
    b.state_feats.resize(static_cast<size_t>(num_envs_) * STATE_FEAT_DIM, 0.0f);
    if (include_oracle_) {
        b.oracle_feats.resize(static_cast<size_t>(num_envs_) * ORACLE_FEAT_DIM, 0.0f);
    }
    b.bid_feats.resize(static_cast<size_t>(num_envs_) * BID_FEAT_DIM, 0.0f);
    b.phases.resize(num_envs_, static_cast<uint8_t>(Phase::PLAYING));
    b.legal_bid_masks.resize(static_cast<size_t>(num_envs_) * 4, 0);
    b.history_raw.resize(static_cast<size_t>(num_envs_) * history_window_ * HISTORY_ENTRY_BYTES, 0);
    b.history_lens.resize(num_envs_, 0);
    b.hands.resize(static_cast<size_t>(num_envs_) * NUM_RANKS, 0);
    b.hand_counts.resize(static_cast<size_t>(num_envs_) * NUM_PLAYERS, 0);
    b.current_players.resize(num_envs_, 0);
    b.landlords.resize(num_envs_, -1);
    b.relative_seats.resize(num_envs_, 0);
    b.last_players.resize(num_envs_, -1);
    b.last_moves.resize(static_cast<size_t>(num_envs_) * 4, 0);
    b.offsets.resize(static_cast<size_t>(num_envs_) + 1, 0);
    b.num_logic_groups.resize(num_envs_, 0);
    b.dones.resize(num_envs_, 0);
    b.redealed.resize(num_envs_, 0);
    b.rewards.resize(static_cast<size_t>(num_envs_) * NUM_PLAYERS, 0);
    b.terminal_landlords.resize(num_envs_, -1);
    b.terminal_winner_teams.resize(num_envs_, 0);
    b.terminal_bids.resize(num_envs_, 0);
    b.forced_steps.resize(num_envs_, 0);
    return b;
}

void VecEnv::prepare_slot_actions_and_groups(EnvSlot& slot, int32_t& forced_counter) {
    // 1. Auto-advance forced bids (w >= 2 => unique legal bid is 3) during Phase::BIDDING.
    while (!slot.state.done && slot.state.phase == Phase::BIDDING) {
        auto lb = slot.state.legal_bids();
        if (auto_advance_forced_ && lb.size() == 1) {
            slot.state.step_bid(lb[0]);
            ++forced_counter;
            continue;
        }
        break;
    }

    // 2. Advance forced play moves (|A| == 1) until reaching |A| >= 2 or done.
    while (!slot.state.done && slot.state.phase == Phase::PLAYING) {
        slot.state.legal_actions(slot.actions, slot.scratch, max_voluntary_wild_);
        if (auto_advance_forced_ && slot.actions.size() == 1) {
            slot.state.step_play(slot.actions[0], /*validate=*/false);
            ++forced_counter;
            continue;
        }
        break;
    }

    if (slot.state.done || slot.state.phase != Phase::PLAYING) {
        slot.actions.clear();
        slot.num_groups = 0;
        slot.local_group_ids.clear();
        slot.local_group_counts.clear();
        return;
    }

    // Linear scan over contiguously grouped M_logic to compute local group IDs and group counts.
    const size_t n = slot.actions.size();
    slot.local_group_ids.resize(n);
    slot.local_group_counts.resize(n);

    int32_t g = 0;
    size_t i = 0;
    while (i < n) {
        const Move& cur_logic = slot.actions[i].logic;
        size_t j = i + 1;
        while (j < n && slot.actions[j].logic == cur_logic) {
            ++j;
        }
        const int32_t cnt = static_cast<int32_t>(j - i);
        for (size_t k = i; k < j; ++k) {
            slot.local_group_ids[k] = g;
            slot.local_group_counts[k] = cnt;
        }
        ++g;
        i = j;
    }
    slot.num_groups = g;
}

void VecEnv::encode_slot(int i, VecStepBatch& batch) {
    const EnvSlot& slot = slots_[i];
    const GameState& st = slot.state;

    batch.phases[i] = static_cast<uint8_t>(st.phase);
    if (st.phase == Phase::BIDDING && !st.done) {
        float* bf_ptr = batch.bid_feats.data() + static_cast<size_t>(i) * BID_FEAT_DIM;
        encode_bidding_feature(st, bf_ptr);
        auto lb = st.legal_bids();
        uint8_t* mask_ptr = batch.legal_bid_masks.data() + static_cast<size_t>(i) * 4;
        for (int8_t b : lb) {
            if (b >= 0 && b < 4) mask_ptr[b] = 1;
        }
    }

    float* s_ptr = batch.state_feats.data() + static_cast<size_t>(i) * STATE_FEAT_DIM;
    encode_state_feature(st, s_ptr);
    if (include_oracle_) {
        float* o_ptr = batch.oracle_feats.data() + static_cast<size_t>(i) * ORACLE_FEAT_DIM;
        encode_oracle_feature(st, o_ptr, s_ptr);
    }

    if (history_window_ > 0) {
        uint8_t* h_ptr = batch.history_raw.data() +
                         static_cast<size_t>(i) * history_window_ * HISTORY_ENTRY_BYTES;
        batch.history_lens[i] = encode_history_raw(st, h_ptr, history_window_);
    }

    const int p = st.current_player;
    std::memcpy(batch.hands.data() + static_cast<size_t>(i) * NUM_RANKS,
                st.hands[p].data(), NUM_RANKS);
    for (int q = 0; q < NUM_PLAYERS; ++q) {
        batch.hand_counts[static_cast<size_t>(i) * NUM_PLAYERS + q] =
            static_cast<uint8_t>(total_cards(st.hands[q]));
    }
    batch.current_players[i] = st.current_player;
    batch.landlords[i] = st.landlord;
    batch.relative_seats[i] = (st.landlord >= 0)
        ? static_cast<int8_t>((p - st.landlord + NUM_PLAYERS) % NUM_PLAYERS)
        : 0;
    batch.last_players[i] = st.last_player;
    std::memcpy(batch.last_moves.data() + static_cast<size_t>(i) * 4, &st.last_move, 4);
    batch.num_logic_groups[i] = slot.num_groups;
}

void VecEnv::pack_ragged_actions(VecStepBatch& batch) {
    int32_t act_off = 0;
    int32_t grp_off = 0;
    std::vector<int32_t> group_offsets(static_cast<size_t>(num_envs_) + 1, 0);

    for (int i = 0; i < num_envs_; ++i) {
        batch.offsets[i] = act_off;
        group_offsets[i] = grp_off;
        act_off += static_cast<int32_t>(slots_[i].actions.size());
        grp_off += slots_[i].num_groups;
    }
    batch.offsets[num_envs_] = act_off;
    group_offsets[num_envs_] = grp_off;
    batch.total_actions = act_off;
    batch.total_groups = grp_off;

    batch.raw_actions.resize(static_cast<size_t>(act_off) * ACTION_BYTES);
    batch.env_ids.resize(act_off);
    batch.logic_group_ids.resize(act_off);
    batch.action_group_counts.resize(act_off);
    batch.group_env_ids.resize(grp_off);

    for (int i = 0; i < num_envs_; ++i) {
        const auto& slot = slots_[i];
        const int32_t a0 = batch.offsets[i];
        const int32_t n = static_cast<int32_t>(slot.actions.size());
        const int32_t g0 = group_offsets[i];
        if (n > 0) {
            std::memcpy(batch.raw_actions.data() + static_cast<size_t>(a0) * ACTION_BYTES,
                        slot.actions.data(),
                        static_cast<size_t>(n) * ACTION_BYTES);
            for (int32_t k = 0; k < n; ++k) {
                batch.env_ids[a0 + k] = i;
                batch.logic_group_ids[a0 + k] = g0 + slot.local_group_ids[k];
                batch.action_group_counts[a0 + k] = slot.local_group_counts[k];
            }
            for (int32_t g = 0; g < slot.num_groups; ++g) {
                batch.group_env_ids[g0 + g] = i;
            }
        }
    }
}

VecStepBatch VecEnv::reset() {
    VecStepBatch batch = allocate_batch();

    run_parallel([&](int tid) {
        const int start = (num_envs_ * tid) / num_threads_;
        const int end = (num_envs_ * (tid + 1)) / num_threads_;
        for (int i = start; i < end; ++i) {
            auto& slot = slots_[i];
            slot.state.reset_with_rng(slot.rng, sample_episode_mode(slot.rng));
            int32_t forced = 0;
            prepare_slot_actions_and_groups(slot, forced);
            batch.forced_steps[i] = forced;
            encode_slot(i, batch);
        }
    });

    pack_ragged_actions(batch);
    return batch;
}

VecStepBatch VecEnv::reset_with_seeds(const std::vector<uint64_t>& seeds) {
    if (static_cast<int>(seeds.size()) != num_envs_) {
        throw std::invalid_argument("VecEnv::reset_with_seeds: seeds.size() != num_envs");
    }
    VecStepBatch batch = allocate_batch();

    run_parallel([&](int tid) {
        const int start = (num_envs_ * tid) / num_threads_;
        const int end = (num_envs_ * (tid + 1)) / num_threads_;
        for (int i = start; i < end; ++i) {
            auto& slot = slots_[i];
            slot.state.reset(seeds[i], mode_);
            int32_t forced = 0;
            prepare_slot_actions_and_groups(slot, forced);
            batch.forced_steps[i] = forced;
            encode_slot(i, batch);
        }
    });

    pack_ragged_actions(batch);
    return batch;
}

VecStepBatch VecEnv::step(const int32_t* action_indices, size_t count) {
    if (static_cast<int>(count) != num_envs_) {
        throw std::invalid_argument("VecEnv::step: action_indices.size() != num_envs");
    }

    // Validate indices before entering worker threads so exceptions never cross thread boundaries
    for (int i = 0; i < num_envs_; ++i) {
        if (!slots_[i].state.done) {
            const int32_t idx = action_indices[i];
            if (slots_[i].state.phase == Phase::BIDDING) {
                auto lb = slots_[i].state.legal_bids();
                if (std::find(lb.begin(), lb.end(), static_cast<int8_t>(idx)) == lb.end()) {
                    throw std::out_of_range(
                        "VecEnv::step: invalid bid " + std::to_string(idx) +
                        " for env " + std::to_string(i));
                }
            } else {
                if (idx < 0 || static_cast<size_t>(idx) >= slots_[i].actions.size()) {
                    throw std::out_of_range(
                        "VecEnv::step: invalid action index " + std::to_string(idx) +
                        " for env " + std::to_string(i) +
                        " (num_actions=" + std::to_string(slots_[i].actions.size()) + ")");
                }
            }
        }
    }

    VecStepBatch batch = allocate_batch();

    run_parallel([&](int tid) {
        const int start = (num_envs_ * tid) / num_threads_;
        const int end = (num_envs_ * (tid + 1)) / num_threads_;
        for (int i = start; i < end; ++i) {
            auto& slot = slots_[i];
            if (slot.state.done) {
                // Only reachable when auto_reset_ == false
                batch.dones[i] = 1;
                auto rews = slot.state.rewards();
                for (int p = 0; p < NUM_PLAYERS; ++p) {
                    batch.rewards[static_cast<size_t>(i) * NUM_PLAYERS + p] = rews[p];
                }
                batch.terminal_landlords[i] = slot.state.landlord;
                batch.terminal_winner_teams[i] = static_cast<uint8_t>(slot.state.winner_team);
                batch.terminal_bids[i] = slot.state.highest_bid;
                encode_slot(i, batch);
                continue;
            }

            const uint32_t prev_redeals = slot.state.redeal_count;
            if (slot.state.phase == Phase::BIDDING) {
                slot.state.step_bid(action_indices[i]);
            } else {
                const Action chosen = slot.actions[action_indices[i]];
                slot.state.step_play(chosen, /*validate=*/false);
            }

            int32_t forced = 0;
            prepare_slot_actions_and_groups(slot, forced);
            batch.forced_steps[i] = forced;
            if (slot.state.redeal_count > prev_redeals) {
                batch.redealed[i] = 1;
            }

            if (slot.state.done) {
                batch.dones[i] = 1;
                auto rews = slot.state.rewards();
                for (int p = 0; p < NUM_PLAYERS; ++p) {
                    batch.rewards[static_cast<size_t>(i) * NUM_PLAYERS + p] = rews[p];
                }
                batch.terminal_landlords[i] = slot.state.landlord;
                batch.terminal_winner_teams[i] = static_cast<uint8_t>(slot.state.winner_team);
                batch.terminal_bids[i] = slot.state.highest_bid;

                if (auto_reset_) {
                    slot.state.reset_with_rng(slot.rng, sample_episode_mode(slot.rng));
                    int32_t next_forced = 0;
                    prepare_slot_actions_and_groups(slot, next_forced);
                    batch.forced_steps[i] += next_forced;
                }
            }

            encode_slot(i, batch);
        }
    });

    pack_ragged_actions(batch);
    return batch;
}

}  // namespace fiend
