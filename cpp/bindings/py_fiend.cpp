#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "fiend/encoder.hpp"
#include "fiend/game_state.hpp"
#include "fiend/move_gen.hpp"
#include "fiend/search.hpp"
#include "fiend/types.hpp"
#include "fiend/vec_env.hpp"

namespace nb = nanobind;

namespace {

template <typename T>
nb::ndarray<nb::numpy, T> vec_to_numpy(
    std::vector<T>&& vec,
    std::initializer_list<size_t> shape) {
    auto* heap_vec = new std::vector<T>(std::move(vec));
    nb::capsule owner(heap_vec, [](void* p) noexcept {
        delete static_cast<std::vector<T>*>(p);
    });
    return nb::ndarray<nb::numpy, T>(heap_vec->data(), shape.size(), shape.begin(), owner);
}

nb::dict batch_to_dict(fiend::VecStepBatch&& b) {
    const size_t B = static_cast<size_t>(b.num_envs);
    const size_t L = static_cast<size_t>(b.history_window);
    const size_t N = static_cast<size_t>(b.total_actions);
    const size_t G = static_cast<size_t>(b.total_groups);

    nb::dict d;
    d["state_feats"] = vec_to_numpy(std::move(b.state_feats), {B, static_cast<size_t>(fiend::STATE_FEAT_DIM)});
    if (b.include_oracle) {
        d["oracle_feats"] = vec_to_numpy(std::move(b.oracle_feats), {B, static_cast<size_t>(fiend::ORACLE_FEAT_DIM)});
    } else {
        d["oracle_feats"] = vec_to_numpy(std::vector<float>{}, {0, static_cast<size_t>(fiend::ORACLE_FEAT_DIM)});
    }
    d["bid_feats"] = vec_to_numpy(std::move(b.bid_feats), {B, static_cast<size_t>(fiend::BID_FEAT_DIM)});
    d["phases"] = vec_to_numpy(std::move(b.phases), {B});
    d["legal_bid_masks"] = vec_to_numpy(std::move(b.legal_bid_masks), {B, 4});
    d["history_raw"] = vec_to_numpy(std::move(b.history_raw), {B, L, static_cast<size_t>(fiend::HISTORY_ENTRY_BYTES)});
    d["history_lens"] = vec_to_numpy(std::move(b.history_lens), {B});
    d["hands"] = vec_to_numpy(std::move(b.hands), {B, static_cast<size_t>(fiend::NUM_RANKS)});
    d["hand_counts"] = vec_to_numpy(std::move(b.hand_counts), {B, static_cast<size_t>(fiend::NUM_PLAYERS)});
    d["current_players"] = vec_to_numpy(std::move(b.current_players), {B});
    d["landlords"] = vec_to_numpy(std::move(b.landlords), {B});
    d["relative_seats"] = vec_to_numpy(std::move(b.relative_seats), {B});
    d["last_players"] = vec_to_numpy(std::move(b.last_players), {B});
    d["last_moves"] = vec_to_numpy(std::move(b.last_moves), {B, 4});
    d["raw_actions"] = vec_to_numpy(std::move(b.raw_actions), {N, static_cast<size_t>(fiend::ACTION_BYTES)});
    d["env_ids"] = vec_to_numpy(std::move(b.env_ids), {N});
    d["offsets"] = vec_to_numpy(std::move(b.offsets), {B + 1});
    d["logic_group_ids"] = vec_to_numpy(std::move(b.logic_group_ids), {N});
    d["action_group_counts"] = vec_to_numpy(std::move(b.action_group_counts), {N});
    d["group_env_ids"] = vec_to_numpy(std::move(b.group_env_ids), {G});
    d["num_logic_groups"] = vec_to_numpy(std::move(b.num_logic_groups), {B});
    d["dones"] = vec_to_numpy(std::move(b.dones), {B});
    d["redealed"] = vec_to_numpy(std::move(b.redealed), {B});
    d["rewards"] = vec_to_numpy(std::move(b.rewards), {B, static_cast<size_t>(fiend::NUM_PLAYERS)});
    d["terminal_landlords"] = vec_to_numpy(std::move(b.terminal_landlords), {B});
    d["terminal_winner_teams"] = vec_to_numpy(std::move(b.terminal_winner_teams), {B});
    d["terminal_bids"] = vec_to_numpy(std::move(b.terminal_bids), {B});
    d["forced_steps"] = vec_to_numpy(std::move(b.forced_steps), {B});
    return d;
}

nb::dict rollout_obs_to_dict(fiend::RolloutObsBatch&& b) {
    const size_t M = static_cast<size_t>(b.num_worlds);
    const size_t L = static_cast<size_t>(b.history_window);
    const size_t N = static_cast<size_t>(b.total_actions);

    nb::dict d;
    d["state_feats"] = vec_to_numpy(std::move(b.state_feats), {M, static_cast<size_t>(fiend::STATE_FEAT_DIM)});
    if (!b.oracle_feats.empty()) {
        d["oracle_feats"] = vec_to_numpy(std::move(b.oracle_feats), {M, static_cast<size_t>(fiend::ORACLE_FEAT_DIM)});
    } else {
        d["oracle_feats"] = vec_to_numpy(std::vector<float>{}, {0, static_cast<size_t>(fiend::ORACLE_FEAT_DIM)});
    }
    d["history_raw"] = vec_to_numpy(std::move(b.history_raw), {M, L, static_cast<size_t>(fiend::HISTORY_ENTRY_BYTES)});
    d["history_lens"] = vec_to_numpy(std::move(b.history_lens), {M});
    d["hands"] = vec_to_numpy(std::move(b.hands), {M, static_cast<size_t>(fiend::NUM_RANKS)});
    d["relative_seats"] = vec_to_numpy(std::move(b.relative_seats), {M});
    d["raw_actions"] = vec_to_numpy(std::move(b.raw_actions), {N, static_cast<size_t>(fiend::ACTION_BYTES)});
    d["env_ids"] = vec_to_numpy(std::move(b.env_ids), {N});
    d["offsets"] = vec_to_numpy(std::move(b.offsets), {M + 1});
    d["action_group_counts"] = vec_to_numpy(std::move(b.action_group_counts), {N});
    d["dones"] = vec_to_numpy(std::move(b.dones), {M});
    d["winner_teams"] = vec_to_numpy(std::move(b.winner_teams), {M});
    return d;
}

}  // namespace

NB_MODULE(_fiend_cpp, m) {
    m.doc() = "Fiend C++20 Ningbo Dou Dizhu core engine and vectorized environment";

    m.attr("NUM_PLAYERS") = fiend::NUM_PLAYERS;
    m.attr("NUM_RANKS") = fiend::NUM_RANKS;
    m.attr("NUM_NATURAL_RANKS") = fiend::NUM_NATURAL_RANKS;
    m.attr("RANK_SJ") = fiend::RANK_SJ;
    m.attr("RANK_BJ") = fiend::RANK_BJ;
    m.attr("SEQ_LEN") = fiend::SEQ_LEN;
    m.attr("DECK_SIZE") = fiend::DECK_SIZE;
    m.attr("MAX_COUNTS") = fiend::MAX_COUNTS;
    m.attr("SEQ_TO_RANK") = fiend::SEQ_TO_RANK;
    m.attr("THERMO_DIM") = fiend::THERMO_DIM;
    m.attr("STATE_FEAT_DIM_V1") = fiend::STATE_FEAT_DIM_V1;
    m.attr("STATE_FEAT_DIM") = fiend::STATE_FEAT_DIM;
    m.attr("ORACLE_FEAT_DIM") = fiend::ORACLE_FEAT_DIM;
    m.attr("BID_FEAT_DIM") = fiend::BID_FEAT_DIM;
    m.attr("ACTION_BYTES") = fiend::ACTION_BYTES;
    m.attr("HISTORY_ENTRY_BYTES") = fiend::HISTORY_ENTRY_BYTES;
    m.attr("ACTION_FEAT_DIM") = fiend::ACTION_FEAT_DIM;

    nb::enum_<fiend::MoveType>(m, "MoveType", nb::is_arithmetic())
        .value("PASS", fiend::MoveType::PASS)
        .value("SINGLE", fiend::MoveType::SINGLE)
        .value("PAIR", fiend::MoveType::PAIR)
        .value("TRIPLE", fiend::MoveType::TRIPLE)
        .value("TRIPLE_PAIR", fiend::MoveType::TRIPLE_PAIR)
        .value("PAIR_STRAIGHT", fiend::MoveType::PAIR_STRAIGHT)
        .value("TRIPLE_STRAIGHT", fiend::MoveType::TRIPLE_STRAIGHT)
        .value("BUTTERFLY", fiend::MoveType::BUTTERFLY)
        .value("BOMB", fiend::MoveType::BOMB)
        .value("JOKER_BOMB", fiend::MoveType::JOKER_BOMB)
        .export_values();

    nb::enum_<fiend::Phase>(m, "Phase", nb::is_arithmetic())
        .value("BIDDING", fiend::Phase::BIDDING)
        .value("PLAYING", fiend::Phase::PLAYING)
        .export_values();

    nb::enum_<fiend::BiddingMode>(m, "BiddingMode", nb::is_arithmetic())
        .value("STANDARD", fiend::BiddingMode::STANDARD)
        .value("RANDOM", fiend::BiddingMode::RANDOM)
        .export_values();

    nb::enum_<fiend::WinnerTeam>(m, "WinnerTeam", nb::is_arithmetic())
        .value("NONE", fiend::WinnerTeam::NONE)
        .value("LANDLORD", fiend::WinnerTeam::LANDLORD)
        .value("PEASANTS", fiend::WinnerTeam::PEASANTS)
        .export_values();

    nb::class_<fiend::Move>(m, "Move")
        .def(nb::init<>())
        .def(nb::init<fiend::MoveType, uint8_t, uint8_t, uint8_t>(),
             nb::arg("type"), nb::arg("rank") = 0, nb::arg("length") = 0, nb::arg("pad") = 0)
        .def_rw("type", &fiend::Move::type)
        .def_rw("rank", &fiend::Move::rank)
        .def_rw("length", &fiend::Move::length)
        .def_rw("pad", &fiend::Move::pad)
        .def_rw("voluntary_wild", &fiend::Move::pad)
        .def("is_pass", &fiend::Move::is_pass)
        .def("__eq__", &fiend::Move::operator==)
        .def("__ne__", &fiend::Move::operator!=)
        .def("__repr__", &fiend::move_to_string);

    nb::class_<fiend::Action>(m, "Action")
        .def(nb::init<>())
        .def("__init__", [](fiend::Action* self, const fiend::CardCount& phys, const fiend::Move& logic) {
            new (self) fiend::Action{phys, static_cast<uint8_t>(fiend::total_cards(phys)), logic};
        }, nb::arg("phys"), nb::arg("logic"))
        .def_rw("phys", &fiend::Action::phys)
        .def_rw("total", &fiend::Action::total)
        .def_rw("logic", &fiend::Action::logic)
        .def("__eq__", &fiend::Action::operator==)
        .def("__ne__", &fiend::Action::operator!=)
        .def("__repr__", &fiend::action_to_string);

    nb::class_<fiend::HistoryEntry>(m, "HistoryEntry")
        .def_ro("player", &fiend::HistoryEntry::player)
        .def_ro("action", &fiend::HistoryEntry::action);

    m.def("beats", &fiend::beats, nb::arg("m_new"), nb::arg("m_last"));
    m.def("is_legal_action", &fiend::is_legal_action,
          nb::arg("hand"), nb::arg("last_move"), nb::arg("action"));
    m.def("generate_legal_actions",
          [](const fiend::CardCount& hand, const fiend::Move& last_move, int max_voluntary_wild) {
              std::vector<fiend::Action> out;
              fiend::generate_legal_actions(hand, last_move, out, max_voluntary_wild);
              return out;
          },
          nb::arg("hand"),
          nb::arg("last_move") = fiend::Move{},
          nb::arg("max_voluntary_wild") = 4);

    m.def("unpack_action_feature_cpu",
          [](const fiend::Action& action, const fiend::CardCount& hand, int32_t group_count) {
              std::vector<float> out(fiend::ACTION_FEAT_DIM, 0.0f);
              fiend::unpack_action_feature_cpu(action, hand, group_count, out.data());
              return vec_to_numpy(std::move(out), {static_cast<size_t>(fiend::ACTION_FEAT_DIM)});
          },
          nb::arg("action"), nb::arg("hand"), nb::arg("group_count") = 1);

    m.def("encode_state_feature",
          [](const fiend::GameState& st) {
              std::vector<float> out(fiend::STATE_FEAT_DIM, 0.0f);
              fiend::encode_state_feature(st, out.data());
              return vec_to_numpy(std::move(out), {static_cast<size_t>(fiend::STATE_FEAT_DIM)});
          },
          nb::arg("state"));

    m.def("encode_oracle_feature",
          [](const fiend::GameState& st) {
              std::vector<float> out(fiend::ORACLE_FEAT_DIM, 0.0f);
              fiend::encode_oracle_feature(st, out.data());
              return vec_to_numpy(std::move(out), {static_cast<size_t>(fiend::ORACLE_FEAT_DIM)});
          },
          nb::arg("state"));

    m.def("encode_bidding_feature",
          [](const fiend::GameState& st) {
              std::vector<float> out(fiend::BID_FEAT_DIM, 0.0f);
              fiend::encode_bidding_feature(st, out.data());
              return vec_to_numpy(std::move(out), {static_cast<size_t>(fiend::BID_FEAT_DIM)});
          },
          nb::arg("state"));

    m.def("encode_history_raw",
          [](const fiend::GameState& st, int history_window) {
              std::vector<uint8_t> out(static_cast<size_t>(history_window) * fiend::HISTORY_ENTRY_BYTES, 0);
              int32_t valid_len = fiend::encode_history_raw(st, out.data(), history_window);
              return nb::make_tuple(
                  vec_to_numpy(std::move(out), {static_cast<size_t>(history_window), static_cast<size_t>(fiend::HISTORY_ENTRY_BYTES)}),
                  valid_len);
          },
          nb::arg("state"), nb::arg("history_window") = 24);

    nb::class_<fiend::GameState>(m, "GameState")
        .def(nb::init<>())
        .def_ro("phase", &fiend::GameState::phase)
        .def_ro("bidding_mode", &fiend::GameState::bidding_mode)
        .def_ro("hands", &fiend::GameState::hands)
        .def_ro("bottom_cards", &fiend::GameState::bottom_cards)
        .def_ro("highest_bid", &fiend::GameState::highest_bid)
        .def_ro("highest_bidder", &fiend::GameState::highest_bidder)
        .def_ro("bidding_turns", &fiend::GameState::bidding_turns)
        .def_ro("first_bidder", &fiend::GameState::first_bidder)
        .def_ro("bids", &fiend::GameState::bids)
        .def_ro("landlord", &fiend::GameState::landlord)
        .def_ro("current_player", &fiend::GameState::current_player)
        .def_ro("last_move", &fiend::GameState::last_move)
        .def_ro("last_player", &fiend::GameState::last_player)
        .def_ro("pass_count", &fiend::GameState::pass_count)
        .def_ro("played_cards", &fiend::GameState::played_cards)
        .def_ro("history", &fiend::GameState::history)
        .def_ro("done", &fiend::GameState::done)
        .def_ro("winner_team", &fiend::GameState::winner_team)
        .def_ro("winner_player", &fiend::GameState::winner_player)
        .def_ro("redeal_count", &fiend::GameState::redeal_count)
        .def_rw("force_first_bidder_on_passout", &fiend::GameState::force_first_bidder_on_passout)
        .def("reset", &fiend::GameState::reset,
             nb::arg("seed"),
             nb::arg("mode") = fiend::BiddingMode::RANDOM,
             nb::arg("first_bidder_override") = -1)
        .def("setup_custom_playing", &fiend::GameState::setup_custom_playing,
             nb::arg("hands"),
             nb::arg("bottom_cards"),
             nb::arg("landlord"),
             nb::arg("current_player"),
             nb::arg("last_move") = fiend::Move{},
             nb::arg("last_player") = -1,
             nb::arg("pass_count") = 0,
             nb::arg("bid_val") = 1,
             nb::arg("played_cards") = std::nullopt)
        .def("setup_live_bidding", &fiend::GameState::setup_live_bidding,
             nb::arg("my_seat"),
             nb::arg("my_hand"),
             nb::arg("first_bidder"),
             nb::arg("bids"),
             nb::arg("bidding_turns"),
             nb::arg("highest_bid"),
             nb::arg("highest_bidder"))
        .def("setup_live_playing", &fiend::GameState::setup_live_playing,
             nb::arg("my_seat"),
             nb::arg("my_hand"),
             nb::arg("rem_counts"),
             nb::arg("bottom_cards"),
             nb::arg("landlord"),
             nb::arg("bid_val"),
             nb::arg("bids"),
             nb::arg("played_cards"),
             nb::arg("current_player"),
             nb::arg("last_move"),
             nb::arg("last_player"),
             nb::arg("pass_count"),
             nb::arg("hist_players"),
             nb::arg("hist_actions"))
        .def("legal_bids", &fiend::GameState::legal_bids)
        .def("step_bid", &fiend::GameState::step_bid, nb::arg("bid"))
        .def("legal_actions", [](const fiend::GameState& st, int max_voluntary_wild) {
            return st.legal_actions(max_voluntary_wild);
        }, nb::arg("max_voluntary_wild") = 4)
        .def("step_play", &fiend::GameState::step_play,
             nb::arg("action"), nb::arg("validate") = true)
        .def("rewards", &fiend::GameState::rewards)
        .def("check_card_conservation", &fiend::GameState::check_card_conservation);

    nb::class_<fiend::VecEnv>(m, "VecEnv")
        .def(nb::init<int, int, uint64_t, fiend::BiddingMode, int, int, bool, bool, bool, bool>(),
             nb::arg("num_envs"),
             nb::arg("num_threads") = 0,
             nb::arg("seed") = 42,
             nb::arg("mode") = fiend::BiddingMode::RANDOM,
             nb::arg("history_window") = 24,
             nb::arg("max_voluntary_wild") = 4,
             nb::arg("auto_advance_forced") = true,
             nb::arg("auto_reset") = true,
             nb::arg("include_oracle") = true,
             nb::arg("force_first_bidder_on_passout") = true)
        .def_prop_ro("num_envs", &fiend::VecEnv::num_envs)
        .def_prop_ro("num_threads", &fiend::VecEnv::num_threads)
        .def_prop_ro("history_window", &fiend::VecEnv::history_window)
        .def_prop_ro("max_voluntary_wild", &fiend::VecEnv::max_voluntary_wild)
        .def_prop_ro("include_oracle", &fiend::VecEnv::include_oracle)
        .def("set_max_voluntary_wild", &fiend::VecEnv::set_max_voluntary_wild, nb::arg("value"))
        .def("set_standard_bid_prob", &fiend::VecEnv::set_standard_bid_prob, nb::arg("prob"))
        .def_prop_ro("standard_bid_prob", &fiend::VecEnv::standard_bid_prob)
        .def("set_force_first_bidder_on_passout", &fiend::VecEnv::set_force_first_bidder_on_passout, nb::arg("enable"))
        .def_prop_ro("force_first_bidder_on_passout", &fiend::VecEnv::force_first_bidder_on_passout)
        .def("reset", [](fiend::VecEnv& self) {
            fiend::VecStepBatch batch;
            {
                nb::gil_scoped_release release;
                batch = self.reset();
            }
            return batch_to_dict(std::move(batch));
        })
        .def("reset_with_seeds", [](fiend::VecEnv& self, const std::vector<uint64_t>& seeds) {
            fiend::VecStepBatch batch;
            {
                nb::gil_scoped_release release;
                batch = self.reset_with_seeds(seeds);
            }
            return batch_to_dict(std::move(batch));
        }, nb::arg("seeds"))
        .def("step", [](fiend::VecEnv& self,
                        nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> action_indices) {
            const int32_t* ptr = action_indices.data();
            const size_t n = action_indices.shape(0);
            fiend::VecStepBatch batch;
            {
                nb::gil_scoped_release release;
                batch = self.step(ptr, n);
            }
            return batch_to_dict(std::move(batch));
        }, nb::arg("action_indices"))
        .def("step", [](fiend::VecEnv& self, const std::vector<int32_t>& action_indices) {
            fiend::VecStepBatch batch;
            {
                nb::gil_scoped_release release;
                batch = self.step(action_indices);
            }
            return batch_to_dict(std::move(batch));
        }, nb::arg("action_indices"))
        .def("state", &fiend::VecEnv::state, nb::arg("env_idx"), nb::rv_policy::reference_internal);

    // Search & Belief Determinizer bindings
    m.def("sample_belief_worlds",
          [](const fiend::CardCount& unseen,
             const std::array<uint8_t, 3>& opp_counts,
             std::optional<nb::ndarray<const float, nb::shape<15, 3>, nb::c_contig, nb::device::cpu>> ownership_probs,
             int num_worlds,
             uint64_t seed,
             std::optional<std::array<uint8_t, 3>> max_wild_cap,
             std::optional<nb::ndarray<const float, nb::shape<3, 13>, nb::c_contig, nb::device::cpu>> bomb_probs) {
              const float* p_ptr = ownership_probs.has_value() ? ownership_probs->data() : nullptr;
              const std::array<uint8_t, 3>* w_ptr = max_wild_cap.has_value() ? &(*max_wild_cap) : nullptr;
              const float* b_ptr = bomb_probs.has_value() ? bomb_probs->data() : nullptr;
              auto worlds = fiend::sample_belief_worlds(unseen, opp_counts, p_ptr, num_worlds, seed, w_ptr, b_ptr);
              std::vector<uint8_t> flat(static_cast<size_t>(worlds.size()) * 3 * fiend::NUM_RANKS);
              for (size_t w = 0; w < worlds.size(); ++w) {
                  for (size_t j = 0; j < 3; ++j) {
                      std::memcpy(
                          flat.data() + (w * 3 + j) * fiend::NUM_RANKS,
                          worlds[w][j].data(),
                          fiend::NUM_RANKS);
                  }
              }
              return vec_to_numpy(std::move(flat), {worlds.size(), 3, static_cast<size_t>(fiend::NUM_RANKS)});
          },
          nb::arg("unseen"),
          nb::arg("opp_counts"),
          nb::arg("ownership_probs") = nb::none(),
          nb::arg("num_worlds") = 16,
          nb::arg("seed") = 42,
          nb::arg("max_wild_cap") = nb::none(),
          nb::arg("bomb_probs") = nb::none());

    nb::class_<fiend::EndgameSolveResult>(m, "EndgameSolveResult")
        .def_ro("outcome", &fiend::EndgameSolveResult::outcome)
        .def_ro("nodes", &fiend::EndgameSolveResult::nodes)
        .def_ro("best_action", &fiend::EndgameSolveResult::best_action)
        .def_ro("has_best_action", &fiend::EndgameSolveResult::has_best_action);

    m.def("solve_endgame_state",
          [](const fiend::GameState& state, int max_nodes, int max_voluntary_wild) {
              fiend::EndgameSolveResult res;
              {
                  nb::gil_scoped_release release;
                  res = fiend::solve_endgame_state(state, max_nodes, max_voluntary_wild);
              }
              return res;
          },
          nb::arg("state"),
          nb::arg("max_nodes") = 200000,
          nb::arg("max_voluntary_wild") = 1);

    nb::class_<fiend::RolloutBatch>(m, "RolloutBatch")
        .def("__init__",
             [](fiend::RolloutBatch* self,
                const fiend::GameState& root_state,
                const std::vector<fiend::Action>& candidate_actions,
                std::optional<nb::ndarray<const float, nb::shape<15, 3>, nb::c_contig, nb::device::cpu>> ownership_probs,
                int num_worlds_per_action,
                uint64_t seed,
                int history_window,
                int max_voluntary_wild,
                int num_threads,
                std::optional<nb::ndarray<const float, nb::shape<3, 13>, nb::c_contig, nb::device::cpu>> bomb_probs) {
                 const float* p_ptr = ownership_probs.has_value() ? ownership_probs->data() : nullptr;
                 const float* b_ptr = bomb_probs.has_value() ? bomb_probs->data() : nullptr;
                 nb::gil_scoped_release release;
                 new (self) fiend::RolloutBatch(
                     root_state, candidate_actions, p_ptr,
                     num_worlds_per_action, seed, history_window, max_voluntary_wild, num_threads, b_ptr);
             },
             nb::arg("root_state"),
             nb::arg("candidate_actions"),
             nb::arg("ownership_probs") = nb::none(),
             nb::arg("num_worlds_per_action") = 16,
             nb::arg("seed") = 42,
             nb::arg("history_window") = 24,
             nb::arg("max_voluntary_wild") = 4,
             nb::arg("num_threads") = 0,
             nb::arg("bomb_probs") = nb::none())
        .def_prop_ro("num_candidates", &fiend::RolloutBatch::num_candidates)
        .def_prop_ro("num_worlds_per_action", &fiend::RolloutBatch::num_worlds_per_action)
        .def_prop_ro("total_worlds", &fiend::RolloutBatch::total_worlds)
        .def("active_count", &fiend::RolloutBatch::active_count)
        .def("state", &fiend::RolloutBatch::state, nb::arg("idx"), nb::rv_policy::reference_internal)
        .def("observe",
             [](fiend::RolloutBatch& self, bool include_actions, bool include_oracle) {
                 fiend::RolloutObsBatch b;
                 {
                     nb::gil_scoped_release release;
                     b = self.observe(include_actions, include_oracle);
                 }
                 return rollout_obs_to_dict(std::move(b));
             },
             nb::arg("include_actions") = true,
             nb::arg("include_oracle") = true)
        .def("step",
             [](fiend::RolloutBatch& self,
                nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> action_indices,
                bool include_actions,
                bool include_oracle) {
                 const int32_t* ptr = action_indices.data();
                 const size_t n = action_indices.shape(0);
                 fiend::RolloutObsBatch b;
                 {
                     nb::gil_scoped_release release;
                     b = self.step(ptr, n, include_actions, include_oracle);
                 }
                 return rollout_obs_to_dict(std::move(b));
             },
             nb::arg("action_indices"),
             nb::arg("include_actions") = true,
             nb::arg("include_oracle") = true)
        .def("solve_endgame_all",
             [](fiend::RolloutBatch& self, int max_nodes, int max_voluntary_wild) {
                 std::vector<int8_t> out;
                 {
                     nb::gil_scoped_release release;
                     out = self.solve_endgame_all(max_nodes, max_voluntary_wild);
                 }
                 const size_t M = out.size();
                 return vec_to_numpy(std::move(out), {M});
             },
             nb::arg("max_nodes") = 100000,
             nb::arg("max_voluntary_wild") = 1);

    // Ensure persistent search thread pool joins cleanly before Windows DLL unload
    auto atexit_mod = nb::module_::import_("atexit");
    atexit_mod.attr("register")(nb::cpp_function([]() {
        fiend::shutdown_search_thread_pool();
    }));
}
