#include "fiend/search.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace fiend {

namespace {

// Persistent process-wide thread pool for RolloutBatch to avoid per-step OS thread creation.
// Allocated on demand and shut down cleanly via Python atexit (never joined inside DllMain).
class SearchThreadPool {
public:
    void parallel_for(int n_items, int requested_threads, const std::function<void(int, int)>& fn) {
        if (n_items <= 0) return;
        const int target = std::min(requested_threads, n_items);
        if (target <= 1) {
            fn(0, n_items);
            return;
        }

        std::lock_guard<std::mutex> call_lk(call_mtx_);
        if (shutdown_flag_) {
            fn(0, n_items);
            return;
        }
        ensure_workers(target);

        const int active_workers = std::min(target, static_cast<int>(workers_.size()));
        if (active_workers <= 1) {
            fn(0, n_items);
            return;
        }

        {
            std::lock_guard<std::mutex> lk(mtx_);
            current_fn_ = &fn;
            current_items_ = n_items;
            active_workers_ = active_workers;
            pending_ = active_workers;
            ++generation_;
        }
        cv_start_.notify_all();

        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [&]() { return pending_ == 0; });
        current_fn_ = nullptr;
    }

    void shutdown() noexcept {
        std::lock_guard<std::mutex> call_lk(call_mtx_);
        if (shutdown_flag_) return;
        shutdown_flag_ = true;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
    }

private:
    void ensure_workers(int needed) {
        int hc = static_cast<int>(std::thread::hardware_concurrency());
        if (hc <= 0) hc = 4;
        const int cap = std::min(needed, hc);
        while (static_cast<int>(workers_.size()) < cap) {
            const int tid = static_cast<int>(workers_.size());
            workers_.emplace_back([this, tid]() {
                uint64_t seen_gen = 0;
                while (true) {
                    std::unique_lock<std::mutex> lk(mtx_);
                    cv_start_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
                    if (stop_) return;
                    seen_gen = generation_;
                    const int aw = active_workers_;
                    const int n_items = current_items_;
                    const auto* fn = current_fn_;
                    lk.unlock();

                    if (tid < aw && fn != nullptr) {
                        const int s = (n_items * tid) / aw;
                        const int e = (n_items * (tid + 1)) / aw;
                        if (s < e) (*fn)(s, e);
                        lk.lock();
                        if (--pending_ == 0) {
                            cv_done_.notify_one();
                        }
                    }
                }
            });
        }
    }

    std::mutex call_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    const std::function<void(int, int)>* current_fn_ = nullptr;
    int current_items_ = 0;
    int active_workers_ = 0;
    int pending_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
    bool shutdown_flag_ = false;
};

SearchThreadPool* get_search_pool() {
    static SearchThreadPool* pool = new SearchThreadPool();
    return pool;
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Compact 72-byte POD state for zero-allocation Alpha-Beta endgame solving
// (avoids copying GameState::history std::vector on every tree node).
struct EndgameBoard {
    std::array<CardCount, NUM_PLAYERS> hands{};
    Move last_move{};
    int8_t landlord = 0;
    int8_t current_player = 0;
    int8_t last_player = -1;
    int8_t pass_count = 0;
    bool done = false;
    WinnerTeam winner_team = WinnerTeam::NONE;
};

inline uint64_t hash_endgame_board(const EndgameBoard& st) noexcept {
    uint64_t h = splitmix64(pack_phys_key(st.hands[0]) ^ 0x1111ULL);
    h ^= splitmix64(pack_phys_key(st.hands[1]) ^ 0x22222222ULL);
    h ^= splitmix64(pack_phys_key(st.hands[2]) ^ 0x333333333333ULL);
    h ^= splitmix64(pack_phys_key(st.hands[3]) ^ 0x4444444444444444ULL);
    uint64_t meta = (static_cast<uint64_t>(st.current_player & 3)) |
                    (static_cast<uint64_t>(st.last_player + 1) << 4) |
                    (static_cast<uint64_t>(st.pass_count & 3) << 8) |
                    (static_cast<uint64_t>(st.last_move.type) << 12) |
                    (static_cast<uint64_t>(st.last_move.rank) << 18) |
                    (static_cast<uint64_t>(st.last_move.length) << 24);
    h ^= splitmix64(meta ^ 0x9e3779b97f4a7c15ULL);
    return h;
}

inline uint32_t pack_move_sig(const Action& a) noexcept {
    return (static_cast<uint32_t>(a.logic.type) << 16) |
           (static_cast<uint32_t>(a.logic.rank) << 8) |
           static_cast<uint32_t>(a.logic.length);
}

struct TTEntry {
    uint64_t key = 0;
    uint32_t stamp = 0;
    uint32_t best_sig = 0;  // Best refutation move signature for move ordering
    int8_t value = 0;       // +1 = LL wins, -1 = Peasants win
    uint8_t flag = 0;       // 1=EXACT, 2=LOWER, 3=UPPER
};

class EndgameSearcher {
public:
    static constexpr size_t TT_SIZE = 1 << 17;  // 131,072 entries (~2.5 MB)
    static constexpr size_t TT_MASK = TT_SIZE - 1;
    static constexpr int MAX_PLY = 64;

    EndgameSearcher() : tt_(TT_SIZE) {
        for (auto& v : ply_acts_) v.reserve(256);
    }

    EndgameSolveResult solve(const GameState& root, int max_nodes, int max_vol_wild) {
        EndgameSolveResult res{};
        if (root.done) {
            res.outcome = (root.winner_team == WinnerTeam::LANDLORD) ? 1 : -1;
            return res;
        }
        max_nodes_ = max_nodes;
        max_vol_wild_ = max_vol_wild;
        nodes_ = 0;
        aborted_ = false;
        ++stamp_;
        if (stamp_ == 0) {
            for (auto& e : tt_) e.stamp = 0;
            stamp_ = 1;
        }
        for (int d = 0; d < MAX_PLY; ++d) {
            killers_[d][0] = 0;
            killers_[d][1] = 0;
        }
        for (int t = 0; t < 10; ++t) {
            for (int r = 0; r < NUM_RANKS; ++r) {
                hist_score_[t][r] = 0;
            }
        }

        EndgameBoard work{};
        work.hands = root.hands;
        work.last_move = root.last_move;
        work.landlord = root.landlord;
        work.current_player = root.current_player;
        work.last_player = root.last_player;
        work.pass_count = root.pass_count;
        work.done = root.done;
        work.winner_team = root.winner_team;

        const int p = work.current_player;
        const bool is_ll = (p == work.landlord);
        const int hand_tot = total_cards(work.hands[p]);

        auto& acts = ply_acts_[0];
        generate_legal_actions(work.hands[p], work.last_move, acts, scratch_, max_vol_wild_);

        // Instant 1-move win check
        for (const auto& a : acts) {
            if (!a.logic.is_pass() && a.total == hand_tot) {
                res.outcome = is_ll ? 1 : -1;
                res.nodes = 1;
                res.best_action = a;
                res.has_best_action = true;
                return res;
            }
        }

        order_moves(acts, work, hand_tot, /*tt_sig=*/0, /*ply=*/0);

        int alpha = -1;
        int beta = 1;
        int best_val = is_ll ? -2 : 2;
        bool has_unknown = false;

        for (const auto& a : acts) {
            EndgameBoard child = work;
            apply_move_fast(child, a);
            int val = alphabeta(child, alpha, beta, 1);
            if (aborted_) {
                res.outcome = 0;
                res.nodes = nodes_;
                return res;
            }
            if (val == 0) {
                has_unknown = true;
            }
            if (is_ll) {
                if (val > best_val) {
                    best_val = val;
                    res.best_action = a;
                    res.has_best_action = true;
                }
                if (val == 1) {
                    res.outcome = 1;
                    res.nodes = nodes_;
                    return res;
                }
            } else {
                if (val < best_val) {
                    best_val = val;
                    res.best_action = a;
                    res.has_best_action = true;
                }
                if (val == -1) {
                    res.outcome = -1;
                    res.nodes = nodes_;
                    return res;
                }
            }
        }

        res.outcome = has_unknown ? 0 : static_cast<int8_t>(best_val);
        res.nodes = nodes_;
        return res;
    }

private:
    std::vector<TTEntry> tt_;
    std::array<std::vector<Action>, MAX_PLY> ply_acts_;
    std::array<std::array<uint32_t, 2>, MAX_PLY> killers_{};
    int32_t hist_score_[10][NUM_RANKS]{};
    MoveGenScratch scratch_;
    uint32_t stamp_ = 0;
    int max_nodes_ = 120000;
    int max_vol_wild_ = 1;
    int nodes_ = 0;
    bool aborted_ = false;

    static inline void apply_move_fast(EndgameBoard& st, const Action& a) noexcept {
        const int8_t p = st.current_player;
        if (a.logic.is_pass()) {
            ++st.pass_count;
            if (st.pass_count == NUM_PLAYERS - 1) {
                st.last_move = Move{};
                st.current_player = st.last_player;
                st.last_player = -1;
                st.pass_count = 0;
            } else {
                st.current_player = static_cast<int8_t>((p + 1) % NUM_PLAYERS);
            }
            return;
        }
        int rem = 0;
        for (int r = 0; r < NUM_RANKS; ++r) {
            st.hands[p][r] = static_cast<uint8_t>(st.hands[p][r] - a.phys[r]);
            rem += st.hands[p][r];
        }
        if (rem == 0) {
            st.done = true;
            st.winner_team = (p == st.landlord) ? WinnerTeam::LANDLORD : WinnerTeam::PEASANTS;
            return;
        }
        st.last_move = a.logic;
        st.last_player = p;
        st.pass_count = 0;
        st.current_player = static_cast<int8_t>((p + 1) % NUM_PLAYERS);
    }

    inline void record_cutoff(const Action& a, int ply) noexcept {
        const uint32_t sig = pack_move_sig(a);
        if (ply < MAX_PLY && sig != killers_[ply][0]) {
            killers_[ply][1] = killers_[ply][0];
            killers_[ply][0] = sig;
        }
        const int mt = static_cast<int>(a.logic.type);
        const int rk = static_cast<int>(a.logic.rank);
        if (mt >= 0 && mt < 10 && rk >= 0 && rk < NUM_RANKS) {
            hist_score_[mt][rk] = std::min(hist_score_[mt][rk] + 64, 8192);
        }
    }

    inline void order_moves(
        std::vector<Action>& acts,
        const EndgameBoard& st,
        int hand_tot,
        uint32_t tt_sig,
        int ply) const {
        const bool is_tm = (st.current_player != st.landlord) &&
                           (st.last_player >= 0) &&
                           (st.last_player != st.landlord);
        const int tm_rem = is_tm ? total_cards(st.hands[st.last_player]) : 99;
        const bool enemy_low = (!is_tm) && (st.last_player >= 0) && (total_cards(st.hands[st.last_player]) <= 4);
        const uint32_t k0 = (ply < MAX_PLY) ? killers_[ply][0] : 0;
        const uint32_t k1 = (ply < MAX_PLY) ? killers_[ply][1] : 0;

        auto score = [&](const Action& a) -> int {
            if (!a.logic.is_pass() && a.total == hand_tot) return 100000;
            const uint32_t sig = pack_move_sig(a);
            int s = 0;
            if (tt_sig != 0 && sig == tt_sig) s += 50000;
            else if (k0 != 0 && sig == k0) s += 20000;
            else if (k1 != 0 && sig == k1) s += 15000;

            if (a.logic.is_pass()) {
                if (is_tm) return s + (tm_rem <= 4 ? 5000 : 600);
                return s - 500;
            }
            s += static_cast<int>(a.total) * 25;
            if (a.logic.type == MoveType::BOMB || a.logic.type == MoveType::JOKER_BOMB) {
                if (st.last_move.is_pass()) s -= 120;
                else s += (enemy_low ? 3000 : 180);
            } else if (enemy_low) {
                s += static_cast<int>(a.logic.rank) * 15;
            }
            s -= static_cast<int>(a.logic.pad) * 45;
            s -= static_cast<int>(wild_count(a.phys)) * 12;
            const int mt = static_cast<int>(a.logic.type);
            const int rk = static_cast<int>(a.logic.rank);
            if (mt >= 0 && mt < 10 && rk >= 0 && rk < NUM_RANKS) {
                s += (hist_score_[mt][rk] >> 3);
            }
            return s;
        };
        std::sort(acts.begin(), acts.end(), [&](const Action& a, const Action& b) {
            return score(a) > score(b);
        });
    }

    int alphabeta(EndgameBoard& st, int alpha, int beta, int ply) {
        if (aborted_) return 0;

        std::vector<Action> fallback_acts;
        std::vector<Action>& acts = (ply < MAX_PLY) ? ply_acts_[ply] : fallback_acts;

        // Auto-advance forced single-action turns without spending TT/branching overhead
        while (!st.done) {
            generate_legal_actions(st.hands[st.current_player], st.last_move, acts, scratch_, max_vol_wild_);
            if (acts.size() == 1) {
                apply_move_fast(st, acts[0]);
                continue;
            }
            break;
        }

        if (st.done) {
            return (st.winner_team == WinnerTeam::LANDLORD) ? 1 : -1;
        }

        if (++nodes_ >= max_nodes_) {
            aborted_ = true;
            return 0;
        }

        const int p = st.current_player;
        const bool is_ll = (p == st.landlord);
        const int hand_tot = total_cards(st.hands[p]);

        // Instant 1-move win check
        for (const auto& a : acts) {
            if (!a.logic.is_pass() && a.total == hand_tot) {
                return is_ll ? 1 : -1;
            }
        }

        // Transposition Table probe
        const uint64_t key = hash_endgame_board(st);
        TTEntry& entry = tt_[key & TT_MASK];
        uint32_t tt_sig = 0;
        if (entry.stamp == stamp_ && entry.key == key) {
            tt_sig = entry.best_sig;
            if (entry.flag == 1) return entry.value;
            if (entry.flag == 2 && entry.value >= beta) return entry.value;
            if (entry.flag == 3 && entry.value <= alpha) return entry.value;
        }

        order_moves(acts, st, hand_tot, tt_sig, ply);

        int orig_alpha = alpha;
        int orig_beta = beta;
        int best = is_ll ? -1 : 1;
        uint32_t best_sig = 0;

        for (size_t i = 0; i < acts.size(); ++i) {
            const Action a = acts[i];  // copy 20B before recursive call may reuse fallback
            EndgameBoard child = st;
            apply_move_fast(child, a);
            int val = alphabeta(child, alpha, beta, ply + 1);
            if (aborted_) return 0;

            if (is_ll) {
                if (val > best) {
                    best = val;
                    best_sig = pack_move_sig(a);
                }
                if (best > alpha) alpha = best;
                if (alpha >= beta) {
                    record_cutoff(a, ply);
                    break;
                }
            } else {
                if (val < best) {
                    best = val;
                    best_sig = pack_move_sig(a);
                }
                if (best < beta) beta = best;
                if (alpha >= beta) {
                    record_cutoff(a, ply);
                    break;
                }
            }
        }

        entry.key = key;
        entry.stamp = stamp_;
        entry.best_sig = best_sig;
        entry.value = static_cast<int8_t>(best);
        if (best <= orig_alpha) {
            entry.flag = 3;  // UPPER
        } else if (best >= orig_beta) {
            entry.flag = 2;  // LOWER
        } else {
            entry.flag = 1;  // EXACT
        }
        return best;
    }
};

}  // namespace

std::vector<std::array<CardCount, 3>> sample_belief_worlds(
    const CardCount& unseen,
    const std::array<uint8_t, 3>& opp_counts,
    const float* ownership_probs_15x3,
    int num_worlds,
    uint64_t seed) {
    if (num_worlds <= 0) return {};

    int total_unseen = 0;
    std::vector<uint8_t> cards;
    cards.reserve(DECK_SIZE);
    for (int r = 0; r < NUM_RANKS; ++r) {
        total_unseen += unseen[r];
        for (int c = 0; c < unseen[r]; ++c) {
            cards.push_back(static_cast<uint8_t>(r));
        }
    }
    const int sum_opp = static_cast<int>(opp_counts[0]) + opp_counts[1] + opp_counts[2];
    if (total_unseen != sum_opp) {
        throw std::invalid_argument(
            "sample_belief_worlds: sum(unseen)=" + std::to_string(total_unseen) +
            " != sum(opp_counts)=" + std::to_string(sum_opp));
    }

    // Prepare sanitized ownership probabilities [15][3]
    float probs[NUM_RANKS][3];
    for (int r = 0; r < NUM_RANKS; ++r) {
        if (ownership_probs_15x3 != nullptr) {
            for (int j = 0; j < 3; ++j) {
                float v = ownership_probs_15x3[r * 3 + j];
                probs[r][j] = (v > 1e-4f) ? v : 1e-4f;
            }
        } else {
            // Exact uniform-by-remaining-cards fallback
            for (int j = 0; j < 3; ++j) {
                probs[r][j] = (total_unseen > 0)
                    ? std::max(1e-4f, static_cast<float>(opp_counts[j]) / static_cast<float>(total_unseen))
                    : (1.0f / 3.0f);
            }
        }
    }

    float inv_init[3];
    for (int j = 0; j < 3; ++j) {
        inv_init[j] = (opp_counts[j] > 0) ? (1.0f / static_cast<float>(opp_counts[j])) : 0.0f;
    }

    std::vector<std::array<CardCount, 3>> out(static_cast<size_t>(num_worlds));
    Rng rng(seed);
    std::vector<uint8_t> perm = cards;

    for (int w = 0; w < num_worlds; ++w) {
        // Fisher-Yates shuffle card assignment order so no rank has priority bias
        for (int i = total_unseen - 1; i > 0; --i) {
            int j = static_cast<int>(rng.next_bound(static_cast<uint32_t>(i + 1)));
            std::swap(perm[i], perm[j]);
        }

        std::array<CardCount, 3>& world = out[w];
        for (int j = 0; j < 3; ++j) world[j].fill(0);
        int rem[3] = {opp_counts[0], opp_counts[1], opp_counts[2]};

        for (int idx = 0; idx < total_unseen; ++idx) {
            const uint8_t r = perm[idx];
            float wt[3];
            float wsum = 0.0f;
            for (int j = 0; j < 3; ++j) {
                if (rem[j] > 0) {
                    wt[j] = probs[r][j] * static_cast<float>(rem[j]) * inv_init[j];
                    wsum += wt[j];
                } else {
                    wt[j] = 0.0f;
                }
            }

            // Sample bin j proportional to wt[j]
            float u = static_cast<float>(rng.next_u64() >> 40) * (1.0f / 16777216.0f) * wsum;
            int chosen = 0;
            float acc = 0.0f;
            for (int j = 0; j < 3; ++j) {
                if (rem[j] <= 0) continue;
                chosen = j;
                acc += wt[j];
                if (u <= acc) break;
            }
            ++world[chosen][r];
            --rem[chosen];
        }
    }

    return out;
}

RolloutBatch::RolloutBatch(
    const GameState& root_state,
    const std::vector<Action>& candidate_actions,
    const float* ownership_probs_15x3,
    int num_worlds_per_action,
    uint64_t seed,
    int history_window,
    int max_voluntary_wild,
    int num_threads)
    : num_candidates_(static_cast<int>(candidate_actions.size())),
      num_worlds_per_action_(num_worlds_per_action),
      history_window_(history_window),
      max_voluntary_wild_(std::clamp(max_voluntary_wild, 0, 4)),
      num_threads_(num_threads) {
    if (num_candidates_ <= 0 || num_worlds_per_action_ <= 0) {
        throw std::invalid_argument("RolloutBatch: candidate_actions and num_worlds_per_action must be > 0");
    }
    if (root_state.phase != Phase::PLAYING || root_state.done) {
        throw std::invalid_argument("RolloutBatch: root_state must be an active PLAYING state");
    }

    const int M = num_candidates_ * num_worlds_per_action_;
    if (num_threads_ <= 0) {
        int hc = static_cast<int>(std::thread::hardware_concurrency());
        if (hc <= 0) hc = 4;
        num_threads_ = std::min(hc, M);
    } else {
        num_threads_ = std::min(num_threads_, M);
    }

    // Compute exact unseen cards and opponent remaining card counts from public info only
    const int p = root_state.current_player;
    const int ll = root_state.landlord;
    CardCount unseen{};
    for (int r = 0; r < NUM_RANKS; ++r) {
        int rem = static_cast<int>(MAX_COUNTS[r]) - static_cast<int>(root_state.hands[p][r]);
        for (int q = 0; q < NUM_PLAYERS; ++q) {
            rem -= static_cast<int>(root_state.played_cards[q][r]);
        }
        unseen[r] = static_cast<uint8_t>(std::max(0, rem));
    }
    std::array<uint8_t, 3> opp_counts{};
    for (int rel = 1; rel <= 3; ++rel) {
        const int q = (p + rel) % NUM_PLAYERS;
        opp_counts[rel - 1] = static_cast<uint8_t>(total_cards(root_state.hands[q]));
    }

    // Hard public-information constraint: when acting player is a Peasant, any revealed
    // bottom cards not yet played by the Landlord are 100% guaranteed to still be in
    // the Landlord's hand: known_ll[r] = max(0, bottom_cards[r] - played_cards[ll][r]).
    CardCount known_ll{};
    int ll_opp_slot = -1;
    CardCount sample_unseen = unseen;
    std::array<uint8_t, 3> sample_opp_counts = opp_counts;
    if (ll >= 0 && ll < NUM_PLAYERS && p != ll) {
        const int ll_rel = (ll - p + NUM_PLAYERS) % NUM_PLAYERS;  // in {1, 2, 3}
        ll_opp_slot = ll_rel - 1;
        int known_sum = 0;
        for (int r = 0; r < NUM_RANKS; ++r) {
            int rem_bot = static_cast<int>(root_state.bottom_cards[r]) -
                          static_cast<int>(root_state.played_cards[ll][r]);
            if (rem_bot > 0) {
                int clamped = std::min(rem_bot, static_cast<int>(unseen[r]));
                known_ll[r] = static_cast<uint8_t>(clamped);
                known_sum += clamped;
            }
        }
        // Defensive guard for arbitrary synthetic puzzles where bottom_cards may not match hands
        if (known_sum > 0 && known_sum <= static_cast<int>(opp_counts[ll_opp_slot])) {
            sample_opp_counts[ll_opp_slot] = static_cast<uint8_t>(opp_counts[ll_opp_slot] - known_sum);
            for (int r = 0; r < NUM_RANKS; ++r) {
                sample_unseen[r] = static_cast<uint8_t>(unseen[r] - known_ll[r]);
            }
        } else {
            known_ll.fill(0);
            ll_opp_slot = -1;
        }
    }

    // Convert total unseen ownership probabilities q_{r,j} = E[y_{j,r}] / U_r into
    // conditional residual probabilities q^{rem}_{r,j} over sample_unseen[r] = U_r - known_ll[r]
    // so locked bottom cards known_ll[r] are NOT double-counted during sampling.
    std::array<float, NUM_RANKS * 3> adjusted_probs{};
    const float* effective_probs = ownership_probs_15x3;
    if (ownership_probs_15x3 != nullptr && ll_opp_slot >= 0) {
        int sample_tot = static_cast<int>(sample_opp_counts[0]) +
                         static_cast<int>(sample_opp_counts[1]) +
                         static_cast<int>(sample_opp_counts[2]);
        for (int r = 0; r < NUM_RANKS; ++r) {
            const float u_r = static_cast<float>(unseen[r]);
            const float k_r = static_cast<float>(known_ll[r]);
            if (k_r > 0.0f && sample_unseen[r] > 0) {
                float y_rem[3];
                float denom = 0.0f;
                for (int j = 0; j < 3; ++j) {
                    float q_raw = std::max(0.0f, ownership_probs_15x3[r * 3 + j]);
                    float exp_j = u_r * q_raw;
                    if (j == ll_opp_slot) {
                        exp_j -= k_r;
                    }
                    y_rem[j] = std::max(0.0f, exp_j);
                    denom += y_rem[j];
                }
                if (denom > 1e-6f) {
                    const float inv_d = 1.0f / denom;
                    for (int j = 0; j < 3; ++j) {
                        adjusted_probs[r * 3 + j] = y_rem[j] * inv_d;
                    }
                } else {
                    for (int j = 0; j < 3; ++j) {
                        adjusted_probs[r * 3 + j] = (sample_tot > 0)
                            ? static_cast<float>(sample_opp_counts[j]) / static_cast<float>(sample_tot)
                            : (1.0f / 3.0f);
                    }
                }
            } else {
                for (int j = 0; j < 3; ++j) {
                    adjusted_probs[r * 3 + j] = ownership_probs_15x3[r * 3 + j];
                }
            }
        }
        effective_probs = adjusted_probs.data();
    }

    auto worlds = sample_belief_worlds(
        sample_unseen, sample_opp_counts, effective_probs, num_worlds_per_action_, seed);
    if (ll_opp_slot >= 0) {
        for (auto& w_hands : worlds) {
            for (int r = 0; r < NUM_RANKS; ++r) {
                w_hands[ll_opp_slot][r] = static_cast<uint8_t>(w_hands[ll_opp_slot][r] + known_ll[r]);
            }
        }
    }

    states_.resize(M);
    cached_actions_.resize(M);
    cached_group_counts_.resize(M);

    // Layout: world index = k * W + w
    auto init_range = [&](int start, int end) {
        MoveGenScratch scratch;
        for (int idx = start; idx < end; ++idx) {
            const int k = idx / num_worlds_per_action_;
            const int w = idx % num_worlds_per_action_;
            GameState& st = states_[idx];
            st = root_state;
            for (int rel = 1; rel <= 3; ++rel) {
                const int q = (p + rel) % NUM_PLAYERS;
                st.hands[q] = worlds[w][rel - 1];
            }
            st.step_play(candidate_actions[k], /*validate=*/false);
            prepare_world(idx, scratch);
        }
    };

    if (num_threads_ <= 1 || M < 16) {
        init_range(0, M);
    } else {
        get_search_pool()->parallel_for(M, num_threads_, init_range);
    }
}

void RolloutBatch::prepare_world(int idx, MoveGenScratch& scratch) {
    GameState& st = states_[idx];
    auto& acts = cached_actions_[idx];
    auto& gcnts = cached_group_counts_[idx];

    while (!st.done) {
        st.legal_actions(acts, scratch, max_voluntary_wild_);
        if (acts.size() == 1) {
            st.step_play(acts[0], /*validate=*/false);
            continue;
        }
        break;
    }

    if (st.done) {
        acts.clear();
        gcnts.clear();
        return;
    }

    const size_t n = acts.size();
    gcnts.resize(n);
    size_t i = 0;
    while (i < n) {
        const Move& cur = acts[i].logic;
        size_t j = i + 1;
        while (j < n && acts[j].logic == cur) ++j;
        const int32_t cnt = static_cast<int32_t>(j - i);
        for (size_t k = i; k < j; ++k) gcnts[k] = cnt;
        i = j;
    }
}

int RolloutBatch::active_count() const noexcept {
    int c = 0;
    for (const auto& st : states_) {
        if (!st.done) ++c;
    }
    return c;
}

RolloutObsBatch RolloutBatch::observe(bool include_actions, bool include_oracle) {
    const int M = static_cast<int>(states_.size());
    RolloutObsBatch b;
    b.num_worlds = M;
    b.history_window = history_window_;
    b.state_feats.resize(static_cast<size_t>(M) * STATE_FEAT_DIM, 0.0f);
    if (include_oracle) {
        b.oracle_feats.resize(static_cast<size_t>(M) * ORACLE_FEAT_DIM, 0.0f);
    }
    b.history_raw.resize(static_cast<size_t>(M) * history_window_ * HISTORY_ENTRY_BYTES, 0);
    b.history_lens.resize(M, 0);
    b.hands.resize(static_cast<size_t>(M) * NUM_RANKS, 0);
    b.relative_seats.resize(M, 0);
    b.offsets.resize(static_cast<size_t>(M) + 1, 0);
    b.dones.resize(M, 0);
    b.winner_teams.resize(M, 0);

    auto encode_range = [&](int start, int end) {
        for (int i = start; i < end; ++i) {
            const GameState& st = states_[i];
            b.dones[i] = st.done ? 1 : 0;
            b.winner_teams[i] = static_cast<uint8_t>(st.winner_team);
            const int p = st.current_player;
            b.relative_seats[i] = (st.landlord >= 0)
                ? static_cast<int8_t>((p - st.landlord + NUM_PLAYERS) % NUM_PLAYERS)
                : 0;
            std::memcpy(b.hands.data() + static_cast<size_t>(i) * NUM_RANKS,
                        st.hands[p].data(), NUM_RANKS);

            float* s_ptr = b.state_feats.data() + static_cast<size_t>(i) * STATE_FEAT_DIM;
            encode_state_feature(st, s_ptr);
            if (include_oracle) {
                float* o_ptr = b.oracle_feats.data() + static_cast<size_t>(i) * ORACLE_FEAT_DIM;
                encode_oracle_feature(st, o_ptr, s_ptr);
            }
            if (history_window_ > 0) {
                uint8_t* h_ptr = b.history_raw.data() +
                                 static_cast<size_t>(i) * history_window_ * HISTORY_ENTRY_BYTES;
                b.history_lens[i] = encode_history_raw(st, h_ptr, history_window_);
            }
        }
    };

    if (num_threads_ <= 1 || M < 16) {
        encode_range(0, M);
    } else {
        get_search_pool()->parallel_for(M, num_threads_, encode_range);
    }

    if (include_actions) {
        int32_t off = 0;
        for (int i = 0; i < M; ++i) {
            b.offsets[i] = off;
            off += static_cast<int32_t>(cached_actions_[i].size());
        }
        b.offsets[M] = off;
        b.total_actions = off;
        b.raw_actions.resize(static_cast<size_t>(off) * ACTION_BYTES);
        b.env_ids.resize(off);
        b.action_group_counts.resize(off);
        for (int i = 0; i < M; ++i) {
            const int32_t a0 = b.offsets[i];
            const int32_t n = static_cast<int32_t>(cached_actions_[i].size());
            if (n > 0) {
                std::memcpy(b.raw_actions.data() + static_cast<size_t>(a0) * ACTION_BYTES,
                            cached_actions_[i].data(),
                            static_cast<size_t>(n) * ACTION_BYTES);
                for (int32_t k = 0; k < n; ++k) {
                    b.env_ids[a0 + k] = i;
                    b.action_group_counts[a0 + k] = cached_group_counts_[i][k];
                }
            }
        }
    }
    return b;
}

RolloutObsBatch RolloutBatch::step(
    const int32_t* action_indices,
    size_t count,
    bool include_actions,
    bool include_oracle) {
    const int M = static_cast<int>(states_.size());
    if (static_cast<int>(count) != M) {
        throw std::invalid_argument("RolloutBatch::step: action_indices.size() != total_worlds()");
    }

    for (int i = 0; i < M; ++i) {
        if (!states_[i].done) {
            const int32_t idx = action_indices[i];
            if (idx < 0 || static_cast<size_t>(idx) >= cached_actions_[i].size()) {
                throw std::out_of_range("RolloutBatch::step: invalid action index");
            }
        }
    }

    auto step_range = [&](int start, int end) {
        MoveGenScratch scratch;
        for (int i = start; i < end; ++i) {
            if (states_[i].done) continue;
            const Action chosen = cached_actions_[i][action_indices[i]];
            states_[i].step_play(chosen, /*validate=*/false);
            prepare_world(i, scratch);
        }
    };

    if (num_threads_ <= 1 || M < 16) {
        step_range(0, M);
    } else {
        get_search_pool()->parallel_for(M, num_threads_, step_range);
    }

    return observe(include_actions, include_oracle);
}

std::vector<int8_t> RolloutBatch::solve_endgame_all(int max_nodes, int max_voluntary_wild) {
    const int M = static_cast<int>(states_.size());
    std::vector<int8_t> out(M, 0);

    auto solve_range = [&](int start, int end) {
        thread_local EndgameSearcher solver;
        for (int i = start; i < end; ++i) {
            auto r = solver.solve(states_[i], max_nodes, max_voluntary_wild);
            out[i] = r.outcome;
        }
    };

    if (num_threads_ <= 1 || M < 8) {
        solve_range(0, M);
    } else {
        get_search_pool()->parallel_for(M, num_threads_, solve_range);
    }
    return out;
}

EndgameSolveResult solve_endgame_state(
    const GameState& state,
    int max_nodes,
    int max_voluntary_wild) {
    thread_local EndgameSearcher solver;
    return solver.solve(state, max_nodes, max_voluntary_wild);
}

void shutdown_search_thread_pool() noexcept {
    get_search_pool()->shutdown();
}

}  // namespace fiend
