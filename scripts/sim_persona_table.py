from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from fiend import (
    BiddingMode,
    GameState,
    MoveType,
    Phase,
    encode_history_raw,
    encode_oracle_feature,
)
from fiend.bots.stylized_bot import (
    BUILTIN_PERSONAS,
    HeuristicTableAgent,
    PersonaConfig,
    SearchTableAgent,
    StylizedTableAgent,
    TableAgent,
)
from fiend.cli.play import format_hand, format_move
from fiend.models import load_checkpoint_bundle
from fiend.search import BeliefSearchConfig


@dataclass
class BehaviorStats:
    games: int = 0
    wins: int = 0
    ll_games: int = 0
    ll_wins: int = 0
    p_games: int = 0
    p_wins: int = 0
    score_sum: float = 0.0
    score_sq_sum: float = 0.0
    # Bidding & play telemetry
    nonforced_bids: int = 0
    active_bids: int = 0
    play_decisions: int = 0
    early_bomb_opps: int = 0
    early_bombs: int = 0
    early_wild_opps: int = 0
    early_wilds: int = 0
    tm_follow_opps: int = 0
    tm_beats: int = 0
    nonpass_plays: int = 0
    combo_plays: int = 0
    free_leads: int = 0
    small_leads: int = 0

    def add_game(self, score: float, is_ll: bool, won: bool) -> None:
        self.games += 1
        self.score_sum += score
        self.score_sq_sum += score * score
        if won:
            self.wins += 1
        if is_ll:
            self.ll_games += 1
            if won:
                self.ll_wins += 1
        else:
            self.p_games += 1
            if won:
                self.p_wins += 1

    def mean_score(self) -> float:
        return self.score_sum / max(1, self.games)

    def ci95_score(self) -> float:
        if self.games < 2:
            return 0.0
        m = self.mean_score()
        var = max(0.0, self.score_sq_sum / self.games - m * m)
        return 1.96 * float(np.sqrt(var / self.games))


def play_single_table_game(
    agents: List[TableAgent],
    seed: int,
    first_bidder: int,
    rng: np.random.Generator,
    stats_map: Dict[str, BehaviorStats],
    critic=None,
    device: Optional[torch.device] = None,
    record_replay: bool = False,
) -> Dict:
    """Play one full web-rule STANDARD game with 4 potentially distinct TableAgents."""
    st = GameState()
    st.reset(seed, BiddingMode.STANDARD, first_bidder)
    init_hands = [format_hand(st.hands[p]) for p in range(4)] if record_replay else []
    bottom_str = format_hand(st.bottom_cards) if record_replay else ""
    bid_log: List[str] = []

    while st.phase == Phase.BIDDING:
        p = int(st.current_player)
        ag = agents[p]
        lb = list(st.legal_bids())
        b = ag.select_bid(st, rng)
        if len(lb) > 1:
            bs = stats_map[ag.name]
            bs.nonforced_bids += 1
            if b > 0:
                bs.active_bids += 1
        if record_replay:
            tag = "(强制双王)" if len(lb) == 1 else ""
            bid_log.append(f"P{p}[{ag.label}]:{b}分{tag}")
        assert st.step_bid(b), f"Illegal bid {b} by {ag.name}"

    ll = int(st.landlord)
    M = int(st.highest_bid)
    forced_passout = (int(st.bids[ll]) == 0)
    ll_full_hand = format_hand(st.hands[ll]) if record_replay else ""

    def _ll_prob() -> float:
        if critic is None or device is None:
            return 0.5
        of = torch.from_numpy(encode_oracle_feature(st)).unsqueeze(0).to(device)
        hr, hl = encode_history_raw(st, 64)
        hr_t = torch.from_numpy(hr).unsqueeze(0).to(device)
        hl_t = torch.tensor([hl], dtype=torch.int32, device=device)
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pc = float(critic.predict_prob(of, hr_t, hl_t).item())
        return pc if int(st.current_player) == ll else (1.0 - pc)

    t0_ll_p = _ll_prob() if record_replay else 0.5
    moves_log: List[str] = []
    n_style_overrides = 0
    n_search_overrides = 0
    step_i = 0

    while not st.done:
        p = int(st.current_player)
        ag = agents[p]
        acts = st.legal_actions(4)
        if len(acts) == 1:
            idx, note = 0, ""
        else:
            idx, note = ag.select_play(st, acts, rng)
            act = acts[idx]
            bs = stats_map[ag.name]
            bs.play_decisions += 1
            total_rem = sum(sum(st.hands[q]) for q in range(4))
            is_free = st.last_move.is_pass()
            last_p = int(st.last_player)
            is_ll = (p == ll)
            last_is_tm = (not is_free) and (not is_ll) and (last_p >= 0) and (last_p != ll)

            # Telemetry
            if total_rem > 38 and any(a.logic.type in (MoveType.BOMB, MoveType.JOKER_BOMB) for a in acts):
                bs.early_bomb_opps += 1
                if act.logic.type in (MoveType.BOMB, MoveType.JOKER_BOMB):
                    bs.early_bombs += 1
            if total_rem > 44 and (st.hands[p][13] + st.hands[p][14] > 0):
                bs.early_wild_opps += 1
                if int(act.phys[13]) + int(act.phys[14]) > 0:
                    bs.early_wilds += 1
            if last_is_tm:
                bs.tm_follow_opps += 1
                if not act.logic.is_pass():
                    bs.tm_beats += 1
            if not act.logic.is_pass():
                bs.nonpass_plays += 1
                if act.logic.type in (
                    MoveType.TRIPLE_PAIR,
                    MoveType.PAIR_STRAIGHT,
                    MoveType.TRIPLE_STRAIGHT,
                    MoveType.BUTTERFLY,
                ):
                    bs.combo_plays += 1
            if is_free:
                bs.free_leads += 1
                if act.logic.type in (MoveType.SINGLE, MoveType.PAIR) and int(act.logic.rank) <= 6:
                    bs.small_leads += 1

            if "性格偏置" in note:
                n_style_overrides += 1
            if "Search改判" in note:
                n_search_overrides += 1

        act = acts[idx]
        p_ll_before = _ll_prob() if record_replay else 0.5
        st.step_play(act, validate=False)
        step_i += 1
        if record_replay and (not act.logic.is_pass() or note):
            role = "地主" if p == ll else ("下家" if (p - ll) % 4 == 1 else ("对家" if (p - ll) % 4 == 2 else "上家"))
            m_str = "PASS" if act.logic.is_pass() else f"{format_move(act.logic)}({format_hand(act.phys)})"
            moves_log.append(
                f"#{step_i:02d} P{p}[{ag.label}]({role},余{sum(st.hands[p]):2d}张) {m_str} | LL胜率={p_ll_before*100:4.1f}%{note}"
            )

    rewards = list(st.rewards())
    for p in range(4):
        won = (rewards[p] > 0)
        stats_map[agents[p].name].add_game(float(rewards[p]), is_ll=(p == ll), won=won)

    return {
        "seed": seed,
        "first_bidder": first_bidder,
        "seats": [a.label for a in agents],
        "seat_names": [a.name for a in agents],
        "landlord": ll,
        "multiplier": M,
        "forced_passout": forced_passout,
        "rewards": rewards,
        "winner_player": int(st.winner_player),
        "t0_ll_p": t0_ll_p,
        "steps": step_i,
        "n_style_overrides": n_style_overrides,
        "n_search_overrides": n_search_overrides,
        "init_hands": init_hands,
        "ll_full_hand": ll_full_hand,
        "bottom": bottom_str,
        "bid_log": bid_log,
        "moves_log": moves_log,
    }


def print_behavior_table(title: str, stats_map: Dict[str, BehaviorStats], order: List[str], labels: Dict[str, str]) -> None:
    print(f"\n=== {title} ===")
    hdr = f"{'角色':16s} | {'局数':>4s} | {'场均净分':>14s} | {'胜率':>6s} | {'坐庄%':>5s} | {'主动叫%':>7s} | {'早炸%':>6s} | {'早用王%':>7s} | {'压队友%':>7s} | {'组合牌%':>7s} | {'领出小%':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for name in order:
        bs = stats_map.get(name)
        if not bs or bs.games == 0:
            continue
        wr = 100.0 * bs.wins / bs.games
        llr = 100.0 * bs.ll_games / bs.games
        ab = 100.0 * bs.active_bids / max(1, bs.nonforced_bids)
        eb = 100.0 * bs.early_bombs / max(1, bs.early_bomb_opps)
        ew = 100.0 * bs.early_wilds / max(1, bs.early_wild_opps)
        tb = 100.0 * bs.tm_beats / max(1, bs.tm_follow_opps)
        cp = 100.0 * bs.combo_plays / max(1, bs.nonpass_plays)
        sl = 100.0 * bs.small_leads / max(1, bs.free_leads)
        sc = f"{bs.mean_score():+.3f}±{bs.ci95_score():.3f}"
        print(
            f"{labels.get(name, name):16s} | {bs.games:4d} | {sc:>14s} | {wr:5.1f}% | {llr:4.1f}% | "
            f"{ab:6.1f}% | {eb:5.1f}% | {ew:6.1f}% | {tb:6.1f}% | {cp:6.1f}% | {sl:6.1f}%"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scheme-A Multi-Persona Mixed-Table Tournament & Calibration")
    p.add_argument("--v3-search-ckpt", type=str, default="checkpoints/fiend_v3_exit_iter2/latest.pt")
    p.add_argument("--v3-bare-ckpt", type=str, default="checkpoints/fiend_v3_joint/best_joint.pt")
    p.add_argument("--v1-play-ckpt", type=str, default="checkpoints/play_v1/best_vs_heuristic.pt")
    p.add_argument("--v1-bid-ckpt", type=str, default="checkpoints/bid_joint_v2/best_joint.pt")
    p.add_argument("--num-deals", type=int, default=60, help="Deals per hero (4 seat rotations = 4x games)")
    p.add_argument("--base-seed", type=int, default=995000)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--save-replays", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    print("Loading v3 & v1 checkpoints...", flush=True)
    b_v3_s = load_checkpoint_bundle(args.v3_search_ckpt, device=device)
    b_v3_b = load_checkpoint_bundle(args.v3_bare_ckpt, device=device)
    b_v1_p = load_checkpoint_bundle(args.v1_play_ckpt, device=device)
    b_v1_b = load_checkpoint_bundle(args.v1_bid_ckpt, device=device)
    assert b_v3_s.critic is not None and b_v3_s.bidder is not None and b_v3_b.bidder is not None

    # Build the 6 stylized persona agents (3 on v3 backbone, 3 on v1 backbone)
    personas: Dict[str, StylizedTableAgent] = {}
    labels: Dict[str, str] = {}
    for pname, pcfg in BUILTIN_PERSONAS.items():
        if pcfg.base_tier == "v3":
            ag = StylizedTableAgent(b_v3_b.actors, b_v3_b.bidder, pcfg, history_window=64, device=device, use_bf16=True)
        else:
            ag = StylizedTableAgent(b_v1_p.actors, b_v1_b.bidder, pcfg, history_window=64, device=device, use_bf16=True)
        personas[pname] = ag
        labels[pname] = pcfg.label

    # Build the 3 Heroes to compare on identical mixed-persona tables:
    scfg = BeliefSearchConfig(history_window=64, num_threads=12, use_bf16=True, use_actor_aux_belief=True, seed=2026)
    hero_search = SearchTableAgent(
        b_v3_s.actors, b_v3_s.critic, b_v3_s.bidder, search_cfg=scfg, device=device,
        name="FIEND-v3-Search", label="原版FIEND(搜索)"
    )
    hero_bare = StylizedTableAgent(
        b_v3_b.actors, b_v3_b.bidder,
        PersonaConfig(name="FIEND-v3-Bare", label="原版FIEND(裸2ms)", base_tier="v3"),
        history_window=64, device=device, use_bf16=True,
    )
    hero_heur = HeuristicTableAgent(name="HeuristicBot", label="规则启发式")
    for h in (hero_search, hero_bare, hero_heur):
        labels[h.name] = h.label

    # Pre-sample identical (deal_seed, first_bidder, 3 distinct personas) schedule for all Heroes!
    rng_sched = np.random.default_rng(args.base_seed)
    pnames = list(BUILTIN_PERSONAS.keys())
    schedule = []
    for d in range(args.num_deals):
        d_seed = args.base_seed + d * 17 + 1
        fb = int(rng_sched.integers(0, 4))
        trio = list(rng_sched.choice(pnames, size=3, replace=False))
        schedule.append((d_seed, fb, trio))

    hero_summaries = {}
    search_replays: List[Dict] = []

    for hero in (hero_heur, hero_bare, hero_search):
        t0 = time.perf_counter()
        stats_map: Dict[str, BehaviorStats] = defaultdict(BehaviorStats)
        deal_hero_scores: List[float] = []
        deal_wins = 0
        deal_draws = 0
        deal_losses = 0
        rng_run = np.random.default_rng(args.base_seed + 999)
        is_search_hero = (hero.name == "FIEND-v3-Search")

        for idx_d, (d_seed, fb, trio) in enumerate(schedule):
            d_sum = 0.0
            for hero_seat in range(4):
                seats: List[Optional[TableAgent]] = [None] * 4
                seats[hero_seat] = hero
                k = 0
                for s_i in range(4):
                    if seats[s_i] is None:
                        seats[s_i] = personas[trio[k]]
                        k += 1
                rec = play_single_table_game(
                    seats,  # type: ignore[arg-type]
                    seed=d_seed,
                    first_bidder=fb,
                    rng=rng_run,
                    stats_map=stats_map,
                    critic=(b_v3_s.critic if (is_search_hero and idx_d < 20) else None),
                    device=(device if (is_search_hero and idx_d < 20) else None),
                    record_replay=(is_search_hero and idx_d < 20),
                )
                hero_r = float(rec["rewards"][hero_seat])
                d_sum += hero_r
                if is_search_hero and idx_d < 20:
                    rec["hero_seat"] = hero_seat
                    rec["hero_reward"] = hero_r
                    search_replays.append(rec)

            # Duplicate deal score = average over the 4 rotations (cancels deal luck!)
            deal_avg = d_sum / 4.0
            deal_hero_scores.append(deal_avg)
            if d_sum > 0:
                deal_wins += 1
            elif d_sum < 0:
                deal_losses += 1
            else:
                deal_draws += 1

        elapsed = time.perf_counter() - t0
        arr = np.asarray(deal_hero_scores, dtype=np.float64)
        mean_sc = float(arr.mean())
        ci95 = 1.96 * float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        bs_h = stats_map[hero.name]
        hero_summaries[hero.name] = (mean_sc, ci95, deal_wins, deal_draws, deal_losses, bs_h, elapsed)
        print(
            f"\n[{hero.label}] {args.num_deals} 副×4轮转={args.num_deals*4}局 ({elapsed:.1f}s) | "
            f"副战绩 {deal_wins}W-{deal_draws}D-{deal_losses}L | "
            f"复式场均净分 = {mean_sc:+.3f} ± {ci95:.3f} (95% CI) | "
            f"地主胜率={100.0*bs_h.ll_wins/max(1,bs_h.ll_games):.1f}% ({bs_h.ll_games}局) | "
            f"农民胜率={100.0*bs_h.p_wins/max(1,bs_h.p_games):.1f}% ({bs_h.p_games}局)",
            flush=True,
        )
        if is_search_hero:
            print(f"  Search stats: {hero.engine.stats_summary()}", flush=True)
            print_behavior_table(
                f"6大拟人对手 + {hero.label} 行为体检与混战积分榜 ({args.num_deals*4}局)",
                stats_map,
                [hero.name] + pnames,
                labels,
            )

    if args.save_replays and search_replays:
        out_p = Path(args.save_replays)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(search_replays, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved {len(search_replays)} replays to {out_p}", flush=True)


if __name__ == "__main__":
    main()
