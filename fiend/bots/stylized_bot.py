from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from fiend import (
    Action,
    GameState,
    MoveType,
    encode_bidding_feature,
    encode_history_raw,
    encode_state_feature,
)
from fiend.bots.heuristic_bot import HeuristicBot
from fiend.models.actor import SeatActor
from fiend.models.bidder import BiddingNet, HeuristicBidder
from fiend.models.critic import OracleCritic
from fiend.search.belief_search import BeliefSearchConfig, BeliefSearchEngine


@dataclass(frozen=True)
class PersonaConfig:
    """Interpretable inference-time style bias profile over a neural SeatActor + BiddingNet."""

    name: str
    label: str
    base_tier: str = "v3"  # "v3" (fiend_v3_joint) or "v1" (play_v1 + bid_joint_v2)
    # Bidding logit biases for (0, 1, 2, 3) and optional temperature (0.0 = greedy)
    bid_bias: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    bid_temp: float = 0.0
    # Play sampling temperature (0.0 = greedy on biased logits)
    play_temp: float = 0.0
    # Style logit biases (calibrated to ~[-2.8, +2.8] against typical actor logit gaps of 1..4)
    w_bomb_early: float = 0.0      # Bias on bombs when total_rem > early_bomb_thresh
    early_bomb_thresh: int = 38
    w_soft_bomb: float = 0.0       # Extra bias on wildcard-assisted bombs
    w_wild_early: float = 0.0      # Bias per wildcard spent when total_rem > 36 (1.5x for voluntary wild)
    w_follow_pass: float = 0.0     # Bias on PASS when following an enemy move
    w_beat_teammate: float = 0.0   # Bias on non-PASS when peasant faces a teammate's lead/move
    w_pass_teammate: float = 0.0   # Bias on PASS when peasant faces a teammate with <= my_cards
    w_block_ll: float = 0.0        # Bias on non-PASS when peasant faces landlord (1.5x when ll_cards <= 15)
    w_block_ll_high: float = 0.0   # Extra bias for blocking landlord with K/A/2/SJ/BJ single or pair
    w_combo: float = 0.0           # Bias on TRIPLE_PAIR / PAIR_STRAIGHT / TRIPLE_STRAIGHT / BUTTERFLY
    w_shed_per_card: float = 0.0   # Free-play bias proportional to cards shed
    w_lead_small: float = 0.0      # Free-play bias on small SINGLE / PAIR (rank <= 6, i.e. 3..9)


# 6 classic human-lobby archetypes mixing v3 (strong/experienced) and v1 (mid/casual) backbones
BUILTIN_PERSONAS: Dict[str, PersonaConfig] = {
    "Bomber": PersonaConfig(
        name="Bomber",
        label="炸弹狂人(v3)",
        base_tier="v3",
        bid_bias=(0.0, 1.5, 1.2, 0.8),
        bid_temp=0.0,
        play_temp=0.0,
        w_bomb_early=2.2,
        early_bomb_thresh=38,
        w_soft_bomb=0.4,
        w_follow_pass=-0.8,
    ),
    "Hoarder": PersonaConfig(
        name="Hoarder",
        label="铁公鸡憋炸(v3)",
        base_tier="v3",
        bid_bias=(0.0, -2.0, -2.0, -2.0),
        bid_temp=0.0,
        play_temp=0.0,
        w_bomb_early=-2.5,
        early_bomb_thresh=36,
        w_wild_early=-1.8,
        w_follow_pass=0.7,
    ),
    "Support": PersonaConfig(
        name="Support",
        label="顶牌工具人(v3)",
        base_tier="v3",
        bid_bias=(0.0, -1.0, -1.0, -1.0),
        bid_temp=0.0,
        play_temp=0.0,
        w_pass_teammate=2.8,
        w_block_ll=1.5,
        w_block_ll_high=0.8,
    ),
    "Selfish": PersonaConfig(
        name="Selfish",
        label="独狼抢跑(v1)",
        base_tier="v1",
        bid_bias=(0.0, 0.8, 0.8, 0.0),
        bid_temp=0.0,
        play_temp=0.25,
        w_beat_teammate=2.2,
        w_shed_per_card=0.15,
    ),
    "Gambler": PersonaConfig(
        name="Gambler",
        label="花哨赌徒(v1)",
        base_tier="v1",
        bid_bias=(0.0, 1.8, 1.8, 1.2),
        bid_temp=0.80,
        play_temp=0.75,
        w_combo=1.0,
    ),
    "SmallFirst": PersonaConfig(
        name="SmallFirst",
        label="先小后大(v1)",
        base_tier="v1",
        bid_bias=(0.0, -0.5, -0.5, -0.5),
        bid_temp=0.0,
        play_temp=0.30,
        w_lead_small=1.2,
        w_follow_pass=1.0,
    ),
}


def compute_persona_logit_bias(
    st: GameState,
    legal_actions: List[Action],
    persona: PersonaConfig,
) -> np.ndarray:
    """Compute interpretable per-action logit biases using strictly public state + action semantics."""
    n = len(legal_actions)
    bias = np.zeros((n,), dtype=np.float32)

    p = int(st.current_player)
    ll = int(st.landlord)
    is_ll = (p == ll)
    is_free = st.last_move.is_pass()
    last_p = int(st.last_player)
    last_is_teammate = (not is_free) and (not is_ll) and (last_p >= 0) and (last_p != ll)
    last_is_enemy = (not is_free) and (last_p >= 0) and ((p == ll) != (last_p == ll))

    hand_counts = [sum(st.hands[q]) for q in range(4)]
    my_cards = hand_counts[p]
    ll_cards = hand_counts[ll] if ll >= 0 else 25
    total_rem = sum(hand_counts)
    teammate_cards = hand_counts[last_p] if last_is_teammate else 99

    # Smooth phase weight: 1.0 in early/mid game, tapers to 0.0 in deep endgame
    bomb_phase = 1.0 if total_rem > persona.early_bomb_thresh else 0.0
    wild_phase = 1.0 if total_rem > 36 else 0.0
    ll_urgent = 1.5 if ll_cards <= 15 else 1.0

    for i, a in enumerate(legal_actions):
        mt = a.logic.type
        is_pass = (mt == MoveType.PASS)
        b = 0.0

        if is_pass:
            if last_is_enemy:
                b += persona.w_follow_pass
            if last_is_teammate and teammate_cards <= my_cards:
                b += persona.w_pass_teammate
            bias[i] = b
            continue

        # Non-PASS move semantics
        is_bomb = mt in (MoveType.BOMB, MoveType.JOKER_BOMB)
        wild_used = int(a.phys[13]) + int(a.phys[14])
        vol_wild = int(a.logic.voluntary_wild)

        if is_bomb:
            b += bomb_phase * persona.w_bomb_early
            if wild_used > 0:
                b += persona.w_soft_bomb

        if wild_used > 0 and wild_phase > 0.0 and persona.w_wild_early != 0.0:
            eff_w = float(wild_used) + 0.5 * float(vol_wild)
            b += wild_phase * persona.w_wild_early * eff_w

        if last_is_teammate:
            b += persona.w_beat_teammate

        if (not is_ll) and (not is_free) and (last_p == ll):
            b += ll_urgent * persona.w_block_ll
            if mt in (MoveType.SINGLE, MoveType.PAIR) and int(a.logic.rank) >= 10:  # K/A/2/SJ/BJ
                b += ll_urgent * persona.w_block_ll_high

        if mt in (MoveType.TRIPLE_PAIR, MoveType.PAIR_STRAIGHT, MoveType.TRIPLE_STRAIGHT, MoveType.BUTTERFLY):
            b += persona.w_combo

        if is_free:
            if persona.w_shed_per_card != 0.0:
                b += persona.w_shed_per_card * float(a.total)
            if persona.w_lead_small != 0.0 and mt in (MoveType.SINGLE, MoveType.PAIR) and int(a.logic.rank) <= 6:
                b += persona.w_lead_small

        bias[i] = b

    return bias


def _pack_single_state_inputs(
    st: GameState,
    legal_actions: List[Action],
    history_window: int,
    device: torch.device,
):
    n = len(legal_actions)
    p = int(st.current_player)
    s_feat = encode_state_feature(st)
    h_raw, h_len = encode_history_raw(st, history_window)
    raw_arr = np.zeros((n, 20), dtype=np.uint8)
    gcnts = np.ones((n,), dtype=np.int32)
    for i, a in enumerate(legal_actions):
        raw_arr[i, :15] = a.phys
        raw_arr[i, 15] = a.total
        raw_arr[i, 16] = int(a.logic.type)
        raw_arr[i, 17] = a.logic.rank
        raw_arr[i, 18] = a.logic.length
        raw_arr[i, 19] = a.logic.pad
    i = 0
    while i < n:
        j = i + 1
        while j < n and legal_actions[j].logic == legal_actions[i].logic:
            j += 1
        gcnts[i:j] = j - i
        i = j

    sf_t = torch.from_numpy(s_feat).unsqueeze(0).to(device)
    hr_t = torch.from_numpy(h_raw).unsqueeze(0).to(device)
    hl_t = torch.tensor([h_len], dtype=torch.int32, device=device)
    hand_t = torch.tensor([st.hands[p]], dtype=torch.uint8, device=device)
    raw_t = torch.from_numpy(raw_arr).to(device)
    env_ids_t = torch.zeros((n,), dtype=torch.int64, device=device)
    gcnts_t = torch.from_numpy(gcnts).to(device)
    return sf_t, hr_t, hl_t, raw_t, hand_t, env_ids_t, gcnts_t


def _sample_or_argmax(logits: np.ndarray, temp: float, rng: np.random.Generator) -> int:
    if temp <= 1e-6:
        return int(np.argmax(logits))
    scaled = (logits - float(np.max(logits))) / float(temp)
    probs = np.exp(np.clip(scaled, -40.0, 0.0))
    s = float(probs.sum())
    if s <= 0.0 or not np.isfinite(s):
        return int(np.argmax(logits))
    probs /= s
    return int(rng.choice(len(logits), p=probs))


class TableAgent:
    """Common single-seat agent interface for arbitrary 4-seat mixed-style tables."""

    name: str = "Agent"
    label: str = "Agent"

    def select_bid(self, st: GameState, rng: np.random.Generator) -> int:
        raise NotImplementedError

    def select_play(
        self, st: GameState, legal_actions: List[Action], rng: np.random.Generator
    ) -> Tuple[int, str]:
        raise NotImplementedError


class StylizedTableAgent(TableAgent):
    """Neural SeatActor + BiddingNet wrapped with interpretable PersonaConfig style biases."""

    def __init__(
        self,
        actors: List[SeatActor],
        bidder: Optional[BiddingNet],
        persona: PersonaConfig,
        history_window: int = 64,
        device: str | torch.device = "cuda",
        use_bf16: bool = True,
    ) -> None:
        self.actors = [a.eval() for a in actors]
        self.bidder = bidder.eval() if bidder is not None else None
        self.heur_bidder = HeuristicBidder(name="FallbackHeurBid")
        self.persona = persona
        self.name = persona.name
        self.label = persona.label
        self.history_window = int(history_window)
        self.device = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        self.use_bf16 = use_bf16 and (self.device.type == "cuda")

    @torch.no_grad()
    def select_bid(self, st: GameState, rng: np.random.Generator) -> int:
        lb = list(st.legal_bids())
        if len(lb) == 1:
            return int(lb[0])
        if self.bidder is None:
            bf = encode_bidding_feature(st)
            mk = np.zeros((1, 4), dtype=bool)
            for x in lb:
                mk[0, x] = True
            obs_b = {
                "bid_feats": bf[None, :],
                "legal_bid_masks": mk,
                "hands": np.array([st.hands[int(st.current_player)]], dtype=np.uint8),
            }
            return int(self.heur_bidder.select_bids(obs_b, np.array([0]))[0])

        bf_t = torch.from_numpy(encode_bidding_feature(st)).unsqueeze(0).to(self.device)
        mk_t = torch.zeros((1, 4), dtype=torch.bool, device=self.device)
        for x in lb:
            mk_t[0, x] = True
        logits_t, _ = self.bidder(bf_t, mk_t)
        logits = logits_t[0].to(torch.float32).cpu().numpy()
        bias = np.asarray(self.persona.bid_bias, dtype=np.float32)
        logits = logits + bias
        for b in range(4):
            if b not in lb:
                logits[b] = -1e9
        return _sample_or_argmax(logits, self.persona.bid_temp, rng)

    @torch.no_grad()
    def select_play(
        self, st: GameState, legal_actions: List[Action], rng: np.random.Generator
    ) -> Tuple[int, str]:
        if len(legal_actions) == 1:
            return 0, ""

        # Hard sanity guardrail: never miss an immediate 1-move win regardless of persona bias
        p = int(st.current_player)
        my_cards = sum(st.hands[p])
        for idx, a in enumerate(legal_actions):
            if (not a.logic.is_pass()) and int(a.total) == my_cards:
                return idx, ""

        rel_seat = (p - int(st.landlord) + 4) % 4
        sf_t, hr_t, hl_t, raw_t, hand_t, env_ids_t, gcnts_t = _pack_single_state_inputs(
            st, legal_actions, self.history_window, self.device
        )
        amp_ctx = torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)
        with amp_ctx:
            logits_t = self.actors[rel_seat](sf_t, hr_t, hl_t, raw_t, hand_t, env_ids_t, gcnts_t, prior_tau=0.0)
        base_logits = logits_t.to(torch.float32).cpu().numpy()
        bias = compute_persona_logit_bias(st, legal_actions, self.persona)
        eff_logits = base_logits + bias
        chosen = _sample_or_argmax(eff_logits, self.persona.play_temp, rng)
        base_top = int(np.argmax(base_logits))
        note = ""
        if chosen != base_top:
            from fiend.cli.play import format_move

            note = f" [性格偏置:{self.name} 原={format_move(legal_actions[base_top].logic)}->改={format_move(legal_actions[chosen].logic)}]"
        return chosen, note


class SearchTableAgent(TableAgent):
    """Original unbiased FIEND agent backed by BeliefSearchEngine (AuxSearchV2) + BiddingNet."""

    def __init__(
        self,
        actors: List[SeatActor],
        critic: OracleCritic,
        bidder: Optional[BiddingNet],
        search_cfg: Optional[BeliefSearchConfig] = None,
        device: str | torch.device = "cuda",
        name: str = "FIEND-v3-Search",
        label: str = "原版FIEND(搜索)",
    ) -> None:
        self.engine = BeliefSearchEngine(actors, critic, belief_net=None, cfg=search_cfg, device=device)
        self.bidder = bidder.eval() if bidder is not None else None
        self.device = self.engine.device
        self.name = name
        self.label = label

    @torch.no_grad()
    def select_bid(self, st: GameState, rng: np.random.Generator) -> int:
        lb = list(st.legal_bids())
        if len(lb) == 1:
            return int(lb[0])
        assert self.bidder is not None
        bf_t = torch.from_numpy(encode_bidding_feature(st)).unsqueeze(0).to(self.device)
        mk_t = torch.zeros((1, 4), dtype=torch.bool, device=self.device)
        for x in lb:
            mk_t[0, x] = True
        c_b, _, _ = self.bidder.act(bf_t, mk_t, greedy=True)
        return int(c_b.item())

    @torch.no_grad()
    def select_play(
        self, st: GameState, legal_actions: List[Action], rng: np.random.Generator
    ) -> Tuple[int, str]:
        if len(legal_actions) == 1:
            return 0, ""
        res = self.engine.search_state(st, legal_actions)
        note = ""
        if res.used_search and len(res.candidates) >= 2:
            greedy_c = max(res.candidates, key=lambda x: x[1])
            best_c = res.candidates[0]
            if best_c[0] != greedy_c[0]:
                from fiend.cli.play import format_move

                note = (
                    f" [Search改判! 贪婪={format_move(legal_actions[greedy_c[0]].logic)}"
                    f"(p={greedy_c[1]:.2f},EV={greedy_c[2]:.2f}) -> "
                    f"改出={format_move(legal_actions[best_c[0]].logic)}"
                    f"(p={best_c[1]:.2f},EV={best_c[2]:.2f})]"
                )
        return int(res.best_action_idx), note


class HeuristicTableAgent(TableAgent):
    """Rule-based HeuristicBidder + HeuristicBot wrapped as a single-seat TableAgent."""

    def __init__(self, name: str = "HeuristicBot", label: str = "规则启发式") -> None:
        self.name = name
        self.label = label
        self.bidder = HeuristicBidder(name=name)
        self.bot = HeuristicBot(name=name)

    def select_bid(self, st: GameState, rng: np.random.Generator) -> int:
        lb = list(st.legal_bids())
        if len(lb) == 1:
            return int(lb[0])
        bf = encode_bidding_feature(st)
        mk = np.zeros((1, 4), dtype=bool)
        for x in lb:
            mk[0, x] = True
        obs_b = {
            "bid_feats": bf[None, :],
            "legal_bid_masks": mk,
            "hands": np.array([st.hands[int(st.current_player)]], dtype=np.uint8),
        }
        return int(self.bidder.select_bids(obs_b, np.array([0]))[0])

    def select_play(
        self, st: GameState, legal_actions: List[Action], rng: np.random.Generator
    ) -> Tuple[int, str]:
        n = len(legal_actions)
        if n <= 1:
            return 0, ""
        p = int(st.current_player)
        raw_arr = np.zeros((n, 20), dtype=np.uint8)
        for i, a in enumerate(legal_actions):
            raw_arr[i, :15] = a.phys
            raw_arr[i, 15] = a.total
            raw_arr[i, 16] = int(a.logic.type)
            raw_arr[i, 17] = a.logic.rank
            raw_arr[i, 18] = a.logic.length
            raw_arr[i, 19] = a.logic.pad
        obs = {
            "offsets": np.array([0, n], dtype=np.int64),
            "raw_actions": raw_arr,
            "hands": np.array([st.hands[p]], dtype=np.uint8),
            "hand_counts": np.array([[sum(st.hands[q]) for q in range(4)]], dtype=np.uint8),
            "current_players": np.array([p], dtype=np.int8),
            "landlords": np.array([int(st.landlord)], dtype=np.int8),
            "last_players": np.array([int(st.last_player)], dtype=np.int8),
            "last_moves": np.array(
                [[int(st.last_move.type), int(st.last_move.rank), int(st.last_move.length), int(st.last_move.pad)]],
                dtype=np.uint8,
            ),
        }
        return int(self.bot.select_actions(obs, np.array([0], dtype=np.int64))[0]), ""
