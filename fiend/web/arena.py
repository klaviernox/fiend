"""Spectator arena engine wrapping fiend.GameState, visual suits, AI controllers, and timeline replay."""
from __future__ import annotations

import copy
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from fiend import (
    Action,
    BiddingMode,
    GameState,
    Move,
    MoveType,
    Phase,
    WinnerTeam,
)
from fiend.cli.play import AIInspector, RANK_NAMES, ROLE_NAMES, format_hand, format_move

# Standard poker display order (high to low: BJ, SJ, 2, A, K, Q, J, 10, 9, 8, 7, 6, 5, 4, 3)
DISPLAY_RANK_ORDER: Tuple[int, ...] = (14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
SUIT_SYMBOLS: Tuple[str, ...] = ("S", "H", "C", "D")  # Spade, Heart, Club, Diamond


@dataclass(frozen=True)
class VisualCard:
    """Single physical card in a 2-deck 108-card game."""

    id: int
    rank_idx: int  # 0=3 .. 12=2, 13=SJ, 14=BJ
    rank: str
    suit: str      # 'S', 'H', 'C', 'D', 'SJ', 'BJ'
    is_bottom: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "rank_idx": self.rank_idx,
            "rank": self.rank,
            "suit": self.suit,
            "is_bottom": self.is_bottom,
        }


@dataclass
class DecisionInsight:
    """Structured AI decision explanation for the spectator panel."""

    seat: int
    phase: str
    chosen_label: str
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    ll_win_prob: Optional[float] = None
    elapsed_ms: float = 0.0
    used_search: bool = False
    metric: str = "policy_prob"  # "policy_prob" | "search_ev"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seat": self.seat,
            "phase": self.phase,
            "chosen_label": self.chosen_label,
            "candidates": self.candidates,
            "ll_win_prob": self.ll_win_prob,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "used_search": self.used_search,
            "metric": self.metric,
        }


class SeatController(Protocol):
    """Extensible controller interface so future AI styles or human seats plug in cleanly."""

    name: str
    style: str

    def choose_bid(self, st: GameState) -> Tuple[int, DecisionInsight]: ...

    def choose_play(self, st: GameState, actions: List[Action]) -> Tuple[int, DecisionInsight]: ...


class InspectorSeatController:
    """Seat controller backed by FIEND's AIInspector (Policy/Bidder/Critic/optional BeliefSearch)."""

    def __init__(self, inspector: AIInspector, name: str = "FIEND", style: str = "v3_robust") -> None:
        self.inspector = inspector
        self.name = name
        self.style = style

    def choose_bid(self, st: GameState) -> Tuple[int, DecisionInsight]:
        t0 = time.perf_counter()
        best_bid, ranked, val = self.inspector.inspect_bidding(st)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        bid_lbl = "不叫" if best_bid == 0 else f"{best_bid}分"
        cands = [
            {
                "label": "不叫" if b == 0 else f"{b}分",
                "prob": round(float(p), 4),
                "value": round(float(val), 3) if (val is not None and b == best_bid) else None,
            }
            for b, p in ranked
        ]
        return best_bid, DecisionInsight(
            seat=int(st.current_player),
            phase="bidding",
            chosen_label=bid_lbl,
            candidates=cands,
            ll_win_prob=None,
            elapsed_ms=dt_ms,
        )

    def choose_play(self, st: GameState, actions: List[Action]) -> Tuple[int, DecisionInsight]:
        t0 = time.perf_counter()
        chosen_idx, top_list, ll_prob = self.inspector.inspect_play(st, actions, top_k=4)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        chosen_act = actions[chosen_idx]
        sres = getattr(self.inspector, "last_search_result", None)
        used_search = bool(sres is not None and sres.used_search and sres.candidates)
        if used_search:
            cands = [
                {
                    "label": format_move(actions[idx].logic),
                    "cards": "" if actions[idx].logic.is_pass() else format_hand(actions[idx].phys),
                    "prob": round(float(pr), 4),
                    "search_ev": round(float(ev), 4),
                }
                for idx, pr, ev, _comb in sres.candidates[:4]
            ]
        else:
            cands = [
                {
                    "label": format_move(act.logic),
                    "cards": "" if act.logic.is_pass() else format_hand(act.phys),
                    "prob": round(float(prob), 4),
                }
                for _, act, prob in top_list
            ]
        return chosen_idx, DecisionInsight(
            seat=int(st.current_player),
            phase="playing",
            chosen_label=format_move(chosen_act.logic),
            candidates=cands,
            ll_win_prob=round(float(ll_prob), 4) if ll_prob is not None else None,
            elapsed_ms=dt_ms,
            used_search=used_search,
            metric="search_ev" if used_search else "policy_prob",
        )


def _sort_visual_cards(cards: List[VisualCard], group_bombs: bool = False) -> List[VisualCard]:
    """Sort cards in familiar Doudizhu high-to-low order (optionally surfacing 4+ bombs first)."""
    suit_ord = {"BJ": 0, "SJ": 1, "S": 2, "H": 3, "C": 4, "D": 5}
    if not group_bombs:
        return sorted(cards, key=lambda c: (-c.rank_idx, suit_ord.get(c.suit, 9), c.id))
    counts: Dict[int, int] = {}
    for c in cards:
        counts[c.rank_idx] = counts.get(c.rank_idx, 0) + 1

    def _key(c: VisualCard) -> Tuple[int, int, int, int]:
        if c.rank_idx >= 13:
            return (0, -c.rank_idx, suit_ord.get(c.suit, 9), c.id)
        is_bomb = 1 if counts.get(c.rank_idx, 0) >= 4 else 2
        return (is_bomb, -c.rank_idx, suit_ord.get(c.suit, 9), c.id)

    return sorted(cards, key=_key)


def _deal_visual_suits(
    hands_counts: Sequence[Sequence[int]],
    bottom_counts: Sequence[int],
    seed: int,
) -> Tuple[List[List[VisualCard]], List[VisualCard]]:
    """Assign deterministic 2-deck suits matching GameState's exact 15-dim rank counts."""
    rng = random.Random(seed ^ 0x5F3759DF)
    pools: Dict[int, List[VisualCard]] = {}
    cid = 1
    for r in range(13):
        rank_cards = [VisualCard(id=cid + k, rank_idx=r, rank=RANK_NAMES[r], suit=SUIT_SYMBOLS[k % 4]) for k in range(8)]
        cid += 8
        rng.shuffle(rank_cards)
        pools[r] = rank_cards
    pools[13] = [VisualCard(id=cid + k, rank_idx=13, rank="SJ", suit="SJ") for k in range(2)]
    cid += 2
    pools[14] = [VisualCard(id=cid + k, rank_idx=14, rank="BJ", suit="BJ") for k in range(2)]

    seat_hands: List[List[VisualCard]] = [[] for _ in range(4)]
    for seat in range(4):
        for r in range(15):
            cnt = int(hands_counts[seat][r])
            for _ in range(cnt):
                seat_hands[seat].append(pools[r].pop())
        seat_hands[seat] = _sort_visual_cards(seat_hands[seat])

    bottom_cards: List[VisualCard] = []
    for r in range(15):
        cnt = int(bottom_counts[r])
        for _ in range(cnt):
            c = pools[r].pop()
            bottom_cards.append(VisualCard(id=c.id, rank_idx=c.rank_idx, rank=c.rank, suit=c.suit, is_bottom=True))
    bottom_cards = _sort_visual_cards(bottom_cards)
    return seat_hands, bottom_cards


class SpectatorArena:
    """Thread-safe local 4-seat game arena with full step timeline & replay scrubbing."""

    def __init__(
        self,
        controllers: Sequence[SeatController],
        *,
        seed: Optional[int] = None,
        bidding_mode: BiddingMode = BiddingMode.STANDARD,
        ckpt_label: str = "HeuristicBot",
    ) -> None:
        if len(controllers) != 4:
            raise ValueError("SpectatorArena requires exactly 4 SeatController instances")
        self.controllers: List[SeatController] = list(controllers)
        self.bidding_mode = bidding_mode
        self.ckpt_label = ckpt_label
        self._lock = threading.RLock()

        self.seed: int = 0
        self.st = GameState()
        self.seat_hands: List[List[VisualCard]] = [[] for _ in range(4)]
        self.bottom_cards: List[VisualCard] = []
        self.bottom_revealed: bool = False
        self.bottom_played_ids: set[int] = set()

        # Table display per seat: None | {"type": "pass"|"bid"|"play", ...}
        self.seat_table: List[Optional[Dict[str, Any]]] = [None, None, None, None]
        self.last_trick_leader: int = -1
        self.ll_win_curve: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.last_insight: Optional[DecisionInsight] = None
        self.timeline: List[Dict[str, Any]] = []
        self.view_index: int = 0  # index into timeline (tracks head when live)

        self.new_game(seed=seed)

    def _remaining_ui_counts(self) -> List[int]:
        """15-cell remaining unplayed card counts across all 4 hands + unrevealed bottom in UI order [BJ,SJ,2,A..3]."""
        tot = [0] * 15
        for q in range(4):
            h = self.st.hands[q]
            for r in range(15):
                tot[r] += int(h[r])
        if not self.bottom_revealed and self.st.phase == Phase.BIDDING:
            for r in range(15):
                tot[r] += int(self.st.bottom_cards[r])
        return [tot[r] for r in DISPLAY_RANK_ORDER]

    def _build_snapshot(self, step_num: int, event_text: str) -> Dict[str, Any]:
        phase_str = "bidding" if self.st.phase == Phase.BIDDING else ("done" if self.st.done else "playing")
        ll = int(self.st.landlord)
        cp = -1 if self.st.done else int(self.st.current_player)
        winner_team = None
        if self.st.done:
            wt = self.st.winner_team
            if wt == WinnerTeam.LANDLORD:
                winner_team = "landlord"
            elif wt == WinnerTeam.PEASANTS:
                winner_team = "peasants"

        seats_payload = []
        for s in range(4):
            role = ROLE_NAMES[(s - ll + 4) % 4] if ll >= 0 else f"座位 P{s}"
            seats_payload.append(
                {
                    "seat": s,
                    "name": f"P{s} · {self.controllers[s].name}",
                    "style": self.controllers[s].style,
                    "role": role,
                    "is_landlord": (s == ll),
                    "is_active": (s == cp),
                    "bid": int(self.st.bids[s]),
                    "rem_count": len(self.seat_hands[s]),
                    "hand": [c.to_dict() for c in self.seat_hands[s]],
                    "table": copy.deepcopy(self.seat_table[s]),
                }
            )

        bottom_payload = [
            {**c.to_dict(), "played": (c.id in self.bottom_played_ids)}
            for c in self.bottom_cards
        ]

        return {
            "step": step_num,
            "seed": self.seed,
            "ckpt_label": self.ckpt_label,
            "phase": phase_str,
            "done": bool(self.st.done),
            "landlord": ll,
            "first_bidder": int(self.st.first_bidder),
            "highest_bid": int(self.st.highest_bid),
            "current_player": cp,
            "last_player": int(self.st.last_player),
            "last_move_label": "" if self.st.last_move.is_pass() else format_move(self.st.last_move),
            "winner_player": int(self.st.winner_player) if self.st.done else -1,
            "winner_team": winner_team,
            "bottom_revealed": self.bottom_revealed,
            "bottom_cards": bottom_payload,
            "remaining_ui": self._remaining_ui_counts(),
            "seats": seats_payload,
            "ll_win_curve": list(self.ll_win_curve),
            "last_insight": self.last_insight.to_dict() if self.last_insight is not None else None,
            "event_text": event_text,
            "history": list(self.events),
        }

    def new_game(self, seed: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            self.seed = int(seed) if seed is not None else random.randint(1, 9_999_999)
            self.st = GameState()
            self.st.reset(self.seed, self.bidding_mode)
            self.bottom_revealed = (self.st.phase != Phase.BIDDING)
            self.bottom_played_ids = set()
            if self.bottom_revealed and self.st.landlord >= 0:
                ll = int(self.st.landlord)
                # In RANDOM bidding mode GameState already merged bottom_cards into st.hands[ll].
                # Split them back before assigning 2-deck suits so bottom_cards & is_bottom stay accurate.
                pre_hands = [[int(x) for x in self.st.hands[s]] for s in range(4)]
                bottom_vec = [int(x) for x in self.st.bottom_cards]
                if all(pre_hands[ll][r] >= bottom_vec[r] for r in range(15)) and sum(bottom_vec) > 0:
                    for r in range(15):
                        pre_hands[ll][r] -= bottom_vec[r]
                    self.seat_hands, self.bottom_cards = _deal_visual_suits(
                        pre_hands, bottom_vec, self.seed
                    )
                    self.seat_hands[ll] = _sort_visual_cards(self.seat_hands[ll] + list(self.bottom_cards))
                else:
                    self.seat_hands, self.bottom_cards = _deal_visual_suits(
                        self.st.hands, [0] * 15, self.seed
                    )
            else:
                self.seat_hands, self.bottom_cards = _deal_visual_suits(
                    self.st.hands, self.st.bottom_cards, self.seed
                )
            self.seat_table = [None, None, None, None]
            self.last_trick_leader = -1
            self.ll_win_curve = []
            self.events = []
            self.last_insight = None
            self.timeline = []
            self.view_index = 0

            init_msg = (
                f"新局发牌完成 (Seed #{self.seed})，P{self.st.landlord} 成为地主先出牌"
                if self.bottom_revealed and self.st.landlord >= 0
                else f"新局发牌完成 (Seed #{self.seed})，由 P{self.st.current_player} 先叫分"
            )
            snap = self._build_snapshot(0, init_msg)
            self.timeline.append(snap)
            return self.get_view_state()

    def _consume_played_visual_cards(self, seat: int, phys_counts: Sequence[int]) -> List[VisualCard]:
        """Remove exact played cards from `seat_hands[seat]` and return them sorted high-to-low."""
        hand = self.seat_hands[seat]
        taken: List[VisualCard] = []
        remaining: List[VisualCard] = []
        need = [int(x) for x in phys_counts]
        # Prefer consuming non-bottom cards or natural order; track played bottom IDs for top bar dimming
        for c in hand:
            if need[c.rank_idx] > 0:
                need[c.rank_idx] -= 1
                taken.append(c)
                if c.is_bottom:
                    self.bottom_played_ids.add(c.id)
            else:
                remaining.append(c)
        self.seat_hands[seat] = _sort_visual_cards(remaining)
        return _sort_visual_cards(taken)

    def step_live(self) -> Dict[str, Any]:
        """Advance the live GameState by exactly one AI decision (bid or play)."""
        with self._lock:
            if self.st.done:
                self.view_index = len(self.timeline) - 1
                return self.get_view_state()

            p = int(self.st.current_player)
            ctrl = self.controllers[p]
            step_num = len(self.timeline)

            if self.st.phase == Phase.BIDDING:
                bid_val, insight = ctrl.choose_bid(self.st)
                self.last_insight = insight
                prev_redeal = int(self.st.redeal_count)
                self.st.step_bid(bid_val)
                bid_lbl = "不叫" if bid_val == 0 else f"{bid_val}分"

                if int(self.st.redeal_count) > prev_redeal:
                    # All 4 passed -> GameState auto-redealt with fresh hands!
                    self.seat_hands, self.bottom_cards = _deal_visual_suits(
                        self.st.hands, self.st.bottom_cards, self.seed + int(self.st.redeal_count) * 997
                    )
                    self.seat_table = [None, None, None, None]
                    ev_txt = f"四家均不叫，系统重新发牌（第 {self.st.redeal_count} 次重发）"
                    self.events.append({"step": step_num, "seat": p, "phase": "bidding", "text": ev_txt, "badge": "重发"})
                else:
                    self.seat_table[p] = {"type": "bid", "bid": bid_val, "label": bid_lbl}
                    ev_txt = f"P{p} 叫分：{bid_lbl}"
                    self.events.append({"step": step_num, "seat": p, "phase": "bidding", "text": ev_txt, "badge": bid_lbl})

                    # Check if bidding just concluded and transitioned to PLAYING!
                    if self.st.phase == Phase.PLAYING:
                        ll = int(self.st.landlord)
                        self.bottom_revealed = True
                        self.seat_hands[ll] = _sort_visual_cards(self.seat_hands[ll] + list(self.bottom_cards))
                        # Clear bid callouts and enter playing cleanly
                        self.seat_table = [None, None, None, None]
                        ev_txt = f"P{p} 叫 {bid_lbl} -> 确定 P{ll} 为地主（{self.st.highest_bid}分），翻开 8 张底牌"
                        self.events[-1]["text"] = ev_txt
                        # Initial OracleCritic estimate right at start of playing
                        init_ll_p = None
                        if isinstance(ctrl, InspectorSeatController):
                            init_ll_p = ctrl.inspector.predict_landlord_win_prob(self.st)
                        if init_ll_p is not None:
                            self.ll_win_curve.append({"step": step_num, "prob": round(float(init_ll_p), 4)})

                snap = self._build_snapshot(step_num, ev_txt)
                self.timeline.append(snap)
                self.view_index = len(self.timeline) - 1
                return self.get_view_state()

            # PLAYING phase
            actions = list(self.st.legal_actions(4))
            chosen_idx, insight = ctrl.choose_play(self.st, actions)
            act = actions[chosen_idx]
            self.last_insight = insight

            # If starting a fresh trick (leading freely), clear all 4 seats' previous table plays first
            is_free_lead = self.st.last_move.is_pass()
            if is_free_lead:
                self.seat_table = [None, None, None, None]

            self.st.step_play(act, validate=True)

            if insight.ll_win_prob is not None:
                self.ll_win_curve.append({"step": step_num, "prob": insight.ll_win_prob})

            if act.logic.is_pass():
                self.seat_table[p] = {"type": "pass", "label": "不出"}
                ev_txt = f"P{p} 不出"
                badge = "不出"
            else:
                played_visual = self._consume_played_visual_cards(p, act.phys)
                move_lbl = format_move(act.logic)
                is_bomb = act.logic.type in (MoveType.BOMB, MoveType.JOKER_BOMB)
                has_wild = bool(act.phys[13] > 0 or act.phys[14] > 0) and act.logic.type != MoveType.JOKER_BOMB
                self.seat_table[p] = {
                    "type": "play",
                    "label": move_lbl,
                    "cards": [c.to_dict() for c in played_visual],
                    "is_bomb": is_bomb,
                    "has_wild": has_wild,
                    "is_lead": is_free_lead,
                }
                self.last_trick_leader = p
                ev_txt = f"P{p} 出牌：{move_lbl} ({format_hand(act.phys)})"
                badge = move_lbl

            if self.st.done:
                wt_lbl = "地主胜" if self.st.winner_team == WinnerTeam.LANDLORD else "农民胜"
                ev_txt = f"{ev_txt} — 对局结束！P{self.st.winner_player} 出完，{wt_lbl}！"
                final_prob = 1.0 if self.st.winner_team == WinnerTeam.LANDLORD else 0.0
                self.ll_win_curve.append({"step": step_num, "prob": final_prob})

            self.events.append({"step": step_num, "seat": p, "phase": "playing", "text": ev_txt, "badge": badge})
            snap = self._build_snapshot(step_num, ev_txt)
            self.timeline.append(snap)
            self.view_index = len(self.timeline) - 1
            return self.get_view_state()

    def seek(self, step_idx: int) -> Dict[str, Any]:
        with self._lock:
            if not self.timeline:
                return {}
            self.view_index = max(0, min(len(self.timeline) - 1, int(step_idx)))
            return self.get_view_state()

    def step_prev(self) -> Dict[str, Any]:
        with self._lock:
            self.view_index = max(0, self.view_index - 1)
            return self.get_view_state()

    def step_next(self) -> Dict[str, Any]:
        """If viewing history, move forward 1 recorded step; if at head, advance live AI by 1 step."""
        with self._lock:
            if self.view_index < len(self.timeline) - 1:
                self.view_index += 1
                return self.get_view_state()
            return self.step_live()

    def get_view_state(self) -> Dict[str, Any]:
        with self._lock:
            snap = copy.deepcopy(self.timeline[self.view_index])
            snap["view_step"] = self.view_index
            snap["total_steps"] = len(self.timeline) - 1
            snap["at_live_head"] = (self.view_index == len(self.timeline) - 1)
            snap["game_done"] = bool(self.st.done)
            return snap

    def export_replay(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "format": "fiend_arena_replay_v1",
                "seed": self.seed,
                "ckpt_label": self.ckpt_label,
                "landlord": int(self.st.landlord),
                "highest_bid": int(self.st.highest_bid),
                "winner_player": int(self.st.winner_player) if self.st.done else -1,
                "winner_team": (
                    "landlord" if self.st.winner_team == WinnerTeam.LANDLORD
                    else ("peasants" if self.st.winner_team == WinnerTeam.PEASANTS else None)
                ) if self.st.done else None,
                "total_steps": len(self.timeline) - 1,
                "timeline": copy.deepcopy(self.timeline),
            }
