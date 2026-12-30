from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fiend import (
    MAX_COUNTS,
    Action,
    GameState,
    Move,
    MoveType,
    generate_legal_actions,
)
from fiend.cli.play import RANK_NAMES, format_hand, format_move

# Standard FIEND rank index order: 0=3, 1=4, ..., 10=K, 11=A, 12=2, 13=SJ, 14=BJ
_TOKEN_TO_RANK: Dict[str, int] = {
    "3": 0, "4": 1, "5": 2, "6": 3, "7": 4, "8": 5, "9": 6,
    "10": 7, "T": 7, "J": 8, "Q": 9, "K": 10, "A": 11, "2": 12,
    "SJ": 13, "S": 13, "XW": 13, "SMALL": 13, "小王": 13, "小": 13,
    "BJ": 14, "B": 14, "DW": 14, "BIG": 14, "大王": 14, "大": 14,
}

# Top-left web-game card counter display order: BJ, SJ, 2, A, K, Q, J, 10, 9, 8, 7, 6, 5, 4, 3
UI_COUNTER_RANK_ORDER: Tuple[int, ...] = (14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
_MAX_COUNTS_LIST: List[int] = [int(x) for x in MAX_COUNTS]

_PASS_TOKENS = {"PASS", "P", "不出", "过", "过牌", "要不起", "NONE", ""}


def is_pass_spec(spec: Any) -> bool:
    if spec is None:
        return False
    if isinstance(spec, bool):
        return spec
    if isinstance(spec, str):
        return spec.strip().upper() in _PASS_TOKENS
    return False


def parse_cards(spec: Any) -> List[int]:
    """Parse card specification into a 15-element rank count list [3..2, SJ, BJ].

    Accepts:
      - None / "" -> all zeros
      - 15-element list/tuple of ints -> validated copy
      - Dict mapping rank names (e.g. {"BJ": 1, "A": 4}) -> counts
      - String tokens separated by space/comma, supporting shorthand like "9x6", "A*4", "大王 小王 10 J"
    """
    counts = [0] * 15
    if spec is None:
        return counts

    if isinstance(spec, dict):
        for k, v in spec.items():
            tok = str(k).strip().upper()
            if tok not in _TOKEN_TO_RANK:
                raise ValueError(f"Unknown rank key in card dict: {k!r}")
            cnt = int(v)
            if cnt < 0:
                raise ValueError(f"Negative count for rank {k!r}: {cnt}")
            counts[_TOKEN_TO_RANK[tok]] += cnt
        return counts

    if isinstance(spec, (list, tuple)) and len(spec) == 15 and all(isinstance(x, (int, float)) for x in spec):
        counts = [int(x) for x in spec]
        if any(c < 0 for c in counts):
            raise ValueError(f"Negative card count in list: {counts}")
        return counts

    if isinstance(spec, (list, tuple)):
        tokens = [str(x).strip() for x in spec if str(x).strip()]
    elif isinstance(spec, str):
        s = spec.strip()
        if not s or s.upper() in _PASS_TOKENS:
            return counts
        tokens = [t for t in re.split(r"[\s,，、;]+", s) if t]
    else:
        raise ValueError(f"Unsupported card spec type: {type(spec).__name__}")

    for raw_tok in tokens:
        tok_u = raw_tok.upper()
        if tok_u in _PASS_TOKENS:
            continue
        m = re.match(r"^([A-Z0-9\u4e00-\u9fff]+)[xX\*](\d+)$", tok_u)
        if m:
            r_tok, mult = m.group(1), int(m.group(2))
        else:
            r_tok, mult = tok_u, 1
        if r_tok not in _TOKEN_TO_RANK:
            raise ValueError(f"Unknown card token: {raw_tok!r}")
        counts[_TOKEN_TO_RANK[r_tok]] += mult

    return counts


def parse_unseen_counter(spec: Any, ui_order: bool = False) -> Optional[List[int]]:
    """Parse top-left unseen card counter into 15-element FIEND rank order [3..2, SJ, BJ].

    Accepts:
      - None -> None
      - Dict {"BJ": 1, "SJ": 1, "2": 5, ..., "3": 8}
      - 15-element int list (in UI display order [BJ,SJ,2,A..3] if ui_order=True, else FIEND order [3..2,SJ,BJ])
    """
    if spec is None:
        return None
    if isinstance(spec, dict):
        return parse_cards(spec)
    if isinstance(spec, (list, tuple)) and len(spec) == 15:
        vals = [int(x) for x in spec]
        if any(v < 0 for v in vals):
            raise ValueError(f"Negative unseen counter value: {vals}")
        if ui_order:
            out = [0] * 15
            for ui_i, r_idx in enumerate(UI_COUNTER_RANK_ORDER):
                out[r_idx] = vals[ui_i]
            return out
        return vals
    raise ValueError(f"Invalid unseen_counter spec: {spec!r}")


def _validate_counts_bounds(counts: Sequence[int], label: str = "cards") -> None:
    for r in range(15):
        if counts[r] < 0 or counts[r] > _MAX_COUNTS_LIST[r]:
            raise ValueError(f"{label} rank {RANK_NAMES[r]} count {counts[r]} out of bounds [0, {_MAX_COUNTS_LIST[r]}]")


def resolve_observed_action(
    phys: Sequence[int],
    last_move: Move,
    move_hint: Optional[Dict[str, Any]] = None,
) -> Optional[Action]:
    """Disambiguate observed physical cards played against `last_move` into a legal FIEND `Action`.

    Uses C++ `generate_legal_actions(phys, last_move, 4)` so every returned action is guaranteed
    to consume exact `phys` and strictly beat `last_move`. Returns None if no legal interpretation exists.
    """
    phys_list = [int(x) for x in phys]
    tot = sum(phys_list)
    if tot == 0:
        if last_move.is_pass():
            return None  # Cannot PASS on free play!
        return Action([0] * 15, Move(MoveType.PASS, 0, 0, 0))

    for r in range(15):
        if phys_list[r] < 0 or phys_list[r] > _MAX_COUNTS_LIST[r]:
            return None

    legal = generate_legal_actions(phys_list, last_move, 4)
    exact = [a for a in legal if int(a.total) == tot and list(a.phys) == phys_list]
    if not exact:
        return None

    if move_hint:
        ht = move_hint.get("type")
        hr = move_hint.get("rank")
        hl = move_hint.get("length")
        filtered = exact
        if ht is not None:
            if isinstance(ht, str):
                ht_val = getattr(MoveType, ht.upper(), None)
            else:
                ht_val = MoveType(int(ht))
            if ht_val is not None:
                filtered = [a for a in filtered if a.logic.type == ht_val]
        if hr is not None:
            filtered = [a for a in filtered if int(a.logic.rank) == int(hr)]
        if hl is not None:
            filtered = [a for a in filtered if int(a.logic.length) == int(hl)]
        if filtered:
            exact = filtered

    # Deterministic dominance preference if wildcards allow multiple logical declarations:
    # Prefer JOKER_BOMB > BOMB > higher rank > longer length
    def _pref_key(a: Action) -> Tuple[int, int, int, int]:
        mt = a.logic.type
        is_jb = 1 if mt == MoveType.JOKER_BOMB else 0
        is_b = 1 if mt == MoveType.BOMB else 0
        return (is_jb, is_b, int(a.logic.rank), int(a.logic.length))

    exact.sort(key=_pref_key, reverse=True)
    return exact[0]


@dataclass
class _SessionSnapshot:
    phase: str
    my_seat: int
    first_bidder: int
    my_hand: List[int]
    bottom_cards: List[int]
    has_bottom_cards: bool
    landlord: int
    highest_bid: int
    highest_bidder: int
    bidding_turns: int
    bids: List[int]
    played_cards: List[List[int]]
    rem_counts: List[int]
    current_player: int
    last_move: Move
    last_player: int
    pass_count: int
    hist_players: List[int]
    hist_actions: List[Action]
    done: bool
    winner_player: int
    force_first_bidder_on_passout: bool


class LiveTableSession:
    """Imperfect-information live game state tracker for real-world human/web play.

    Tracks strictly public table state + `my_seat`'s own private hand, never requiring
    unknown opponent hands. Materializes a conservation-valid `GameState` via C++
    `setup_live_bidding` / `setup_live_playing` whose features and `RolloutBatch` worlds
    are bit-for-bit identical to omniscient simulation.
    """

    def __init__(self, my_seat: int = 0, force_first_bidder_on_passout: bool = True) -> None:
        self.my_seat: int = int(my_seat)
        self.force_first_bidder_on_passout: bool = bool(force_first_bidder_on_passout)
        self._undo_stack: List[_SessionSnapshot] = []
        self.reset(my_seat=self.my_seat)

    def reset(self, my_seat: Optional[int] = None) -> None:
        if my_seat is not None:
            self.my_seat = int(my_seat)
        self.phase: str = "waiting"
        self.first_bidder: int = 0
        self.my_hand: List[int] = [0] * 15
        self.bottom_cards: List[int] = [0] * 15
        self.has_bottom_cards: bool = False
        self.landlord: int = -1
        self.highest_bid: int = 0
        self.highest_bidder: int = -1
        self.bidding_turns: int = 0
        self.bids: List[int] = [-1, -1, -1, -1]
        self.played_cards: List[List[int]] = [[0] * 15 for _ in range(4)]
        self.rem_counts: List[int] = [25, 25, 25, 25]
        self.current_player: int = 0
        self.last_move: Move = Move()
        self.last_player: int = -1
        self.pass_count: int = 0
        self.hist_players: List[int] = []
        self.hist_actions: List[Action] = []
        self.done: bool = False
        self.winner_player: int = -1
        self._undo_stack.clear()

    def _snapshot(self) -> _SessionSnapshot:
        return _SessionSnapshot(
            phase=self.phase,
            my_seat=self.my_seat,
            first_bidder=self.first_bidder,
            my_hand=list(self.my_hand),
            bottom_cards=list(self.bottom_cards),
            has_bottom_cards=self.has_bottom_cards,
            landlord=self.landlord,
            highest_bid=self.highest_bid,
            highest_bidder=self.highest_bidder,
            bidding_turns=self.bidding_turns,
            bids=list(self.bids),
            played_cards=[list(x) for x in self.played_cards],
            rem_counts=list(self.rem_counts),
            current_player=self.current_player,
            last_move=Move(self.last_move.type, self.last_move.rank, self.last_move.length, self.last_move.pad),
            last_player=self.last_player,
            pass_count=self.pass_count,
            hist_players=list(self.hist_players),
            hist_actions=list(self.hist_actions),
            done=self.done,
            winner_player=self.winner_player,
            force_first_bidder_on_passout=self.force_first_bidder_on_passout,
        )

    def _restore(self, snap: _SessionSnapshot) -> None:
        self.phase = snap.phase
        self.my_seat = snap.my_seat
        self.first_bidder = snap.first_bidder
        self.my_hand = list(snap.my_hand)
        self.bottom_cards = list(snap.bottom_cards)
        self.has_bottom_cards = snap.has_bottom_cards
        self.landlord = snap.landlord
        self.highest_bid = snap.highest_bid
        self.highest_bidder = snap.highest_bidder
        self.bidding_turns = snap.bidding_turns
        self.bids = list(snap.bids)
        self.played_cards = [list(x) for x in snap.played_cards]
        self.rem_counts = list(snap.rem_counts)
        self.current_player = snap.current_player
        self.last_move = Move(snap.last_move.type, snap.last_move.rank, snap.last_move.length, snap.last_move.pad)
        self.last_player = snap.last_player
        self.pass_count = snap.pass_count
        self.hist_players = list(snap.hist_players)
        self.hist_actions = list(snap.hist_actions)
        self.done = snap.done
        self.winner_player = snap.winner_player
        self.force_first_bidder_on_passout = snap.force_first_bidder_on_passout

    def _push_undo(self) -> None:
        self._undo_stack.append(self._snapshot())
        if len(self._undo_stack) > 256:
            self._undo_stack.pop(0)

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._restore(self._undo_stack.pop())
        return True

    def start_new_game(self, my_hand: Any, my_seat: int = 0, first_bidder: int = 0) -> None:
        hand = parse_cards(my_hand)
        _validate_counts_bounds(hand, "my_hand")
        if sum(hand) != 25:
            raise ValueError(f"Initial bidding hand must have 25 cards, got {sum(hand)}")
        self.reset(my_seat=my_seat)
        self.phase = "bidding"
        self.my_hand = hand
        self.first_bidder = int(first_bidder) % 4
        self.current_player = self.first_bidder

    def apply_bid(self, seat: int, bid: int) -> Dict[str, Any]:
        if self.phase != "bidding":
            raise ValueError(f"Cannot apply_bid in phase={self.phase}")
        seat = int(seat)
        bid = int(bid)
        if seat != self.current_player:
            raise ValueError(f"Expected bidder seat {self.current_player}, got {seat}")
        if bid < 0 or bid > 3:
            raise ValueError(f"Bid must be in 0..3, got {bid}")
        if bid > 0 and bid <= self.highest_bid:
            raise ValueError(f"Bid {bid} must exceed current highest_bid {self.highest_bid}")
        if seat == self.my_seat and (self.my_hand[13] + self.my_hand[14] >= 2) and bid != 3:
            raise ValueError("Double-joker hand must bid 3")

        self._push_undo()
        self.bids[seat] = bid
        self.bidding_turns += 1
        if bid > self.highest_bid:
            self.highest_bid = bid
            self.highest_bidder = seat

        decided = False
        if bid == 3:
            self.landlord = seat
            self.highest_bid = 3
            decided = True
        elif self.bidding_turns >= 4:
            if self.highest_bid > 0:
                self.landlord = self.highest_bidder
                decided = True
            elif self.force_first_bidder_on_passout:
                self.landlord = self.first_bidder
                self.highest_bid = 1
                decided = True
            else:
                # Legacy redeal: stay in waiting for new deal
                self.phase = "waiting"
                return {"decided": False, "redealed": True}

        if not decided:
            self.current_player = (seat + 1) % 4
        return {
            "decided": decided,
            "landlord": self.landlord,
            "highest_bid": self.highest_bid,
            "next_player": self.current_player,
        }

    def set_landlord(
        self,
        landlord: int,
        bid: int = 1,
        bottom_cards: Any = None,
        my_hand: Any = None,
        seat_bids: Optional[Sequence[int]] = None,
        my_seat: Optional[int] = None,
    ) -> None:
        """Transition into Phase::PLAYING once landlord & bottom cards are known.

        Works both after full bidding tracking AND when joining directly at playing start.
        """
        self._push_undo()
        if my_seat is not None:
            self.my_seat = int(my_seat)
        ll = int(landlord)
        if ll < 0 or ll > 3:
            raise ValueError(f"Invalid landlord seat: {ll}")
        bid_val = max(1, min(3, int(bid)))

        bottom = parse_cards(bottom_cards) if bottom_cards is not None else [0] * 15
        _validate_counts_bounds(bottom, "bottom_cards")
        has_bottom = (sum(bottom) == 8)
        if bottom_cards is not None and sum(bottom) not in (0, 8):
            raise ValueError(f"bottom_cards must have 8 cards (or empty), got {sum(bottom)}")

        if my_hand is not None:
            hand = parse_cards(my_hand)
            _validate_counts_bounds(hand, "my_hand")
            if ll == self.my_seat and sum(hand) == 25 and has_bottom:
                hand = [hand[r] + bottom[r] for r in range(15)]
                _validate_counts_bounds(hand, "my_hand+bottom")
            self.my_hand = hand
        elif ll == self.my_seat and sum(self.my_hand) == 25 and has_bottom:
            merged = [self.my_hand[r] + bottom[r] for r in range(15)]
            _validate_counts_bounds(merged, "my_hand+bottom")
            self.my_hand = merged

        expected_my_sz = 33 if ll == self.my_seat else 25
        if sum(self.my_hand) != expected_my_sz:
            raise ValueError(
                f"Expected my_hand size {expected_my_sz} for landlord={ll}, my_seat={self.my_seat}, got {sum(self.my_hand)}"
            )

        if seat_bids is not None and len(seat_bids) == 4:
            self.bids = [int(x) if x is not None else -1 for x in seat_bids]

        self.phase = "playing"
        self.landlord = ll
        self.highest_bid = bid_val
        self.highest_bidder = ll
        self.bottom_cards = bottom
        self.has_bottom_cards = has_bottom
        self.played_cards = [[0] * 15 for _ in range(4)]
        self.rem_counts = [33 if p == ll else 25 for p in range(4)]
        self.current_player = ll
        self.last_move = Move()
        self.last_player = -1
        self.pass_count = 0
        self.hist_players = []
        self.hist_actions = []
        self.done = False
        self.winner_player = -1

    def apply_play(
        self,
        seat: int,
        cards: Any = None,
        is_pass: bool = False,
        move_hint: Optional[Dict[str, Any]] = None,
    ) -> Action:
        if self.phase != "playing" or self.done:
            raise ValueError(f"Cannot apply_play in phase={self.phase}, done={self.done}")
        seat = int(seat)
        if seat != self.current_player:
            raise ValueError(f"Expected player {self.current_player}, got {seat}")

        if is_pass or is_pass_spec(cards):
            phys = [0] * 15
        else:
            phys = parse_cards(cards)

        act = resolve_observed_action(phys, self.last_move, move_hint=move_hint)
        if act is None:
            raise ValueError(
                f"Illegal play by seat {seat}: cards={format_hand(phys)} against last_move={format_move(self.last_move)}"
            )

        # Card conservation & own-hand exactness checks
        if not act.logic.is_pass():
            if int(act.total) > self.rem_counts[seat]:
                raise ValueError(f"Seat {seat} played {act.total} cards but only has {self.rem_counts[seat]} left")
            if seat == self.my_seat:
                for r in range(15):
                    if phys[r] > self.my_hand[r]:
                        raise ValueError(
                            f"My seat played {phys[r]} of {RANK_NAMES[r]}, but hand only has {self.my_hand[r]}"
                        )
            else:
                unseen = self.unseen_cards()
                for r in range(15):
                    if phys[r] > unseen[r]:
                        raise ValueError(
                            f"Opponent seat {seat} played {phys[r]} of {RANK_NAMES[r]}, exceeding unseen {unseen[r]}"
                        )

        self._push_undo()
        self.hist_players.append(seat)
        self.hist_actions.append(act)

        if act.logic.is_pass():
            self.pass_count += 1
            if self.pass_count == 3:
                self.last_move = Move()
                self.current_player = self.last_player
                self.last_player = -1
                self.pass_count = 0
            else:
                self.current_player = (seat + 1) % 4
        else:
            for r in range(15):
                self.played_cards[seat][r] += phys[r]
                if seat == self.my_seat:
                    self.my_hand[r] -= phys[r]
            self.rem_counts[seat] -= int(act.total)
            self.last_move = act.logic
            self.last_player = seat
            self.pass_count = 0
            if self.rem_counts[seat] == 0:
                self.done = True
                self.phase = "finished"
                self.winner_player = seat
            else:
                self.current_player = (seat + 1) % 4

        return act

    def unseen_cards(self) -> List[int]:
        """Exact 15-dim counts of cards currently held across the 3 opponent seats."""
        out = [0] * 15
        for r in range(15):
            seen = self.my_hand[r] + sum(self.played_cards[p][r] for p in range(4))
            out[r] = max(0, _MAX_COUNTS_LIST[r] - seen)
        return out

    def unplayed_bottom_cards(self) -> List[int]:
        """Public bottom cards still guaranteed in landlord's hand (when we are peasant)."""
        if not self.has_bottom_cards or self.landlord < 0:
            return [0] * 15
        return [max(0, self.bottom_cards[r] - self.played_cards[self.landlord][r]) for r in range(15)]

    def to_game_state(self) -> GameState:
        """Materialize a conservation-valid C++ `GameState` for FIEND inference & search."""
        st = GameState()
        st.force_first_bidder_on_passout = self.force_first_bidder_on_passout
        if self.phase == "bidding":
            st.setup_live_bidding(
                my_seat=self.my_seat,
                my_hand=self.my_hand,
                first_bidder=self.first_bidder,
                bids=self.bids,
                bidding_turns=self.bidding_turns,
                highest_bid=self.highest_bid,
                highest_bidder=self.highest_bidder,
            )
            return st
        if self.phase in ("playing", "finished"):
            st.setup_live_playing(
                my_seat=self.my_seat,
                my_hand=self.my_hand,
                rem_counts=self.rem_counts,
                bottom_cards=self.bottom_cards,
                landlord=self.landlord,
                bid_val=self.highest_bid,
                bids=self.bids,
                played_cards=self.played_cards,
                current_player=self.current_player,
                last_move=self.last_move,
                last_player=self.last_player,
                pass_count=self.pass_count,
                hist_players=self.hist_players,
                hist_actions=self.hist_actions,
            )
            return st
        raise ValueError(f"Cannot materialize GameState in phase={self.phase}")

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "my_seat": self.my_seat,
            "current_player": self.current_player,
            "landlord": self.landlord,
            "highest_bid": self.highest_bid,
            "bids": list(self.bids),
            "rem_counts": list(self.rem_counts),
            "my_hand": format_hand(self.my_hand),
            "my_hand_counts": list(self.my_hand),
            "bottom_cards": format_hand(self.bottom_cards) if self.has_bottom_cards else "",
            "unplayed_bottom": format_hand(self.unplayed_bottom_cards()) if self.has_bottom_cards else "",
            "unseen_cards": self.unseen_cards(),
            "last_move": format_move(self.last_move),
            "last_player": self.last_player,
            "history_len": len(self.hist_actions),
            "done": self.done,
            "winner_player": self.winner_player,
        }

    def export_replay(self) -> Dict[str, Any]:
        return {
            "my_seat": self.my_seat,
            "landlord": self.landlord,
            "highest_bid": self.highest_bid,
            "bids": list(self.bids),
            "bottom_cards": list(self.bottom_cards),
            "winner_player": self.winner_player,
            "history": [
                {
                    "seat": int(p),
                    "phys": list(a.phys),
                    "move": format_move(a.logic),
                    "cards": format_hand(a.phys),
                }
                for p, a in zip(self.hist_players, self.hist_actions)
            ],
        }


class SnapshotReconciler:
    """Reconstructs incremental bidding/play events from periodic web screenshot snapshots.

    Combines three complementary visual signals:
      1. `active_seat` (+ optional `timer_val`) orange clock position
      2. `seat_table[0..3]` transient play areas ("PASS" or played cards)
      3. Optional top-left `unseen_counter` (`prev_unseen - cur_unseen` exact opponent delta)
         and `my_hand` (`prev_my_hand - cur_my_hand` exact own-play delta)

    Any corrupted/mid-animation frame is rejected atomically with `status="pending"` so the
    underlying `LiveTableSession` never drifts.
    """

    def __init__(self, my_seat: int = 0, force_first_bidder_on_passout: bool = True) -> None:
        self.session = LiveTableSession(my_seat=my_seat, force_first_bidder_on_passout=force_first_bidder_on_passout)
        self._reset_frame_cache()

    def _reset_frame_cache(self) -> None:
        self.prev_active_seat: Optional[int] = None
        self.prev_timer_val: Optional[int] = None
        self.prev_my_hand: Optional[List[int]] = None
        self.prev_unseen: Optional[List[int]] = None

    def reset(self, my_seat: Optional[int] = None) -> None:
        self.session.reset(my_seat=my_seat)
        self._reset_frame_cache()

    def undo(self) -> bool:
        ok = self.session.undo()
        if ok:
            self.prev_active_seat = self.session.current_player
            self.prev_my_hand = list(self.session.my_hand)
            self.prev_unseen = self.session.unseen_cards() if self.session.phase == "playing" else None
            self.prev_timer_val = None
        return ok

    @staticmethod
    def _vec_diff(prev: Sequence[int], cur: Sequence[int]) -> Optional[List[int]]:
        diff = [int(prev[r]) - int(cur[r]) for r in range(15)]
        if any(d < 0 for d in diff):
            return None
        return diff

    @staticmethod
    def _table_matches_physical_delta(table_cards: Sequence[int], phys_delta: Sequence[int]) -> bool:
        """Check if displayed `table_cards` is consistent with consumed `phys_delta`.

        In web clients (e.g., Ningbo Game Center H5), played wildcards (SJ/BJ) are displayed on
        the table as their logical substituted natural rank (e.g., `7 7 7 + SJ` displays as `7 7 7 7`
        with a teal JOK mark, and `9 9 9 9 + SJ` displays as `9 9 9 9 9`).
        This returns True iff:
          - total card counts match,
          - every natural rank in `phys_delta` is present in `table_cards` (`table[r] >= phys[r]`),
          - table jokers do not exceed physical jokers (`table[13..14] <= phys[13..14]`),
          - excess natural cards on table equal exact substituted wildcards consumed.
        """
        if list(table_cards) == list(phys_delta):
            return True
        if sum(table_cards) != sum(phys_delta):
            return False
        if table_cards[13] > phys_delta[13] or table_cards[14] > phys_delta[14]:
            return False
        nat_excess = 0
        for r in range(13):
            if table_cards[r] < phys_delta[r]:
                return False
            nat_excess += int(table_cards[r]) - int(phys_delta[r])
        joker_sub = (int(phys_delta[13]) - int(table_cards[13])) + (int(phys_delta[14]) - int(table_cards[14]))
        return nat_excess == joker_sub

    @staticmethod
    def _move_hint_from_logical_table(table_cards: Sequence[int], last_move: Move) -> Optional[Dict[str, Any]]:
        """Derive logical MoveType/rank/length hint when wildcards are shown as their substituted ranks."""
        act = resolve_observed_action(table_cards, last_move)
        if act is None or act.logic.is_pass():
            return None
        return {
            "type": int(act.logic.type),
            "rank": int(act.logic.rank),
            "length": int(act.logic.length),
        }

    def sync_frame(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        """Reconcile a single polled screenshot frame into incremental session events."""
        phase = str(frame.get("phase", "waiting")).lower().strip()
        my_seat = int(frame.get("my_seat", self.session.my_seat))
        active_seat = frame.get("active_seat")
        active_seat = int(active_seat) if active_seat is not None else None
        timer_val = frame.get("timer_val")
        timer_val = int(timer_val) if timer_val is not None else None

        events_applied: List[str] = []
        warnings: List[str] = []

        if phase == "waiting":
            if self.session.phase != "waiting":
                self.reset(my_seat=my_seat)
            return {
                "status": "ok",
                "events": events_applied,
                "warnings": warnings,
                "should_recommend": False,
                "state": self.session.summary_dict(),
            }

        # Parse common frame fields
        cur_hand = parse_cards(frame["my_hand"]) if frame.get("my_hand") is not None else None
        cur_unseen = None
        if frame.get("unseen_counter") is not None:
            cur_unseen = parse_unseen_counter(frame["unseen_counter"], ui_order=False)
        elif frame.get("unseen_counter_ui_order") is not None:
            cur_unseen = parse_unseen_counter(frame["unseen_counter_ui_order"], ui_order=True)

        # ---- BIDDING PHASE ----
        if phase == "bidding":
            seat_bids = frame.get("seat_bids")  # optional [4] of None/-1/0/1/2/3
            if cur_hand is None or sum(cur_hand) != 25:
                return {
                    "status": "pending",
                    "reason": f"Waiting for stable 25-card bidding hand (got {sum(cur_hand) if cur_hand else 0})",
                    "events": [],
                    "warnings": warnings,
                    "should_recommend": False,
                    "state": self.session.summary_dict(),
                }

            # Start new game if not currently in bidding or dealt a fresh hand
            if self.session.phase != "bidding" or cur_hand != self.session.my_hand:
                fb = frame.get("first_bidder")
                if fb is None:
                    # Infer first_bidder: earliest seat before active_seat that has a recorded bid, else active_seat
                    if active_seat is not None:
                        fb = active_seat
                        if seat_bids and len(seat_bids) == 4:
                            for back in range(3, 0, -1):
                                cand = (active_seat - back) % 4
                                if seat_bids[cand] is not None and int(seat_bids[cand]) >= 0:
                                    fb = cand
                                    break
                    else:
                        fb = my_seat
                self.session.start_new_game(my_hand=cur_hand, my_seat=my_seat, first_bidder=int(fb))
                self.prev_my_hand = list(cur_hand)
                self.prev_active_seat = active_seat
                self.prev_timer_val = timer_val
                events_applied.append(f"new_game(first_bidder={self.session.first_bidder})")

            # Sync observed bids along turn order up to active_seat
            if seat_bids and len(seat_bids) == 4 and self.session.phase == "bidding":
                snap_guard = self.session._snapshot()
                undo_len = len(self.session._undo_stack)
                try:
                    for _ in range(4):
                        cp = self.session.current_player
                        if active_seat is not None and cp == active_seat:
                            break
                        b_raw = seat_bids[cp]
                        if b_raw is None or int(b_raw) < 0:
                            break
                        res = self.session.apply_bid(cp, int(b_raw))
                        events_applied.append(f"bid(P{cp}:{int(b_raw)})")
                        if res.get("decided") or res.get("redealed"):
                            break
                except Exception as exc:
                    self.session._restore(snap_guard)
                    self.session._undo_stack = self.session._undo_stack[:undo_len]
                    return {
                        "status": "pending",
                        "reason": f"Bidding frame rejected: {exc}",
                        "events": [],
                        "warnings": warnings,
                        "should_recommend": False,
                        "state": self.session.summary_dict(),
                    }

            self.prev_active_seat = active_seat
            self.prev_timer_val = timer_val
            should_rec = (self.session.phase == "bidding") and (
                active_seat == my_seat or self.session.current_player == my_seat
            )
            return {
                "status": "ok",
                "events": events_applied,
                "warnings": warnings,
                "should_recommend": should_rec,
                "state": self.session.summary_dict(),
            }

        # ---- PLAYING PHASE ----
        if phase == "playing":
            # Auto-enter PLAYING when landlord is detected, OR auto-recover if a brand-new game started
            # directly in playing without passing through waiting/bidding!
            frame_ll = frame.get("landlord")
            frame_ll_int = int(frame_ll) if (frame_ll is not None and int(frame_ll) >= 0) else -1
            is_fresh_deal_in_playing = (
                self.session.phase == "playing"
                and cur_hand is not None
                and frame_ll_int >= 0
                and sum(cur_hand) == (33 if frame_ll_int == my_seat else 25)
                and (
                    self.session.done
                    or frame_ll_int != self.session.landlord
                    or sum(cur_hand) > sum(self.session.my_hand) + 4
                )
            )
            if self.session.phase != "playing" or is_fresh_deal_in_playing:
                ll = frame.get("landlord")
                if ll is None or int(ll) < 0:
                    return {
                        "status": "pending",
                        "reason": "Waiting for landlord seat to enter playing phase",
                        "events": [],
                        "warnings": warnings,
                        "should_recommend": False,
                        "state": self.session.summary_dict(),
                    }
                ll = int(ll)
                bid_val = int(frame.get("bid", max(1, self.session.highest_bid)))
                bottom_raw = frame.get("bottom_cards")
                seat_bids = frame.get("seat_bids")
                try:
                    self.session.set_landlord(
                        landlord=ll,
                        bid=bid_val,
                        bottom_cards=bottom_raw,
                        my_hand=cur_hand,
                        seat_bids=seat_bids,
                        my_seat=my_seat,
                    )
                except Exception as exc:
                    return {
                        "status": "pending",
                        "reason": f"Waiting for stable post-landlord hand/bottom: {exc}",
                        "events": [],
                        "warnings": warnings,
                        "should_recommend": False,
                        "state": self.session.summary_dict(),
                    }
                self.prev_my_hand = list(self.session.my_hand)
                self.prev_unseen = list(cur_unseen) if cur_unseen is not None else self.session.unseen_cards()
                self.prev_active_seat = ll
                self.prev_timer_val = timer_val
                events_applied.append(f"set_landlord(P{ll},M={bid_val})")

            # If already finished, report cleanly
            if self.session.done:
                return {
                    "status": "ok",
                    "events": events_applied,
                    "warnings": warnings,
                    "should_recommend": False,
                    "state": self.session.summary_dict(),
                }

            # Compute deltas from previous committed frame
            my_delta = self._vec_diff(self.prev_my_hand, cur_hand) if (self.prev_my_hand is not None and cur_hand is not None) else None
            unseen_delta = self._vec_diff(self.prev_unseen, cur_unseen) if (self.prev_unseen is not None and cur_unseen is not None) else None
            if (self.prev_my_hand is not None and cur_hand is not None and my_delta is None) or (
                self.prev_unseen is not None and cur_unseen is not None and unseen_delta is None
            ):
                return {
                    "status": "pending",
                    "reason": "Card count increased unexpectedly (likely animation/OCR glitch)",
                    "events": [],
                    "warnings": warnings,
                    "should_recommend": False,
                    "state": self.session.summary_dict(),
                }

            my_delta_tot = sum(my_delta) if my_delta is not None else 0
            unseen_delta_tot = sum(unseen_delta) if unseen_delta is not None else 0
            seat_table = frame.get("seat_table") or [None, None, None, None]

            # Check for game-end frame (active_seat is None and someone emptied hand via delta/rem_counts)
            rem_opt = frame.get("rem_counts_opt")
            terminal_seat: Optional[int] = None
            if rem_opt and len(rem_opt) == 4:
                for q in range(4):
                    if rem_opt[q] is not None and int(rem_opt[q]) == 0:
                        terminal_seat = q
                        break
            if cur_hand is not None and sum(cur_hand) == 0:
                terminal_seat = my_seat
            # Also detect opponent going out on their turn when clock disappears (active_seat is None)
            # and unseen_counter dropped by their exact remaining card count!
            if (
                terminal_seat is None
                and active_seat is None
                and self.session.current_player != my_seat
                and unseen_delta_tot > 0
                and unseen_delta_tot == self.session.rem_counts[self.session.current_player]
            ):
                terminal_seat = self.session.current_player

            # Determine ordered list of seats that have acted since `session.current_player`
            cp = self.session.current_player
            stepped_seats: List[int] = []
            if terminal_seat is not None:
                dist = (terminal_seat - cp) % 4 + 1
                stepped_seats = [(cp + k) % 4 for k in range(dist)]
            elif active_seat is not None:
                if active_seat != cp:
                    dist = (active_seat - cp) % 4
                    stepped_seats = [(cp + k) % 4 for k in range(dist)]
                else:
                    # Same active_seat: detect 4-seat full wrap-around (leader played, 3 others passed,
                    # clock returned to same leader!).
                    # IMPORTANT: do NOT trigger wrap-around solely from `cards_changed` when the clock
                    # simply lagged 100-200ms behind the card counter / hand update! Require EITHER
                    # an explicit timer_reset (countdown jumped back up) OR all 3 other seats showing PASS.
                    timer_reset = (
                        timer_val is not None
                        and self.prev_timer_val is not None
                        and timer_val > self.prev_timer_val + 2
                    )
                    other_three_pass = all(
                        is_pass_spec(seat_table[(cp + k) % 4])
                        for k in (1, 2, 3)
                        if (cp + k) % 4 < len(seat_table)
                    )
                    cards_changed = (my_delta_tot > 0) or (unseen_delta_tot > 0)
                    # A 4-seat wrap-around returning to `cp` ALWAYS requires cards to have been played
                    # (`cards_changed == True`); checking `cards_changed` prevents a spurious clock OCR jump
                    # (e.g. T=9 misread as 0 -> T=8) from ever triggering a false wrap-around!
                    if cards_changed and (timer_reset or other_three_pass):
                        stepped_seats = [(cp + k) % 4 for k in range(4)]
                    elif cards_changed:
                        return {
                            "status": "pending",
                            "reason": "Cards updated before active clock advanced; waiting for turn handoff",
                            "events": [],
                            "warnings": warnings,
                            "should_recommend": False,
                            "state": self.session.summary_dict(),
                        }

            # Transactionally apply all stepped_seats (rollback atomically on ANY error!)
            if stepped_seats:
                snap_guard = self.session._snapshot()
                undo_len = len(self.session._undo_stack)
                try:
                    opp_stepped = [q for q in stepped_seats if q != my_seat]
                    # Parse explicit seat_table entries for each stepped opponent
                    opp_table_cards: Dict[int, Optional[List[int]]] = {}
                    opp_table_pass: Dict[int, bool] = {}
                    for q in opp_stepped:
                        raw_q = seat_table[q] if q < len(seat_table) else None
                        if is_pass_spec(raw_q):
                            opp_table_pass[q] = True
                            opp_table_cards[q] = None
                        elif raw_q is None:
                            opp_table_pass[q] = False
                            opp_table_cards[q] = None
                        else:
                            opp_table_pass[q] = False
                            opp_table_cards[q] = parse_cards(raw_q)

                    # Cross-check / recover opponent plays via top-left `unseen_counter` delta!
                    opp_logical_table: Dict[int, List[int]] = {}
                    if unseen_delta is not None:
                        nonpass_opps = [q for q in opp_stepped if not opp_table_pass[q]]
                        explicit_opps = [q for q in opp_stepped if opp_table_cards[q] is not None]
                        if unseen_delta_tot == 0:
                            # Zero unseen cards left opponents -> every stepped opponent MUST have passed!
                            for q in opp_stepped:
                                if opp_table_cards[q] is not None and sum(opp_table_cards[q]) > 0:
                                    # Stale table cards from previous round when unseen didn't decrease -> treat as PASS
                                    opp_table_cards[q] = None
                                opp_table_pass[q] = True
                        elif len(nonpass_opps) == 1:
                            # Exactly one non-pass opponent in window: unseen_delta IS their exact physical play!
                            sole_q = nonpass_opps[0]
                            if opp_table_cards[sole_q] is not None and opp_table_cards[sole_q] != unseen_delta:
                                # Case 1: Wildcard substitution display (e.g., 7x3 + SJ shown as 7x4 on table!)
                                if self._table_matches_physical_delta(opp_table_cards[sole_q], unseen_delta):
                                    opp_logical_table[sole_q] = list(opp_table_cards[sole_q])
                                else:
                                    # Case 2: Partial occlusion / 2-row wrap (table is strict subset of unseen_delta)
                                    is_subset = all(opp_table_cards[sole_q][r] <= unseen_delta[r] for r in range(15))
                                    if not is_subset:
                                        raise ValueError(
                                            f"P{sole_q} table cards ({format_hand(opp_table_cards[sole_q])}) "
                                            f"disagree with unseen_counter delta ({format_hand(unseen_delta)})"
                                        )
                                    warnings.append(
                                        f"P{sole_q} partial table ({format_hand(opp_table_cards[sole_q])}) "
                                        f"recovered via unseen_counter ({format_hand(unseen_delta)})"
                                    )
                            opp_table_cards[sole_q] = list(unseen_delta)
                        elif len(explicit_opps) > 0:
                            # Multiple opponents: verify sum of explicit table cards matches unseen_delta!
                            sum_exp = [0] * 15
                            for q in explicit_opps:
                                for r in range(15):
                                    sum_exp[r] += opp_table_cards[q][r]  # type: ignore[index]
                            missing_opps = [q for q in nonpass_opps if opp_table_cards[q] is None]
                            if len(missing_opps) == 0:
                                if sum_exp != unseen_delta:
                                    if not self._table_matches_physical_delta(sum_exp, unseen_delta):
                                        raise ValueError(
                                            f"Sum of opponent table cards ({format_hand(sum_exp)}) "
                                            f"disagrees with unseen_counter delta ({format_hand(unseen_delta)})"
                                        )
                                    # Reconcile substituted wildcards back to the exact physical opponent ledger:
                                    # only commit when every excess natural rank maps uniquely to one opponent,
                                    # and joker types (SJ vs BJ) can be assigned unambiguously.
                                    sj_sub = int(unseen_delta[13]) - int(sum_exp[13])
                                    bj_sub = int(unseen_delta[14]) - int(sum_exp[14])
                                    per_opp_excess: Dict[int, Dict[int, int]] = {}
                                    for r in range(13):
                                        ex = int(sum_exp[r]) - int(unseen_delta[r])
                                        if ex <= 0:
                                            continue
                                        holders = [q for q in explicit_opps if opp_table_cards[q][r] > 0]  # type: ignore[index]
                                        if len(holders) != 1 or opp_table_cards[holders[0]][r] < ex:  # type: ignore[index]
                                            raise ValueError(
                                                "Ambiguous multi-opponent wildcard substitution across seats"
                                            )
                                        per_opp_excess.setdefault(holders[0], {})[r] = ex
                                    wild_opps = list(per_opp_excess.keys())
                                    if len(wild_opps) == 0 or (len(wild_opps) > 1 and sj_sub > 0 and bj_sub > 0):
                                        raise ValueError(
                                            "Ambiguous multi-opponent wildcard joker assignment across seats"
                                        )
                                    rem_sj, rem_bj = sj_sub, bj_sub
                                    for wq in wild_opps:
                                        orig_logical = list(opp_table_cards[wq])  # type: ignore[arg-type]
                                        phys_q = list(orig_logical)
                                        need_jokers = 0
                                        for r, ex in per_opp_excess[wq].items():
                                            phys_q[r] -= ex
                                            need_jokers += ex
                                        take_sj = min(rem_sj, need_jokers)
                                        phys_q[13] += take_sj
                                        rem_sj -= take_sj
                                        take_bj = min(rem_bj, need_jokers - take_sj)
                                        phys_q[14] += take_bj
                                        rem_bj -= take_bj
                                        opp_logical_table[wq] = orig_logical
                                        opp_table_cards[wq] = phys_q
                            elif len(missing_opps) == 1:
                                rem_d = self._vec_diff(unseen_delta, sum_exp)
                                if rem_d is None:
                                    raise ValueError("Opponent table cards exceed unseen_counter delta")
                                if sum(rem_d) > 0:
                                    opp_table_cards[missing_opps[0]] = rem_d
                                else:
                                    opp_table_pass[missing_opps[0]] = True

                    # Apply each seat's resolved action in exact counterclockwise order
                    for q in stepped_seats:
                        if self.session.done:
                            break
                        if q == my_seat:
                            raw_me = seat_table[my_seat] if my_seat < len(seat_table) else None
                            if my_delta is not None:
                                if my_delta_tot == 0:
                                    act = self.session.apply_play(q, is_pass=True)
                                else:
                                    me_hint = None
                                    if raw_me is not None and not is_pass_spec(raw_me):
                                        t_me = parse_cards(raw_me)
                                        if not self._table_matches_physical_delta(t_me, my_delta):
                                            raise ValueError(
                                                f"My table cards ({format_hand(t_me)}) disagree with hand delta ({format_hand(my_delta)})"
                                            )
                                        if t_me != my_delta:
                                            me_hint = self._move_hint_from_logical_table(t_me, self.session.last_move)
                                    act = self.session.apply_play(q, cards=my_delta, move_hint=me_hint)
                            elif is_pass_spec(raw_me) or raw_me is None:
                                act = self.session.apply_play(q, is_pass=True)
                            else:
                                act = self.session.apply_play(q, cards=raw_me)
                        else:
                            if opp_table_pass[q] or opp_table_cards[q] is None:
                                act = self.session.apply_play(q, is_pass=True)
                            else:
                                opp_hint = (
                                    self._move_hint_from_logical_table(opp_logical_table[q], self.session.last_move)
                                    if q in opp_logical_table
                                    else None
                                )
                                act = self.session.apply_play(
                                    q, cards=opp_table_cards[q], move_hint=opp_hint
                                )
                        events_applied.append(
                            f"play(P{q}:{'PASS' if act.logic.is_pass() else format_move(act.logic)})"
                        )
                except Exception as exc:
                    self.session._restore(snap_guard)
                    self.session._undo_stack = self.session._undo_stack[:undo_len]
                    return {
                        "status": "pending",
                        "reason": f"Frame validation failed (waiting for stable next frame): {exc}",
                        "events": [],
                        "warnings": warnings,
                        "should_recommend": False,
                        "state": self.session.summary_dict(),
                    }

                # Commit frame cache from authoritative conservation-valid session state so a transient
                # hand occlusion on an opponent's turn can NEVER poison `prev_my_hand` or `prev_unseen`!
                self.prev_my_hand = list(self.session.my_hand)
                self.prev_unseen = self.session.unseen_cards()

            # Optional self-check against visible <=10 rem_counts badges & unseen_counter
            if rem_opt and len(rem_opt) == 4:
                for q in range(4):
                    if rem_opt[q] is not None and int(rem_opt[q]) != self.session.rem_counts[q]:
                        warnings.append(
                            f"P{q} visible rem_count={int(rem_opt[q])} != tracked {self.session.rem_counts[q]}"
                        )
            if cur_unseen is not None and cur_unseen != self.session.unseen_cards():
                warnings.append("Top-left unseen_counter differs from tracked unseen_cards")

            self.prev_active_seat = active_seat
            self.prev_timer_val = timer_val
            should_rec = (
                (not self.session.done)
                and self.session.phase == "playing"
                and (active_seat == my_seat)
                and (self.session.current_player == my_seat)
            )
            return {
                "status": "ok",
                "events": events_applied,
                "warnings": warnings,
                "should_recommend": should_rec,
                "state": self.session.summary_dict(),
            }

        return {
            "status": "pending",
            "reason": f"Unknown phase: {phase}",
            "events": [],
            "warnings": warnings,
            "should_recommend": False,
            "state": self.session.summary_dict(),
        }
