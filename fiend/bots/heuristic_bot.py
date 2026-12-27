from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

import numpy as np

from fiend import MoveType

_PASS = int(MoveType.PASS)
_SINGLE = int(MoveType.SINGLE)
_PAIR = int(MoveType.PAIR)
_TRIPLE = int(MoveType.TRIPLE)
_TRIPLE_PAIR = int(MoveType.TRIPLE_PAIR)
_PAIR_STRAIGHT = int(MoveType.PAIR_STRAIGHT)
_TRIPLE_STRAIGHT = int(MoveType.TRIPLE_STRAIGHT)
_BUTTERFLY = int(MoveType.BUTTERFLY)
_BOMB = int(MoveType.BOMB)
_JOKER_BOMB = int(MoveType.JOKER_BOMB)

# Weight per rank (0..14) for retaining high control cards (A, 2, SJ, BJ)
_CONTROL_WEIGHTS = np.array(
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.04, 0.08, 0.16, 0.30, 0.45, 0.60],
    dtype=np.float32,
)


def _estimate_hand_turns(hands: np.ndarray) -> np.ndarray:
    """Fast vectorized estimate of turns needed to empty each hand [K, 15] (lower is better)."""
    nat = hands[:, :13]  # [K, 13]
    sj = hands[:, 13]
    bj = hands[:, 14]

    singles = (nat == 1).sum(axis=1).astype(np.float32)
    pairs = (nat == 2).sum(axis=1).astype(np.float32)
    triples = (nat == 3).sum(axis=1).astype(np.float32)
    bombs = (nat >= 4).sum(axis=1).astype(np.float32)
    # Extra cards in >4-card bombs add extra value
    extra_bomb_cards = np.maximum(0, nat - 4).sum(axis=1).astype(np.float32)

    # Pairs can attach to triples as TRIPLE_PAIR, saving turns
    paired_triples = np.minimum(triples, pairs)

    # Rough pair-straight synergy: adjacent pairs (or triples) save turns
    ge2 = (nat >= 2)
    adj_pairs = (ge2[:, :-1] & ge2[:, 1:]).sum(axis=1).astype(np.float32)

    turns = (
        singles * 1.05
        + pairs * 0.95
        + triples * 0.90
        - paired_triples * 0.65
        - adj_pairs * 0.18
        - bombs * 1.35
        - extra_bomb_cards * 0.30
    )

    # Joker handling
    joker_bomb = ((sj == 2) & (bj == 2)).astype(np.float32)
    joker_cnt = (sj + bj).astype(np.float32)
    turns += joker_cnt * 0.20 - joker_bomb * 2.40

    # Slight preference for keeping high control cards
    control = (hands.astype(np.float32) * _CONTROL_WEIGHTS[None, :]).sum(axis=1)
    return turns - 0.25 * control


class BaseBot(ABC):
    """Unified batched policy interface compatible with VecEnv and DuplicateEvaluator."""

    name: str = "BaseBot"

    @abstractmethod
    def select_actions(self, obs: Dict[str, np.ndarray], env_indices: np.ndarray) -> np.ndarray:
        """Return chosen local action indices (int32, same length as env_indices)."""
        raise NotImplementedError


class RandomBot(BaseBot):
    """Uniform random baseline over all legal actions (or optionally e=0 subset)."""

    def __init__(self, seed: int = 12345, e0_only: bool = False, name: str = "RandomBot") -> None:
        self.rng = np.random.default_rng(seed)
        self.e0_only = e0_only
        self.name = name

    def select_actions(self, obs: Dict[str, np.ndarray], env_indices: np.ndarray) -> np.ndarray:
        offsets = obs["offsets"]
        raw_actions = obs["raw_actions"]
        out = np.zeros(len(env_indices), dtype=np.int32)
        for k, env_i in enumerate(env_indices):
            a0 = int(offsets[env_i])
            a1 = int(offsets[env_i + 1])
            n = a1 - a0
            if n <= 1:
                out[k] = 0
                continue
            if self.e0_only:
                e0_idx = np.flatnonzero(raw_actions[a0:a1, 19] == 0)
                if len(e0_idx) > 0:
                    out[k] = int(e0_idx[self.rng.integers(len(e0_idx))])
                    continue
            out[k] = int(self.rng.integers(n))
        return out


class HeuristicBot(BaseBot):
    """Rule-based heuristic baseline operating on the e=0 (no voluntary wildcard burn) subset.

    Key heuristics:
      - Always take immediate winning move if available.
      - Free play: greedy minimum-turns hand shedding; preserve bombs, wildcards, and high control cards.
      - Follow enemy: beat with smallest non-bomb move that doesn't ruin hand structure;
        aggressively block with wildcards/bombs when opponent is low (<= 6 cards).
      - Follow teammate (Peasant cooperation): avoid crushing teammate's strong moves or low hand.
    """

    def __init__(self, name: str = "HeuristicBot") -> None:
        self.name = name

    def select_actions(self, obs: Dict[str, np.ndarray], env_indices: np.ndarray) -> np.ndarray:
        offsets = obs["offsets"]
        raw_actions = obs["raw_actions"]
        hands = obs["hands"]
        hand_counts = obs["hand_counts"]
        current_players = obs["current_players"]
        landlords = obs["landlords"]
        last_players = obs["last_players"]
        last_moves = obs["last_moves"]

        out = np.zeros(len(env_indices), dtype=np.int32)

        for k, env_i in enumerate(env_indices):
            a0 = int(offsets[env_i])
            a1 = int(offsets[env_i + 1])
            n = a1 - a0
            if n <= 1:
                out[k] = 0
                continue

            acts_all = raw_actions[a0:a1]  # [n, 20]
            hand = hands[env_i].astype(np.int16)  # [15]
            hand_total = int(hand.sum())

            # Rule 0: Immediate win (check across ALL actions first, prefer e=0 if tied)
            win_idx = np.flatnonzero(acts_all[:, 15] == hand_total)
            if len(win_idx) > 0:
                out[k] = int(win_idx[0])
                continue

            # Restrict to e == 0 subset (no voluntary natural-card substitution with wildcards)
            e0_idx = np.flatnonzero(acts_all[:, 19] == 0)
            if len(e0_idx) == 0:
                e0_idx = np.arange(n, dtype=np.int64)
            acts = acts_all[e0_idx]  # [K, 20]

            mtypes = acts[:, 16]
            ranks = acts[:, 17].astype(np.float32)
            totals = acts[:, 15].astype(np.float32)
            wild_used = (acts[:, 13].astype(np.float32) + acts[:, 14].astype(np.float32))

            post = hand[None, :] - acts[:, :15].astype(np.int16)
            base_turns = float(_estimate_hand_turns(hand[None, :])[0])
            post_turns = _estimate_hand_turns(post)
            turn_delta = post_turns - base_turns

            is_bomb = (mtypes == _BOMB)
            is_jb = (mtypes == _JOKER_BOMB)
            any_bomb = is_bomb | is_jb
            is_free = (int(last_moves[env_i, 0]) == _PASS)

            if is_free:
                # Prefer shedding combos that reduce turns while conserving wildcards, bombs, and high ranks
                wild_pen = 2.4 if hand_total > 10 else 0.7
                scores = (
                    post_turns
                    + 0.08 * ranks
                    + wild_pen * wild_used
                    - 0.06 * totals
                )
                # Strongly discourage opening with bombs unless near win
                bomb_pen = np.where(post_turns <= 1.2, 0.4, 4.5)
                scores += np.where(any_bomb, bomb_pen, 0.0)
                scores += np.where(is_jb, 1.2, 0.0)
                # Prefer shedding multi-card non-bomb combos slightly over bare singles
                scores -= np.where((mtypes >= _TRIPLE_PAIR) & (~any_bomb), 0.25, 0.0)

                best_local = int(np.argmin(scores))
                out[k] = int(e0_idx[best_local])
            else:
                # Follow state: PASS is always at index 0 in acts_all (and has e == 0 -> e0_idx[0] == 0)
                pass_local_pos = np.flatnonzero(mtypes == _PASS)
                pass_global = int(e0_idx[pass_local_pos[0]]) if len(pass_local_pos) > 0 else 0
                non_pass_mask = (mtypes != _PASS)
                if not np.any(non_pass_mask):
                    out[k] = pass_global
                    continue

                p = int(current_players[env_i])
                ll = int(landlords[env_i])
                lp = int(last_players[env_i])
                is_teammate = (p != ll) and (lp != ll) and (lp >= 0)

                # Compute minimum card count of the opposing team
                if p != ll:
                    enemy_min = int(hand_counts[env_i, ll])
                else:
                    enemy_min = min(int(hand_counts[env_i, q]) for q in range(4) if q != ll)

                lt = int(last_moves[env_i, 0])
                lr = int(last_moves[env_i, 1])

                if is_teammate:
                    tm_cards = int(hand_counts[env_i, lp])
                    # Never crush teammate's bombs, low hand, or strong control moves
                    strong_tm = (
                        lt in (_BOMB, _JOKER_BOMB)
                        or tm_cards <= 5
                        or (lt == _SINGLE and lr >= 11)
                        or (lt == _PAIR and lr >= 10)
                        or (lt in (_TRIPLE, _TRIPLE_PAIR) and lr >= 9)
                        or (lt in (_PAIR_STRAIGHT, _TRIPLE_STRAIGHT, _BUTTERFLY) and lr >= 5)
                    )
                    if strong_tm:
                        out[k] = pass_global
                        continue

                    # Only overtake teammate with cheap zero-wildcard, non-bomb move that improves our hand
                    cand_mask = non_pass_mask & (~any_bomb) & (wild_used == 0)
                    if not np.any(cand_mask):
                        out[k] = pass_global
                        continue
                    scores = np.full(len(acts), 1e9, dtype=np.float32)
                    scores[cand_mask] = (
                        turn_delta[cand_mask]
                        + 0.12 * ranks[cand_mask]
                        - 0.04 * totals[cand_mask]
                    )
                    best_local = int(np.argmin(scores))
                    if scores[best_local] < -0.15:
                        out[k] = int(e0_idx[best_local])
                    else:
                        out[k] = pass_global
                else:
                    # Enemy played: beat with smallest low-cost move, or block aggressively if urgent
                    urgent = (enemy_min <= 6)
                    very_urgent = (enemy_min <= 3)

                    wild_pen = 0.6 if urgent else 2.2
                    scores = np.full(len(acts), 1e9, dtype=np.float32)
                    scores[non_pass_mask] = (
                        turn_delta[non_pass_mask]
                        + 0.11 * ranks[non_pass_mask]
                        + wild_pen * wild_used[non_pass_mask]
                        - 0.05 * totals[non_pass_mask]
                    )

                    # Bomb penalty depends on urgency & how close we are to winning
                    if very_urgent:
                        b_pen = np.where(post_turns <= 2.5, 0.2, 1.0)
                    elif urgent:
                        b_pen = np.where(post_turns <= 2.0, 0.3, 1.8)
                    else:
                        b_pen = np.where(post_turns <= 1.2, 0.3, 3.8)
                    scores += np.where(any_bomb, b_pen, 0.0)
                    scores += np.where(is_jb, 1.0, 0.0)
                    # Prefer smaller bombs when bombing
                    scores += np.where(is_bomb, 0.25 * totals, 0.0)

                    best_local = int(np.argmin(scores))
                    threshold = 10.0 if very_urgent else (3.0 if urgent else 1.45)
                    if scores[best_local] < threshold:
                        out[k] = int(e0_idx[best_local])
                    else:
                        out[k] = pass_global

        return out
