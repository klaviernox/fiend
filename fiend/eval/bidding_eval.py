from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Optional, Protocol

import numpy as np
import torch

from fiend import BiddingMode, Phase, VecEnv
from fiend.bots.heuristic_bot import BaseBot
from fiend.models.bidder import BiddingNet


class BaseBidder(Protocol):
    name: str

    def select_bids(self, obs: Dict[str, np.ndarray], env_indices: np.ndarray) -> np.ndarray:
        ...


class NeuralBidder:
    """Batched inference wrapper for BiddingNet compatible with BiddingDuplicateEvaluator."""

    def __init__(
        self,
        model: BiddingNet,
        device: str | torch.device = "cuda",
        greedy: bool = True,
        name: str = "NeuralBidder",
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.greedy = greedy
        self.name = name

    @torch.no_grad()
    def select_bids(self, obs: Dict[str, np.ndarray], env_indices: np.ndarray) -> np.ndarray:
        if len(env_indices) == 0:
            return np.zeros((0,), dtype=np.int32)
        prev_mode = self.model.training
        self.model.eval()
        try:
            bf = torch.from_numpy(obs["bid_feats"][env_indices]).to(self.device, non_blocking=True)
            mask = torch.from_numpy(obs["legal_bid_masks"][env_indices]).to(self.device, non_blocking=True)
            chosen, _, _ = self.model.act(bf, mask, greedy=self.greedy)
            return chosen.cpu().numpy().astype(np.int32, copy=False)
        finally:
            self.model.train(prev_mode)


@dataclass
class BiddingEvalResult:
    agent_a_name: str
    agent_b_name: str
    num_deals: int
    deal_wins_a: int
    deal_draws: int
    deal_losses_a: int
    mean_score_a_per_game: float  # Average zero-sum score of Agent A per single game (>0 means A beats B)
    score_ci95: float
    net_deal_win_rate_a: float
    a_landlord_rate: float
    mean_multiplier: float
    a_bid_counts: tuple[int, int, int, int]
    elapsed_sec: float

    def summary(self) -> str:
        total_games = self.num_deals * 4
        tot_bids = max(1, sum(self.a_bid_counts))
        bdist = "/".join(f"{100.0 * c / tot_bids:.1f}%" for c in self.a_bid_counts)
        return (
            f"4-Seat Rotation Bidding Duplicate Eval: {self.agent_a_name} vs {self.agent_b_name} "
            f"({self.num_deals} deals = {total_games} games in {self.elapsed_sec:.2f}s)\n"
            f"  Deal Record (A): {self.deal_wins_a}W - {self.deal_draws}D - {self.deal_losses_a}L "
            f"| Net Deal WR: {self.net_deal_win_rate_a * 100:.2f}%\n"
            f"  Avg Score/Game:  {self.mean_score_a_per_game:+.3f} +/- {self.score_ci95:.3f} (95% CI) "
            f"| A Landlord Rate: {self.a_landlord_rate * 100:.1f}% | Avg Bid M: {self.mean_multiplier:.2f}\n"
            f"  A Bid Dist (0/1/2/3): {bdist}"
        )


class BiddingDuplicateEvaluator:
    """4-Seat Rotation Duplicate Evaluator for full (Bidding + Playing) systems.

    For each deal seed `s`, runs 4 games with identical dealt cards & first bidder:
      - Game k (k in 0..3): Agent A occupies absolute player seat `k`, Agent B occupies the other 3 seats.
    Because 4-player Dou Dizhu is strictly zero-sum, if Agent A == Agent B the summed deal score
    for Agent A across the 4 rotations is identically 0 with zero deal-luck variance.
    """

    def __init__(
        self,
        batch_deals: int = 32,
        num_threads: int = 0,
        history_window: int = 24,
        max_voluntary_wild: int = 4,
        force_first_bidder_on_passout: bool = True,
    ) -> None:
        self.batch_deals = batch_deals
        self.num_threads = num_threads
        self.history_window = history_window
        self.max_voluntary_wild = max_voluntary_wild
        self.force_first_bidder_on_passout = force_first_bidder_on_passout

    def evaluate(
        self,
        bidder_a: BaseBidder,
        player_a: BaseBot,
        bidder_b: BaseBidder,
        player_b: BaseBot,
        num_deals: int = 500,
        base_seed: int = 700000,
        agent_a_name: Optional[str] = None,
        agent_b_name: Optional[str] = None,
    ) -> BiddingEvalResult:
        t0 = time.perf_counter()
        name_a = agent_a_name or f"{bidder_a.name}+{player_a.name}"
        name_b = agent_b_name or f"{bidder_b.name}+{player_b.name}"

        chunk_deals = min(self.batch_deals, num_deals)
        vec_env = VecEnv(
            num_envs=chunk_deals * 4,
            num_threads=self.num_threads,
            seed=base_seed,
            mode=BiddingMode.STANDARD,
            history_window=self.history_window,
            max_voluntary_wild=self.max_voluntary_wild,
            auto_advance_forced=True,
            auto_reset=False,
            include_oracle=False,
            force_first_bidder_on_passout=self.force_first_bidder_on_passout,
        )

        deal_net_scores = []
        a_ll_games = 0
        mult_sum = 0
        a_bid_counts = [0, 0, 0, 0]

        deal_cursor = 0
        while deal_cursor < num_deals:
            cur_deals = min(chunk_deals, num_deals - deal_cursor)
            seeds = []
            for d in range(chunk_deals):
                s = base_seed + deal_cursor + (d if d < cur_deals else 0)
                seeds.extend([s, s, s, s])

            obs = vec_env.reset_with_seeds(seeds)
            obs["_vec_env"] = vec_env
            active_limit = cur_deals * 4
            done_mask = np.zeros(chunk_deals * 4, dtype=bool)
            done_mask[active_limit:] = True

            a_scores = np.zeros(active_limit, dtype=np.int32)
            a_was_ll = np.zeros(active_limit, dtype=bool)
            game_mults = np.zeros(active_limit, dtype=np.int32)

            while not np.all(done_mask[:active_limit]):
                active_envs = np.flatnonzero(~done_mask[:active_limit])
                cur_players = obs["current_players"][active_envs]
                phases = obs["phases"][active_envs]
                a_seat_for_env = active_envs % 4
                is_a_turn = cur_players == a_seat_for_env

                actions = np.zeros(chunk_deals * 4, dtype=np.int32)

                # Bidding envs
                bid_mask = phases == int(Phase.BIDDING)
                if np.any(bid_mask):
                    bid_a_envs = active_envs[bid_mask & is_a_turn]
                    bid_b_envs = active_envs[bid_mask & (~is_a_turn)]
                    if len(bid_a_envs) > 0:
                        chosen_a = bidder_a.select_bids(obs, bid_a_envs)
                        actions[bid_a_envs] = chosen_a
                        for b in chosen_a:
                            if 0 <= int(b) <= 3:
                                a_bid_counts[int(b)] += 1
                    if len(bid_b_envs) > 0:
                        actions[bid_b_envs] = bidder_b.select_bids(obs, bid_b_envs)

                # Playing envs
                play_mask = phases == int(Phase.PLAYING)
                if np.any(play_mask):
                    play_a_envs = active_envs[play_mask & is_a_turn]
                    play_b_envs = active_envs[play_mask & (~is_a_turn)]
                    if len(play_a_envs) > 0:
                        actions[play_a_envs] = player_a.select_actions(obs, play_a_envs)
                    if len(play_b_envs) > 0:
                        actions[play_b_envs] = player_b.select_actions(obs, play_b_envs)

                obs = vec_env.step(actions)
                obs["_vec_env"] = vec_env

                # Pass-out redeal (流局): settle immediately as 0-score terminal for all 4 players
                # so asymmetric redeals never inject an unpaired new deal into 4-seat duplicate scoring.
                newly_redeal = (obs["redealed"][:active_limit] != 0) & (~done_mask[:active_limit])
                if np.any(newly_redeal):
                    for env_i_np in np.flatnonzero(newly_redeal):
                        env_i = int(env_i_np)
                        a_scores[env_i] = 0
                        a_was_ll[env_i] = False
                        game_mults[env_i] = 0
                    done_mask[:active_limit][newly_redeal] = True

                newly_done = (obs["dones"][:active_limit] != 0) & (~done_mask[:active_limit])
                if np.any(newly_done):
                    for env_i_np in np.flatnonzero(newly_done):
                        env_i = int(env_i_np)
                        a_seat = env_i % 4
                        a_scores[env_i] = int(obs["rewards"][env_i, a_seat])
                        a_was_ll[env_i] = int(obs["terminal_landlords"][env_i]) == a_seat
                        game_mults[env_i] = int(obs["terminal_bids"][env_i])
                    done_mask[:active_limit][newly_done] = True

            for d in range(cur_deals):
                s4 = int(a_scores[4 * d : 4 * d + 4].sum())
                deal_net_scores.append(s4)
                a_ll_games += int(a_was_ll[4 * d : 4 * d + 4].sum())
                mult_sum += int(game_mults[4 * d : 4 * d + 4].sum())

            deal_cursor += cur_deals

        elapsed = time.perf_counter() - t0
        arr = np.asarray(deal_net_scores, dtype=np.float64)
        deal_wins = int((arr > 0).sum())
        deal_draws = int((arr == 0).sum())
        deal_losses = int((arr < 0).sum())
        net_wr = (deal_wins + 0.5 * deal_draws) / max(1, num_deals)

        # Per-game average score = (sum of 4-rotation score) / 4
        per_game_scores = arr / 4.0
        mean_score = float(per_game_scores.mean()) if len(per_game_scores) > 0 else 0.0
        ci95 = float(1.96 * per_game_scores.std(ddof=1) / math.sqrt(max(1, len(per_game_scores)))) if len(per_game_scores) > 1 else 0.0

        return BiddingEvalResult(
            agent_a_name=name_a,
            agent_b_name=name_b,
            num_deals=num_deals,
            deal_wins_a=deal_wins,
            deal_draws=deal_draws,
            deal_losses_a=deal_losses,
            mean_score_a_per_game=mean_score,
            score_ci95=ci95,
            net_deal_win_rate_a=net_wr,
            a_landlord_rate=a_ll_games / max(1, num_deals * 4),
            mean_multiplier=mult_sum / max(1, num_deals * 4),
            a_bid_counts=(a_bid_counts[0], a_bid_counts[1], a_bid_counts[2], a_bid_counts[3]),
            elapsed_sec=elapsed,
        )
