from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from fiend import BiddingMode, VecEnv, WinnerTeam
from fiend.bots.heuristic_bot import BaseBot


def compute_elo_diff(win_rate: float, num_samples: int) -> tuple[float, float]:
    """Compute Elo difference and approximate 95% CI half-width from win_rate in [0, 1]."""
    eps = 0.5 / max(1, num_samples)
    p = min(max(win_rate, eps), 1.0 - eps)
    elo_diff = -400.0 * math.log10(1.0 / p - 1.0)

    # Delta-method standard error of Elo: d(Elo)/dp = 400 / (ln(10) * p * (1 - p))
    se_p = math.sqrt(p * (1.0 - p) / max(1, num_samples))
    se_elo = (400.0 / (math.log(10.0) * p * (1.0 - p))) * se_p
    ci95 = 1.96 * se_elo
    return elo_diff, ci95


@dataclass
class DuplicateEvalResult:
    agent_a_name: str
    agent_b_name: str
    num_deals: int
    pair_wins_a: int          # Agent A wins both Game A (as LL) and Game B (as Peasants)
    pair_draws: int           # 1-1 split
    pair_losses_a: int        # Agent B wins both
    a_landlord_wins: int      # Agent A wins Game A (as Landlord)
    a_peasant_wins: int       # Agent A wins Game B (as Peasants)
    b_landlord_wins: int      # Agent B wins Game B (as Landlord)
    b_peasant_wins: int       # Agent B wins Game A (as Peasants)
    net_win_rate_a: float     # (pair_wins_a + 0.5 * pair_draws) / num_deals
    elo_diff_a_vs_b: float    # Elo(A) - Elo(B)
    elo_ci95: float
    anchor_elo_b: float
    elo_a: float
    elapsed_sec: float
    total_decision_steps: int
    total_forced_steps: int

    def summary(self) -> str:
        total_games = self.num_deals * 2
        gps = total_games / max(self.elapsed_sec, 1e-6)
        return (
            f"Duplicate Evaluation: {self.agent_a_name} vs {self.agent_b_name} "
            f"({self.num_deals} deals = {total_games} games in {self.elapsed_sec:.2f}s, {gps:.1f} games/s)\n"
            f"  Pair Record (A): {self.pair_wins_a}W - {self.pair_draws}D - {self.pair_losses_a}L "
            f"| Net Win Rate: {self.net_win_rate_a * 100:.2f}%\n"
            f"  Side Win Rates:  {self.agent_a_name} Landlord={100.0 * self.a_landlord_wins / self.num_deals:.2f}%, "
            f"Peasants={100.0 * self.a_peasant_wins / self.num_deals:.2f}% | "
            f"{self.agent_b_name} Landlord={100.0 * self.b_landlord_wins / self.num_deals:.2f}%, "
            f"Peasants={100.0 * self.b_peasant_wins / self.num_deals:.2f}%\n"
            f"  Elo Rating:      {self.agent_b_name}={self.anchor_elo_b:.1f} (anchor) -> "
            f"{self.agent_a_name}={self.elo_a:.1f} "
            f"(diff={self.elo_diff_a_vs_b:+.1f} +/- {self.elo_ci95:.1f}, 95% CI)"
        )


class DuplicateEvaluator:
    """Paired Duplicate Deal Evaluator cancelling deal luck variance.

    For each deal seed `s`, runs 2 games with identical dealt cards, bottom cards, and landlord seat:
      - Even env (2k):   Agent A plays Landlord (seat 0), Agent B plays Peasants (seats 1,2,3)
      - Odd  env (2k+1): Agent B plays Landlord (seat 0), Agent A plays Peasants (seats 1,2,3)
    """

    def __init__(
        self,
        batch_deals: int = 64,
        num_threads: int = 0,
        history_window: int = 24,
        max_voluntary_wild: int = 4,
        include_oracle: bool = False,
        mode: BiddingMode = BiddingMode.RANDOM,
    ) -> None:
        self.batch_deals = batch_deals
        self.num_threads = num_threads
        self.history_window = history_window
        self.max_voluntary_wild = max_voluntary_wild
        self.include_oracle = include_oracle
        self.mode = mode

    def evaluate(
        self,
        agent_a: BaseBot,
        agent_b: BaseBot,
        num_deals: int = 2000,
        base_seed: int = 100000,
        anchor_elo_b: float = 1000.0,
    ) -> DuplicateEvalResult:
        t0 = time.perf_counter()

        pair_wins_a = 0
        pair_draws = 0
        pair_losses_a = 0
        a_ll_wins = 0
        a_p_wins = 0
        total_dec_steps = 0
        total_forced_steps = 0

        # Allocate one reusable VecEnv with 2 * batch_deals slots (even=A_LL, odd=B_LL)
        chunk_deals = min(self.batch_deals, num_deals)
        vec_env = VecEnv(
            num_envs=chunk_deals * 2,
            num_threads=self.num_threads,
            seed=base_seed,
            mode=self.mode,
            history_window=self.history_window,
            max_voluntary_wild=self.max_voluntary_wild,
            auto_advance_forced=True,
            auto_reset=False,
            include_oracle=self.include_oracle,
        )

        deal_cursor = 0
        while deal_cursor < num_deals:
            cur_deals = min(chunk_deals, num_deals - deal_cursor)
            seeds = []
            for d in range(chunk_deals):
                s = base_seed + deal_cursor + (d if d < cur_deals else 0)
                seeds.append(s)
                seeds.append(s)

            obs = vec_env.reset_with_seeds(seeds)
            obs["_vec_env"] = vec_env
            total_forced_steps += int(obs["forced_steps"][: cur_deals * 2].sum())

            active_limit = cur_deals * 2
            done_mask = np.zeros(chunk_deals * 2, dtype=bool)
            done_mask[active_limit:] = True  # ignore trailing pad slots on final chunk
            winners = np.zeros(active_limit, dtype=np.uint8)

            while not np.all(done_mask[:active_limit]):
                active_envs = np.flatnonzero(~done_mask[:active_limit])
                rel_seats = obs["relative_seats"][active_envs]
                is_even = (active_envs % 2) == 0

                # Even envs: A is Landlord (rel_seat == 0), B is Peasants (rel_seat != 0)
                # Odd  envs: B is Landlord (rel_seat == 0), A is Peasants (rel_seat != 0)
                a_turn_mask = (is_even & (rel_seats == 0)) | ((~is_even) & (rel_seats != 0))
                a_envs = active_envs[a_turn_mask]
                b_envs = active_envs[~a_turn_mask]

                actions = np.zeros(chunk_deals * 2, dtype=np.int32)
                if len(a_envs) > 0:
                    actions[a_envs] = agent_a.select_actions(obs, a_envs)
                if len(b_envs) > 0:
                    actions[b_envs] = agent_b.select_actions(obs, b_envs)

                total_dec_steps += len(active_envs)
                obs = vec_env.step(actions)
                obs["_vec_env"] = vec_env
                total_forced_steps += int(obs["forced_steps"][active_envs].sum())

                newly_done = (obs["dones"][:active_limit] != 0) & (~done_mask[:active_limit])
                if np.any(newly_done):
                    winners[newly_done] = obs["terminal_winner_teams"][:active_limit][newly_done]
                    done_mask[:active_limit][newly_done] = True

            # Tally paired outcomes
            for d in range(cur_deals):
                w_even = int(winners[2 * d])      # A as Landlord
                w_odd = int(winners[2 * d + 1])   # A as Peasants
                a_won_ll = (w_even == int(WinnerTeam.LANDLORD))
                a_won_p = (w_odd == int(WinnerTeam.PEASANTS))
                if a_won_ll:
                    a_ll_wins += 1
                if a_won_p:
                    a_p_wins += 1
                if a_won_ll and a_won_p:
                    pair_wins_a += 1
                elif (not a_won_ll) and (not a_won_p):
                    pair_losses_a += 1
                else:
                    pair_draws += 1

            deal_cursor += cur_deals

        elapsed = time.perf_counter() - t0
        net_wr = (pair_wins_a + 0.5 * pair_draws) / max(1, num_deals)
        elo_diff, ci95 = compute_elo_diff(net_wr, num_deals)

        return DuplicateEvalResult(
            agent_a_name=agent_a.name,
            agent_b_name=agent_b.name,
            num_deals=num_deals,
            pair_wins_a=pair_wins_a,
            pair_draws=pair_draws,
            pair_losses_a=pair_losses_a,
            a_landlord_wins=a_ll_wins,
            a_peasant_wins=a_p_wins,
            b_landlord_wins=num_deals - a_p_wins,
            b_peasant_wins=num_deals - a_ll_wins,
            net_win_rate_a=net_wr,
            elo_diff_a_vs_b=elo_diff,
            elo_ci95=ci95,
            anchor_elo_b=anchor_elo_b,
            elo_a=anchor_elo_b + elo_diff,
            elapsed_sec=elapsed,
            total_decision_steps=total_dec_steps,
            total_forced_steps=total_forced_steps,
        )
