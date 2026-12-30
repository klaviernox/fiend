from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch

from fiend import ACTION_BYTES, HISTORY_ENTRY_BYTES, ORACLE_FEAT_DIM, STATE_FEAT_DIM, WinnerTeam


@dataclass
class RaggedMinibatch:
    state_feats: torch.Tensor          # [M, 802] float32
    oracle_feats: torch.Tensor         # [M, 1126] float32
    history_raw: torch.Tensor          # [M, L, 22] uint8
    history_lens: torch.Tensor         # [M] int32
    hands: torch.Tensor                # [M, 15] uint8
    chosen_actions: torch.Tensor       # [M] int32
    old_log_probs: torch.Tensor        # [M] float32
    advantages: torch.Tensor           # [M] float32
    p_targets: torch.Tensor            # [M] float32
    bid_weights: torch.Tensor          # [M] float32
    is_selfplay: torch.Tensor          # [M] bool
    raw_actions: torch.Tensor          # [N_act, 20] uint8
    env_ids: torch.Tensor              # [N_act] int64
    offsets: torch.Tensor              # [M + 1] int64
    logic_group_ids: torch.Tensor      # [N_act] int64
    action_group_counts: torch.Tensor  # [N_act] int32
    group_env_ids: torch.Tensor        # [G] int64
    num_logic_groups: torch.Tensor     # [M] int32


class SeatRolloutBuffer:
    """Compact 20B ragged trajectory buffer for a single relative seat (0..3).

    Tracks per-env open trajectories across multi-player turns, computes exact
    probability-space GAE(lambda) (with team-consistent zero-sum bootstrapping on
    rollout truncation), and yields Action-Budgeted minibatches to prevent VRAM spikes.
    """

    def __init__(self, seat_id: int, num_envs: int, history_window: int) -> None:
        self.seat_id = seat_id
        self.num_envs = num_envs
        self.history_window = history_window
        self.reset()

    def reset(self) -> None:
        self._count = 0
        self._state_chunks: List[np.ndarray] = []
        self._oracle_chunks: List[np.ndarray] = []
        self._hist_chunks: List[np.ndarray] = []
        self._hist_len_chunks: List[np.ndarray] = []
        self._hand_chunks: List[np.ndarray] = []
        self._chosen_chunks: List[np.ndarray] = []
        self._lp_chunks: List[np.ndarray] = []
        self._val_chunks: List[np.ndarray] = []
        self._selfplay_chunks: List[np.ndarray] = []
        self._mode_chunks: List[np.ndarray] = []

        self._raw_act_chunks: List[np.ndarray] = []
        self._local_gid_chunks: List[np.ndarray] = []
        self._gcnt_chunks: List[np.ndarray] = []
        self._act_lens: List[int] = []
        self._num_groups: List[int] = []

        self._open_episodes: List[List[int]] = [[] for _ in range(self.num_envs)]
        self._completed_episodes: List[Tuple[List[int], float, float]] = []

        # Finalized contiguous arrays
        self.finalized = False
        self.state_feats: np.ndarray = np.empty((0, STATE_FEAT_DIM), dtype=np.float32)
        self.oracle_feats: np.ndarray = np.empty((0, ORACLE_FEAT_DIM), dtype=np.float32)
        self.history_raw: np.ndarray = np.empty((0, self.history_window, HISTORY_ENTRY_BYTES), dtype=np.uint8)
        self.history_lens: np.ndarray = np.empty((0,), dtype=np.int32)
        self.hands: np.ndarray = np.empty((0, 15), dtype=np.uint8)
        self.chosen_actions: np.ndarray = np.empty((0,), dtype=np.int32)
        self.old_log_probs: np.ndarray = np.empty((0,), dtype=np.float32)
        self.value_probs: np.ndarray = np.empty((0,), dtype=np.float32)
        self.is_selfplay: np.ndarray = np.empty((0,), dtype=bool)
        self.match_modes: np.ndarray = np.empty((0,), dtype=np.int8)
        self.raw_actions: np.ndarray = np.empty((0, ACTION_BYTES), dtype=np.uint8)
        self.local_group_ids: np.ndarray = np.empty((0,), dtype=np.int32)
        self.action_group_counts: np.ndarray = np.empty((0,), dtype=np.int32)
        self.action_offsets: np.ndarray = np.zeros((1,), dtype=np.int64)
        self.action_lens: np.ndarray = np.empty((0,), dtype=np.int32)
        self.num_logic_groups: np.ndarray = np.empty((0,), dtype=np.int32)
        self.advantages: np.ndarray = np.empty((0,), dtype=np.float32)
        self.p_targets: np.ndarray = np.empty((0,), dtype=np.float32)
        self.bid_weights: np.ndarray = np.empty((0,), dtype=np.float32)

    def __len__(self) -> int:
        return self._count

    def add_batch(
        self,
        obs: Dict[str, np.ndarray],
        env_indices: np.ndarray,
        chosen_local: np.ndarray,
        old_log_probs: np.ndarray,
        value_probs: np.ndarray,
        is_selfplay: np.ndarray,
        match_modes: Optional[np.ndarray] = None,
    ) -> int:
        m = len(env_indices)
        base_idx = self._count
        if m == 0:
            return base_idx

        self._state_chunks.append(obs["state_feats"][env_indices].copy())
        self._oracle_chunks.append(obs["oracle_feats"][env_indices].copy())
        self._hist_chunks.append(obs["history_raw"][env_indices].copy())
        self._hist_len_chunks.append(obs["history_lens"][env_indices].copy())
        self._hand_chunks.append(obs["hands"][env_indices].copy())
        self._chosen_chunks.append(chosen_local.astype(np.int32, copy=True))
        self._lp_chunks.append(old_log_probs.astype(np.float32, copy=True))
        self._val_chunks.append(value_probs.astype(np.float32, copy=True))
        self._selfplay_chunks.append(is_selfplay.astype(bool, copy=True))
        mm = np.where(is_selfplay, 0, 1).astype(np.int8) if match_modes is None else match_modes.astype(np.int8, copy=True)
        self._mode_chunks.append(mm)

        offsets = obs["offsets"]
        raw_acts = obs["raw_actions"]
        gids = obs["logic_group_ids"]
        gcnts = obs["action_group_counts"]
        n_groups = obs["num_logic_groups"]

        for j, env_i_np in enumerate(env_indices):
            env_i = int(env_i_np)
            a0 = int(offsets[env_i])
            a1 = int(offsets[env_i + 1])
            self._raw_act_chunks.append(raw_acts[a0:a1])
            base_gid = int(gids[a0]) if a1 > a0 else 0
            self._local_gid_chunks.append((gids[a0:a1] - base_gid).astype(np.int32))
            self._gcnt_chunks.append(gcnts[a0:a1])
            self._act_lens.append(a1 - a0)
            self._num_groups.append(int(n_groups[env_i]))
            self._open_episodes[env_i].append(base_idx + j)

        self._count += m
        return base_idx

    def finish_episode(self, env_i: int, winner_team: int, bid_multiplier: int = 1) -> None:
        ep = self._open_episodes[env_i]
        if not ep:
            return
        if self.seat_id == 0:
            z = 1.0 if winner_team == int(WinnerTeam.LANDLORD) else 0.0
        else:
            z = 1.0 if winner_team == int(WinnerTeam.PEASANTS) else 0.0
        self._completed_episodes.append((ep, z, float(bid_multiplier)))
        self._open_episodes[env_i] = []

    def pack_arrays(self) -> None:
        """Consolidate chunked numpy arrays and allocate GAE output buffers."""
        if self._count == 0:
            return
        self.state_feats = np.concatenate(self._state_chunks, axis=0)
        self.oracle_feats = np.concatenate(self._oracle_chunks, axis=0)
        self.history_raw = np.concatenate(self._hist_chunks, axis=0)
        self.history_lens = np.concatenate(self._hist_len_chunks, axis=0)
        self.hands = np.concatenate(self._hand_chunks, axis=0)
        self.chosen_actions = np.concatenate(self._chosen_chunks, axis=0)
        self.old_log_probs = np.concatenate(self._lp_chunks, axis=0)
        self.value_probs = np.concatenate(self._val_chunks, axis=0)
        self.is_selfplay = np.concatenate(self._selfplay_chunks, axis=0)
        self.match_modes = np.concatenate(self._mode_chunks, axis=0)

        self.raw_actions = np.concatenate(self._raw_act_chunks, axis=0)
        self.local_group_ids = np.concatenate(self._local_gid_chunks, axis=0)
        self.action_group_counts = np.concatenate(self._gcnt_chunks, axis=0)
        self.action_lens = np.asarray(self._act_lens, dtype=np.int32)
        self.action_offsets = np.zeros(self._count + 1, dtype=np.int64)
        np.cumsum(self.action_lens, out=self.action_offsets[1:])
        self.num_logic_groups = np.asarray(self._num_groups, dtype=np.int32)

        # Free chunk references immediately
        self._state_chunks.clear()
        self._oracle_chunks.clear()
        self._hist_chunks.clear()
        self._hist_len_chunks.clear()
        self._hand_chunks.clear()
        self._chosen_chunks.clear()
        self._lp_chunks.clear()
        self._val_chunks.clear()
        self._selfplay_chunks.clear()
        self._raw_act_chunks.clear()
        self._local_gid_chunks.clear()
        self._gcnt_chunks.clear()

        self.advantages = np.zeros(self._count, dtype=np.float32)
        self.p_targets = np.zeros(self._count, dtype=np.float32)
        self.bid_weights = np.ones(self._count, dtype=np.float32)

    def finalize(
        self,
        bootstrap_p_next: np.ndarray,
        next_rel_seats: np.ndarray,
        gae_lambda: float = 0.95,
    ) -> None:
        """Consolidate arrays and compute single-seat probability-space GAE(lambda) for all steps."""
        if self._count == 0:
            self.finalized = True
            return

        self.pack_arrays()
        visited = np.zeros(self._count, dtype=bool)

        def _fill_gae(indices: List[int], terminal_v: float, bid_w: float) -> None:
            gae = 0.0
            next_v = float(terminal_v)
            for idx in reversed(indices):
                v_t = float(self.value_probs[idx])
                delta = next_v - v_t
                gae = delta + gae_lambda * gae
                self.advantages[idx] = gae
                self.p_targets[idx] = min(1.0, max(0.0, v_t + gae))
                self.bid_weights[idx] = bid_w
                visited[idx] = True
                next_v = v_t

        for ep, z, bid_w in self._completed_episodes:
            _fill_gae(ep, z, bid_w)
        self._completed_episodes.clear()

        # Bootstrap any episodes truncated at rollout boundary using zero-sum team win-prob relation
        for env_i in range(self.num_envs):
            ep = self._open_episodes[env_i]
            if not ep:
                continue
            same_team = (self.seat_id == 0) == (int(next_rel_seats[env_i]) == 0)
            p_boot = float(bootstrap_p_next[env_i]) if same_team else (1.0 - float(bootstrap_p_next[env_i]))
            # Recover true bid multiplier (1/2/3) from state_feats[:, 800] == highest_bid / 3.0
            trunc_bid_w = max(1.0, float(round(float(self.state_feats[ep[-1], 800]) * 3.0)))
            _fill_gae(ep, p_boot, trunc_bid_w)
            self._open_episodes[env_i] = []

        assert visited.all(), f"Seat {self.seat_id}: some buffer steps missed GAE computation"
        self.finalized = True

    def iter_action_budgeted_minibatches(
        self,
        max_steps: int,
        max_actions: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> Iterator[RaggedMinibatch]:
        """Yield randomized minibatches bounded by both step count and total action budget."""
        assert self.finalized, "Must call finalize() before iterating minibatches"
        if self._count == 0:
            return

        perm = rng.permutation(self._count)
        buckets: List[List[int]] = []
        cur_bucket: List[int] = []
        cur_acts = 0

        for idx_np in perm:
            idx = int(idx_np)
            n_act = int(self.action_lens[idx])
            if cur_bucket and (len(cur_bucket) >= max_steps or cur_acts + n_act > max_actions):
                buckets.append(cur_bucket)
                cur_bucket = [idx]
                cur_acts = n_act
            else:
                cur_bucket.append(idx)
                cur_acts += n_act
        if cur_bucket:
            buckets.append(cur_bucket)

        for b_list in buckets:
            b_idx = np.asarray(b_list, dtype=np.int64)
            m = len(b_idx)
            lens = self.action_lens[b_idx]
            ngrp = self.num_logic_groups[b_idx]

            offsets = np.zeros(m + 1, dtype=np.int64)
            np.cumsum(lens, out=offsets[1:])
            g_offsets = np.zeros(m + 1, dtype=np.int64)
            np.cumsum(ngrp, out=g_offsets[1:])

            raw_slices = []
            gid_slices = []
            gcnt_slices = []
            for j, s in enumerate(b_list):
                a0 = int(self.action_offsets[s])
                a1 = int(self.action_offsets[s + 1])
                raw_slices.append(self.raw_actions[a0:a1])
                gid_slices.append(self.local_group_ids[a0:a1] + g_offsets[j])
                gcnt_slices.append(self.action_group_counts[a0:a1])

            mb_raw_acts = np.concatenate(raw_slices, axis=0)
            mb_gids = np.concatenate(gid_slices, axis=0).astype(np.int64, copy=False)
            mb_gcnts = np.concatenate(gcnt_slices, axis=0)
            mb_env_ids = np.repeat(np.arange(m, dtype=np.int64), lens)
            mb_group_env_ids = np.repeat(np.arange(m, dtype=np.int64), ngrp)

            yield RaggedMinibatch(
                state_feats=torch.from_numpy(self.state_feats[b_idx]).to(device, non_blocking=True),
                oracle_feats=torch.from_numpy(self.oracle_feats[b_idx]).to(device, non_blocking=True),
                history_raw=torch.from_numpy(self.history_raw[b_idx]).to(device, non_blocking=True),
                history_lens=torch.from_numpy(self.history_lens[b_idx]).to(device, non_blocking=True),
                hands=torch.from_numpy(self.hands[b_idx]).to(device, non_blocking=True),
                chosen_actions=torch.from_numpy(self.chosen_actions[b_idx]).to(device, non_blocking=True),
                old_log_probs=torch.from_numpy(self.old_log_probs[b_idx]).to(device, non_blocking=True),
                advantages=torch.from_numpy(self.advantages[b_idx]).to(device, non_blocking=True),
                p_targets=torch.from_numpy(self.p_targets[b_idx]).to(device, non_blocking=True),
                bid_weights=torch.from_numpy(self.bid_weights[b_idx]).to(device, non_blocking=True),
                is_selfplay=torch.from_numpy(self.is_selfplay[b_idx]).to(device, non_blocking=True),
                raw_actions=torch.from_numpy(mb_raw_acts).to(device, non_blocking=True),
                env_ids=torch.from_numpy(mb_env_ids).to(device, non_blocking=True),
                offsets=torch.from_numpy(offsets).to(device, non_blocking=True),
                logic_group_ids=torch.from_numpy(mb_gids).to(device, non_blocking=True),
                action_group_counts=torch.from_numpy(mb_gcnts).to(device, non_blocking=True),
                group_env_ids=torch.from_numpy(mb_group_env_ids).to(device, non_blocking=True),
                num_logic_groups=torch.from_numpy(ngrp).to(device, non_blocking=True),
            )


class GlobalEpisodeGAETracker:
    """Computes global-decision-step team-aligned GAE(lambda) across all 4 seats.

    Uses every already-computed OracleCritic valuation p_t across all 4 seats (including
    frozen historical opponents on pool envs) so intermediate teammate/opponent transitions
    decay smoothly by lambda^{k-t} instead of entering with full weight 1.0 across seat skips.
    """

    def __init__(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.reset()

    def reset(self) -> None:
        # Per env: list of (p_ll_t, trainable_seat_id_or_-1, buf_idx_or_-1, step_bid_w)
        self._open_episodes: List[List[Tuple[float, int, int, float]]] = [
            [] for _ in range(self.num_envs)
        ]
        self._completed_episodes: List[Tuple[List[Tuple[float, int, int, float]], float, float]] = []

    def record_batch(
        self,
        env_indices: np.ndarray,
        rel_seats: np.ndarray,
        value_probs: np.ndarray,
        bid_multipliers: np.ndarray,
        trainable_seat_ids: np.ndarray,
        trainable_buf_indices: np.ndarray,
    ) -> None:
        """Record one global playing decision step for all active playing `env_indices`."""
        for k, env_i_np in enumerate(env_indices):
            env_i = int(env_i_np)
            v = float(value_probs[k])
            p_ll = v if int(rel_seats[k]) == 0 else (1.0 - v)
            self._open_episodes[env_i].append(
                (p_ll, int(trainable_seat_ids[k]), int(trainable_buf_indices[k]), float(bid_multipliers[k]))
            )

    def finish_episode(self, env_i: int, winner_team: int, bid_multiplier: int = 1) -> None:
        ep = self._open_episodes[env_i]
        if not ep:
            return
        z_ll = 1.0 if winner_team == int(WinnerTeam.LANDLORD) else 0.0
        self._completed_episodes.append((ep, z_ll, float(bid_multiplier)))
        self._open_episodes[env_i] = []

    def finalize_buffers(
        self,
        buffers: List[SeatRolloutBuffer],
        bootstrap_p_next: np.ndarray,
        next_rel_seats: np.ndarray,
        gae_lambda: float = 0.97,
    ) -> None:
        """Pack all 4 SeatRolloutBuffers and scatter exact global-step team-aligned GAE(lambda)."""
        visited: List[np.ndarray] = []
        for buf in buffers:
            buf.pack_arrays()
            buf._open_episodes = [[] for _ in range(buf.num_envs)]
            buf._completed_episodes.clear()
            visited.append(np.zeros(len(buf), dtype=bool))

        def _fill_global_gae(
            steps: List[Tuple[float, int, int, float]],
            terminal_p_ll: float,
            bid_w: float,
        ) -> None:
            gae_ll = 0.0
            next_p_ll = float(terminal_p_ll)
            for p_ll, seat_id, buf_idx, _step_bw in reversed(steps):
                delta_ll = next_p_ll - p_ll
                gae_ll = delta_ll + gae_lambda * gae_ll
                if seat_id >= 0 and buf_idx >= 0:
                    adv = gae_ll if seat_id == 0 else -gae_ll
                    v_t = p_ll if seat_id == 0 else (1.0 - p_ll)
                    buf = buffers[seat_id]
                    buf.advantages[buf_idx] = adv
                    buf.p_targets[buf_idx] = min(1.0, max(0.0, v_t + adv))
                    buf.bid_weights[buf_idx] = bid_w
                    visited[seat_id][buf_idx] = True
                next_p_ll = p_ll

        for ep, z_ll, bid_w in self._completed_episodes:
            _fill_global_gae(ep, z_ll, bid_w)
        self._completed_episodes.clear()

        for env_i in range(self.num_envs):
            ep = self._open_episodes[env_i]
            if not ep:
                continue
            v_next = float(bootstrap_p_next[env_i])
            p_boot_ll = v_next if int(next_rel_seats[env_i]) == 0 else (1.0 - v_next)
            trunc_bid_w = max(1.0, float(ep[-1][3]))
            _fill_global_gae(ep, p_boot_ll, trunc_bid_w)
            self._open_episodes[env_i] = []

        for seat_id, buf in enumerate(buffers):
            assert visited[seat_id].all(), f"Seat {seat_id}: some buffer steps missed global GAE computation"
            buf.finalized = True
