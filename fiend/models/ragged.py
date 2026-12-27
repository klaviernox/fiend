from __future__ import annotations

from typing import Tuple

import torch


def segmented_log_softmax(
    logits: torch.Tensor,
    env_ids: torch.Tensor,
    num_envs: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable segmented log_softmax & softmax over ragged batches in fp32.

    Args:
        logits: [N] raw or effective logits.
        env_ids: [N] int64 segment IDs in [0, num_envs - 1].
        num_envs: number of segments B.

    Returns:
        log_probs: [N] float32 log probabilities summing (exp) to 1 within each segment.
        probs: [N] float32 probabilities summing to 1 within each segment.
    """
    logits_f = logits.to(torch.float32)
    env_ids_l = env_ids.to(torch.long)

    if logits_f.numel() == 0:
        empty = torch.empty_like(logits_f)
        return empty, empty

    max_per_env = torch.full((num_envs,), float("-inf"), dtype=torch.float32, device=logits_f.device)
    max_per_env.scatter_reduce_(0, env_ids_l, logits_f.detach(), reduce="amax", include_self=True)

    shifted = logits_f - max_per_env[env_ids_l]
    exp_shifted = torch.exp(shifted)

    sum_exp = torch.zeros((num_envs,), dtype=torch.float32, device=logits_f.device)
    sum_exp.scatter_add_(0, env_ids_l, exp_shifted)
    denom = sum_exp[env_ids_l].clamp(min=1e-30)

    log_probs = shifted - torch.log(denom)
    probs = exp_shifted / denom
    return log_probs, probs


@torch.no_grad()
def segmented_sample(
    logits: torch.Tensor,
    env_ids: torch.Tensor,
    offsets: torch.Tensor,
    num_envs: int,
    greedy: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU sampling (or argmax) of 1 action per non-empty segment via Gumbel-Max.

    Args:
        logits: [N] effective logits.
        env_ids: [N] int64 segment IDs in [0, num_envs - 1].
        offsets: [B + 1] int64 or int32 segment start offsets.
        num_envs: B.
        greedy: if True, picks argmax per segment instead of sampling.

    Returns:
        chosen_local: [B] int32 local action index within each segment (0 for empty segments).
        chosen_global: [B] int64 global index in [0, N - 1] (-1 for empty segments).
    """
    device = logits.device
    n = logits.shape[0]
    if n == 0:
        return (
            torch.zeros((num_envs,), dtype=torch.int32, device=device),
            torch.full((num_envs,), -1, dtype=torch.int64, device=device),
        )

    scores = logits.to(torch.float32)
    if not greedy:
        u = torch.rand_like(scores).clamp_(1e-7, 1.0 - 1e-7)
        scores = scores - torch.log(-torch.log(u))

    env_ids_l = env_ids.to(torch.long)
    max_val = torch.full((num_envs,), float("-inf"), dtype=torch.float32, device=device)
    max_val.scatter_reduce_(0, env_ids_l, scores, reduce="amax", include_self=True)

    is_max = scores == max_val[env_ids_l]
    global_arange = torch.arange(n, dtype=torch.int64, device=device)
    masked_idx = torch.where(is_max, global_arange, torch.full_like(global_arange, -1))

    chosen_global = torch.full((num_envs,), -1, dtype=torch.int64, device=device)
    chosen_global.scatter_reduce_(0, env_ids_l, masked_idx, reduce="amax", include_self=True)

    offsets_l = offsets.to(torch.long)
    chosen_local = torch.where(
        chosen_global >= 0,
        chosen_global - offsets_l[:-1],
        torch.zeros_like(chosen_global),
    ).to(torch.int32)
    return chosen_local, chosen_global


def normalized_logical_marginal_entropy(
    probs: torch.Tensor,
    logic_group_ids: torch.Tensor,
    group_env_ids: torch.Tensor,
    num_logic_groups: torch.Tensor,
) -> torch.Tensor:
    """Compute Normalized Logical Marginal Entropy H_logic(s) in [0, 1] per env.

    Aggregates physical action probabilities into unique logical move groups M_j via scatter_add,
    computes Shannon entropy over P(M_j | s), and normalizes by ln(K) (0 when K <= 1).

    Args:
        probs: [N] float32 physical action probabilities (differentiable).
        logic_group_ids: [N] int64 global group IDs in [0, G - 1].
        group_env_ids: [G] int64 env IDs in [0, B - 1] for each unique logical group.
        num_logic_groups: [B] int32/int64 number of unique logical groups K per env.

    Returns:
        norm_ent: [B] float32 normalized logical marginal entropy in [0, 1].
    """
    num_envs = num_logic_groups.shape[0]
    num_groups = group_env_ids.shape[0]
    device = probs.device

    if num_groups == 0 or probs.numel() == 0:
        return torch.zeros((num_envs,), dtype=torch.float32, device=device)

    g_ids = logic_group_ids.to(torch.long)
    g_env = group_env_ids.to(torch.long)

    group_probs = torch.zeros((num_groups,), dtype=torch.float32, device=device)
    group_probs.scatter_add_(0, g_ids, probs.to(torch.float32))

    safe_p = group_probs.clamp(min=1e-12)
    group_ent = torch.where(
        group_probs > 1e-12,
        -group_probs * torch.log(safe_p),
        torch.zeros_like(group_probs),
    )

    env_ent = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    env_ent.scatter_add_(0, g_env, group_ent)

    k_f = num_logic_groups.to(torch.float32)
    valid_k = k_f > 1.0
    denom = torch.where(valid_k, torch.log(k_f.clamp(min=2.0)), torch.ones_like(k_f))
    norm_ent = torch.where(valid_k, env_ent / denom, torch.zeros_like(env_ent))
    return norm_ent.clamp(min=0.0, max=1.0)
