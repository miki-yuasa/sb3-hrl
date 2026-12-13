"""Off-policy candidate subgoal relabeling kernels for HIRO."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import DQN, TD3
from stable_baselines3.common.torch_layers import FlattenExtractor
from torch import nn

MAX_RELABEL_EVALS = 1_000_000


def split_worker_mlp(
    worker: TD3 | DQN,
) -> tuple[nn.Module, nn.Linear | None, nn.Module | None]:
    """Extract worker scoring network and optional first-layer linear split."""
    if isinstance(worker, TD3):
        full_mod: nn.Module = worker.actor
        feat_ext = worker.actor.features_extractor
        seq = worker.actor.mu
    else:
        full_mod = worker.q_net
        feat_ext = worker.q_net.features_extractor
        seq = worker.q_net.q_net

    if (
        isinstance(feat_ext, FlattenExtractor)
        and len(seq) >= 1
        and isinstance(seq[0], nn.Linear)
    ):
        return full_mod, seq[0], seq[1:]
    return full_mod, None, None


def eval_worker_candidates(
    states_t: th.Tensor,
    goals_t: th.Tensor,
    full_mod: nn.Module,
    first_linear: nn.Linear | None,
    rest_layers: nn.Module | None,
    obs_dim: int,
) -> th.Tensor:
    """Evaluate worker network across ``(B, K, c)`` state-goal candidates."""
    bsz, num_cands, horizon, _ = goals_t.shape
    if first_linear is not None and rest_layers is not None:
        weight = first_linear.weight
        bias = first_linear.bias
        h_state = F.linear(states_t, weight[:, :obs_dim], bias).unsqueeze(1)
        h_goal = F.linear(goals_t, weight[:, obs_dim:])
        hidden = h_state + h_goal
        flat_out = rest_layers(hidden.reshape(-1, hidden.shape[-1]))
        return flat_out.reshape(bsz, num_cands, horizon, -1)

    states_exp = states_t.unsqueeze(1).expand(-1, num_cands, -1, -1)
    flat_in = th.cat([states_exp, goals_t], dim=-1).reshape(
        -1, obs_dim + goals_t.shape[-1]
    )
    return full_mod(flat_in).reshape(bsz, num_cands, horizon, -1)


def score_predictions_torch(
    preds: th.Tensor,
    actual_actions: th.Tensor,
    valid_mask: th.Tensor,
    discrete_worker: bool,
    sigma: float,
) -> th.Tensor:
    """Score candidate worker predictions against recorded actions on device."""
    if discrete_worker:
        log_probs = F.log_softmax(preds, dim=3)
        idx = (
            actual_actions[:, :, 0]
            .long()[:, None, :, None]
            .expand(-1, preds.shape[1], -1, 1)
        )
        selected = th.gather(log_probs, 3, idx).squeeze(-1)
        return (selected * valid_mask[:, None, :]).sum(dim=2)

    diffs = (actual_actions.unsqueeze(1) - preds) * valid_mask[:, None, :, None]
    return -0.5 * ((diffs / sigma) ** 2).sum(dim=(2, 3))


def _relabel_chunk_torch(
    *,
    states_np: np.ndarray,
    shifts_np: np.ndarray,
    deltas_np: np.ndarray,
    actions_np: np.ndarray,
    lengths_sl: np.ndarray,
    cur_actions_sl: np.ndarray,
    device: th.device,
    bounds: tuple[th.Tensor, th.Tensor, th.Tensor],
    horizon_idx: th.Tensor,
    goal_std: th.Tensor,
    remaining: int,
    discrete_worker: bool,
    sigma: float,
    worker_parts: tuple[Any, Any, Any, int],
) -> th.Tensor:
    """Relabel one VRAM-bounded slice of sampled macro-transitions on device."""
    low_t, high_t, span_t = bounds
    full_mod, first_lin, rest_layers, obs_dim = worker_parts
    bsz = len(lengths_sl)
    lengths_t = th.as_tensor(lengths_sl, device=device, dtype=th.long)
    cur_act_t = th.as_tensor(cur_actions_sl, device=device, dtype=th.float32)
    states_t = th.as_tensor(states_np, device=device, dtype=th.float32)
    shifts_t = th.as_tensor(shifts_np, device=device, dtype=th.float32)
    delta_t = th.as_tensor(deltas_np, device=device, dtype=th.float32)
    act_t = th.as_tensor(actions_np, device=device, dtype=th.float32)

    old_g = low_t + 0.5 * (cur_act_t + 1.0) * (high_t - low_t)
    cands_list = [old_g.unsqueeze(1), delta_t.unsqueeze(1)]
    if remaining > 0:
        noise = (
            th.randn((bsz, remaining, low_t.shape[0]), device=device) * goal_std
        )
        cands_list.append(th.clamp(delta_t.unsqueeze(1) + noise, low_t, high_t))
    cands = th.cat(cands_list, dim=1)

    preds = eval_worker_candidates(
        states_t,
        cands.unsqueeze(2) + shifts_t.unsqueeze(1),
        full_mod,
        first_lin,
        rest_layers,
        obs_dim,
    )
    valid_mask = (horizon_idx < lengths_t.unsqueeze(1)).float()
    scores = score_predictions_torch(
        preds, act_t, valid_mask, discrete_worker, sigma
    )
    best_g = cands[th.arange(bsz, device=device), scores.argmax(dim=1)]
    scaled = 2.0 * (best_g - low_t) / span_t - 1.0
    return th.where((lengths_t > 0).unsqueeze(1), scaled, cur_act_t)


def relabel_goals_torch(
    *,
    micro_obs: np.ndarray,
    micro_shifts: np.ndarray,
    micro_deltas: np.ndarray,
    micro_actions: np.ndarray,
    micro_lengths: np.ndarray,
    batch_inds: np.ndarray,
    env_indices: np.ndarray,
    current_actions: np.ndarray,
    worker: TD3 | DQN,
    obs_dim: int,
    device: th.device,
    bounds: tuple[th.Tensor, th.Tensor, th.Tensor],
    subgoal_freq: int,
    discrete_worker: bool,
    candidate_count: int,
    noise_scale: float,
    action_sigma: float,
) -> th.Tensor:
    """Relabel sampled manager subgoals on device in strict FP32."""
    lengths_np = micro_lengths[batch_inds, env_indices]
    if not np.any(lengths_np > 0):
        return th.as_tensor(
            current_actions.copy(), device=device, dtype=th.float32
        )

    worker_parts = (*split_worker_mlp(worker), obs_dim)
    remaining = max(candidate_count - 2, 0)
    num_cands = 2 + remaining
    sigma = max(action_sigma, 1e-6)
    chunk_sz = max(1, MAX_RELABEL_EVALS // max(num_cands * subgoal_freq, 1))
    total_b = len(batch_inds)
    out_chunks: list[th.Tensor] = []

    with th.inference_mode():
        goal_std = noise_scale * bounds[2]
        horizon_idx = th.arange(subgoal_freq, device=device).unsqueeze(0)
        for start in range(0, total_b, chunk_sz):
            sl = slice(start, min(start + chunk_sz, total_b))
            b_sl, e_sl = batch_inds[sl], env_indices[sl]
            out_chunks.append(
                _relabel_chunk_torch(
                    states_np=micro_obs[b_sl, e_sl],
                    shifts_np=micro_shifts[b_sl, e_sl],
                    deltas_np=micro_deltas[b_sl, e_sl],
                    actions_np=micro_actions[b_sl, e_sl],
                    lengths_sl=lengths_np[sl],
                    cur_actions_sl=current_actions[sl],
                    device=device,
                    bounds=bounds,
                    horizon_idx=horizon_idx,
                    goal_std=goal_std,
                    remaining=remaining,
                    discrete_worker=discrete_worker,
                    sigma=sigma,
                    worker_parts=worker_parts,
                )
            )

    if len(out_chunks) == 1:
        return out_chunks[0].clone()
    return th.cat(out_chunks, dim=0).clone()


def relabel_goals_numpy(
    states: np.ndarray,
    shifts: np.ndarray,
    delta_goals: np.ndarray,
    actual_actions: np.ndarray,
    lengths: np.ndarray,
    current_actions: np.ndarray,
    subgoal_space: spaces.Box,
    action_fn: Callable[[np.ndarray], np.ndarray],
    *,
    discrete_worker: bool,
    candidate_count: int,
    noise_scale: float,
    action_sigma: float,
) -> np.ndarray:
    """Relabel sampled manager actions in NumPy using a custom callable."""
    has_data = lengths > 0
    if not np.any(has_data):
        return current_actions.copy()

    bsz, horizon, obs_dim = states.shape
    sigma = max(action_sigma, 1e-6)
    low = subgoal_space.low
    high = subgoal_space.high
    span = np.maximum(high - low, 1e-6)
    remaining = max(candidate_count - 2, 0)
    num_cands = 2 + remaining

    valid_mask = np.arange(horizon)[None, :] < lengths[:, None]
    old_goals = (low + 0.5 * (current_actions + 1.0) * (high - low)).astype(
        np.float32
    )
    cand_parts = [old_goals[:, None, :], delta_goals[:, None, :]]
    if remaining > 0:
        noise = np.random.normal(
            0.0,
            noise_scale * span,
            size=(bsz, remaining, int(low.shape[0])),
        ).astype(np.float32)
        cand_parts.append(np.clip(delta_goals[:, None, :] + noise, low, high))
    cands = np.concatenate(cand_parts, axis=1)
    goals = cands[:, :, None, :] + shifts[:, None, :, :]

    states_exp = np.broadcast_to(
        states[:, None, :, :], (bsz, num_cands, horizon, obs_dim)
    )
    worker_in = np.concatenate([states_exp, goals], axis=3).reshape(
        -1, obs_dim + goals.shape[-1]
    )
    preds = action_fn(worker_in).reshape(bsz, num_cands, horizon, -1)

    if discrete_worker:
        shifted_q = preds - np.max(preds, axis=3, keepdims=True)
        log_p = shifted_q - np.log(
            np.sum(np.exp(shifted_q), axis=3, keepdims=True)
        )
        a_idx = actual_actions[:, :, 0].astype(np.int64)
        chosen = np.take_along_axis(
            log_p, a_idx[:, None, :, None], axis=3
        ).squeeze(-1)
        scores = np.sum(chosen * valid_mask[:, None, :], axis=2)
    else:
        masked = (actual_actions[:, None, :, :] - preds) * valid_mask[
            :, None, :, None
        ]
        scores = -0.5 * np.sum((masked / sigma) ** 2, axis=(2, 3))

    best_goals = cands[np.arange(bsz), np.argmax(scores, axis=1)]
    relabeled = current_actions.copy()
    relabeled[has_data] = (
        2.0 * (best_goals[has_data] - low) / span - 1.0
    ).astype(np.float32)
    return relabeled
