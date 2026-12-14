"""Transition collection and model component setup helpers for ALLO."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common import buffers
from stable_baselines3.common.vec_env import VecEnv
from tqdm.rich import tqdm

from .engine import AlloStepEngine, create_allo_optimizer
from .flattener import ObservationFlattener, sample_random_actions
from .sampling import TransitionSampler

if TYPE_CHECKING:
    from .allo import ALLO, _LaplacianFeatureNet

_ObsBatch = np.ndarray | dict[str, np.ndarray]


def setup_allo_components(
    model: ALLO, net_cls: type[_LaplacianFeatureNet]
) -> None:
    """Initialize flattener, sampler, feature network, duals, and engine."""
    if th.cuda.is_available() and model.device.type == "cuda":
        th.set_float32_matmul_precision("high")

    model._replay_buffer = None
    model._allo_last_obs = None
    model._allo_last_flat_obs = None

    model._flattener = ObservationFlattener(model.observation_space)
    model._flat_obs_space = model._flattener.flat_space
    model._obs_dim = model._flattener.obs_dim
    obs_shape = model.observation_space.shape
    model._obs_ndim = len(obs_shape) if obs_shape is not None else 1

    model._sampler = TransitionSampler(
        pair_horizon=model.pair_horizon,
        gamma_pairs=model.gamma_pairs,
        obs_dim=model._obs_dim,
        n_envs=model.n_envs,
        device=model.device,
    )
    model._lag_values = model._sampler.lag_values
    model._lag_probs = model._sampler.lag_probs
    model._th_lag_values = model._sampler.th_lag_values
    model._th_lag_probs = model._sampler.th_lag_probs

    model._setup_lr_schedule()
    model.policy = model.policy_class(
        model.observation_space, model.action_space
    ).to(model.device)
    model.feature_net = net_cls(
        input_dim=model._obs_dim,
        feature_dim=model.representation_dim,
        hidden_dims=tuple(model.hidden_dims),
    ).to(model.device)
    model.optimizer = create_allo_optimizer(
        model.feature_net, float(model.lr_schedule(1.0)), model.device
    )

    shape = (model.representation_dim, model.representation_dim)
    model.dual_variables = th.zeros(
        shape, dtype=th.float32, device=model.device
    )
    model.dual_velocities = th.zeros(
        shape, dtype=th.float32, device=model.device
    )
    model.barrier_coeffs = th.full(
        shape, model.barrier_int, dtype=th.float32, device=model.device
    )
    use_graph = (
        model.use_cuda_graph if "use_cuda_graph" in model.__dict__ else True
    )
    model._engine = AlloStepEngine(
        feature_net=model.feature_net,
        optimizer=model.optimizer,
        dual_variables=model.dual_variables,
        dual_velocities=model.dual_velocities,
        barrier_coeffs=model.barrier_coeffs,
        representation_dim=model.representation_dim,
        grad_clip_norm=model.grad_clip_norm,
        lr_duals=model.lr_duals,
        dual_momentum=model.dual_momentum,
        dual_min=model.dual_min,
        dual_max=model.dual_max,
        lr_barrier_coeff=model.lr_barrier_coeff,
        barrier_min=model.barrier_min,
        barrier_max=model.barrier_max,
        use_barrier_for_duals=model.use_barrier_for_duals,
        device=model.device,
        use_cuda_graph=use_graph,
    )


def _extract_terminal_next_obs(
    flattener: ObservationFlattener,
    new_flat_obs: np.ndarray,
    dones: np.ndarray,
    infos: Sequence[dict[str, Any]],
) -> np.ndarray:
    """Substitute true ``terminal_observation`` rows where ``dones`` fired."""
    if not np.any(dones):
        return new_flat_obs
    next_for_buffer = new_flat_obs.copy()
    for env_idx in np.flatnonzero(dones):
        term_obs = infos[int(env_idx)].get("terminal_observation")
        if term_obs is not None:
            flattener.flatten_single(
                term_obs, out=next_for_buffer[int(env_idx)]
            )
    return next_for_buffer


def _report_collection_step(
    *,
    pbar: tqdm | None,
    verbose: int,
    step_idx: int,
    steps_to_collect: int,
    log_every: int,
    slots: int,
    n_envs: int,
) -> None:
    """Update tqdm bar or emit periodic stdout collection progress."""
    if pbar is not None:
        pbar.update(n_envs)
        return
    if verbose < 1 or step_idx % log_every != 0:
        return
    pct = 100.0 * float(step_idx) / float(steps_to_collect)
    print(
        f"[ALLO] Collection progress: {step_idx}/{steps_to_collect} "
        f"({pct:.1f}%), replay_size={slots * n_envs} "
        f"(slots={slots}, n_envs={n_envs})"
    )


def collect_allo_transitions(
    *,
    env: VecEnv,
    action_space: spaces.Space[Any],
    replay_buffer: buffers.ReplayBuffer,
    flattener: ObservationFlattener,
    steps_to_collect: int,
    last_obs: _ObsBatch | None,
    last_flat_obs: np.ndarray | None,
    progress_bar: bool,
    verbose: int,
) -> tuple[_ObsBatch, np.ndarray]:
    """Collect vectorized random transitions into ``replay_buffer``."""
    n_envs = int(env.num_envs)
    if last_obs is None:
        last_obs = cast(_ObsBatch, env.reset())
        obs_batch = flattener.flatten_batch(last_obs)
    elif last_flat_obs is not None:
        obs_batch = last_flat_obs
    else:
        obs_batch = flattener.flatten_batch(last_obs)

    pbar = (
        tqdm(
            total=steps_to_collect * n_envs,
            desc="ALLO sample collection",
            unit="samples",
            leave=False,
        )
        if progress_bar
        else None
    )
    log_every = max(steps_to_collect // 20, 1)

    try:
        for step_idx in range(1, steps_to_collect + 1):
            actions = sample_random_actions(action_space, n_envs)
            raw_new_obs, rewards, dones, infos = env.step(actions)
            new_obs = cast(_ObsBatch, raw_new_obs)
            new_flat_obs = flattener.flatten_batch(new_obs)
            next_for_buffer = _extract_terminal_next_obs(
                flattener, new_flat_obs, dones, infos
            )
            replay_buffer.add(
                obs=obs_batch,
                next_obs=next_for_buffer,
                action=actions,
                reward=rewards,
                done=dones,
                infos=infos,
            )
            last_obs = new_obs
            obs_batch = new_flat_obs
            _report_collection_step(
                pbar=pbar,
                verbose=verbose,
                step_idx=step_idx,
                steps_to_collect=steps_to_collect,
                log_every=log_every,
                slots=replay_buffer.size(),
                n_envs=n_envs,
            )
    finally:
        if pbar is not None:
            pbar.close()

    return last_obs, obs_batch


def record_collection_stats(
    model: ALLO, *, steps: int, size_before: int, size_after: int
) -> None:
    """Record collection diagnostics when an SB3 logger is initialized."""
    if "_logger" not in model.__dict__:
        return
    added = max(size_after - size_before, 0)
    model.logger.record("collect/requested_steps", float(steps))
    model.logger.record("collect/replay_size", float(size_after * model.n_envs))
    model.logger.record("collect/replay_slots", float(size_after))
    model.logger.record(
        "collect/collected_samples", float(added * model.n_envs)
    )
    model.logger.record("collect/collected_slots", float(added))
    model.logger.record(
        "collect/replay_full", float(int(model.replay_buffer.full))
    )
    model.logger.dump(step=size_after)


def execute_allo_collection(
    model: ALLO,
    *,
    num_steps: int | None,
    progress_bar: bool,
) -> None:
    """Validate request, populate replay buffer, and refresh GPU cache."""
    if model.env is None:
        raise RuntimeError("ALLO environment is not initialized.")
    steps = (
        int(model.replay_buffer.buffer_size)
        if num_steps is None
        else int(num_steps)
    )
    if steps <= 0:
        raise ValueError("num_steps must be a positive integer.")

    size_before = model.replay_buffer.size()
    model._allo_last_obs, model._allo_last_flat_obs = collect_allo_transitions(
        env=model.env,
        action_space=model.action_space,
        replay_buffer=model.replay_buffer,
        flattener=model._flattener,
        steps_to_collect=steps,
        last_obs=model._allo_last_obs,
        last_flat_obs=model._allo_last_flat_obs,
        progress_bar=progress_bar,
        verbose=model.verbose,
    )
    size_after = model.replay_buffer.size()
    model._setup_gpu_buffer()
    record_collection_stats(
        model, steps=steps, size_before=size_before, size_after=size_after
    )
