"""Rollout collection and inference execution helpers for HIRO."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from gymnasium import spaces

from .buffers import HIROReplayBuffer
from .policies import BatchObservationFlattener, extract_env_observation
from .rollout import VectorMacroAccumulator

if TYPE_CHECKING:
    from stable_baselines3.common.callbacks import BaseCallback

    from .hiro import HIRO


def resolve_transition_next_obs(
    reset_flat: np.ndarray,
    reset_proj: np.ndarray,
    done_indices: np.ndarray,
    infos: Sequence[Mapping[str, Any]],
    flattener: BatchObservationFlattener,
    project_fn: Callable[[Any], np.ndarray],
    is_identity: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Substitute ``terminal_observation`` for completed environments."""
    if done_indices.size == 0:
        return reset_flat, reset_proj

    next_flat = reset_flat.copy()
    next_proj = next_flat if is_identity else reset_proj.copy()
    for idx in done_indices:
        env_i = int(idx)
        term_obs = infos[env_i].get("terminal_observation")
        if term_obs is not None:
            next_flat[env_i] = flattener.flatten_single(term_obs)
            if not is_identity:
                next_proj[env_i] = project_fn(term_obs)
    return next_flat, next_proj


def flush_completed_macros(
    macros: VectorMacroAccumulator,
    done_macro_idx: np.ndarray,
    next_flat_batch: np.ndarray,
    dones_bool: np.ndarray,
    infos: Sequence[Mapping[str, Any]],
    subgoal_space: spaces.Box,
    manager_buffer: HIROReplayBuffer,
) -> None:
    """Batch-write completed macro-transitions into ``HIROReplayBuffer``."""
    valid_idx = done_macro_idx[macros.lengths[done_macro_idx] > 0]
    if valid_idx.size > 0:
        low = subgoal_space.low.astype(np.float32, copy=False)
        high = subgoal_space.high.astype(np.float32, copy=False)
        span = np.maximum(high - low, np.float32(1e-6))
        scaled_goals = (
            np.float32(2.0) * (macros.start_goals[valid_idx] - low) / span
            - np.float32(1.0)
        ).astype(np.float32, copy=False)
        timeouts = np.array(
            [
                float(bool(infos[int(i)].get("TimeLimit.truncated", False)))
                for i in valid_idx
            ],
            dtype=np.float32,
        )
        manager_buffer.add_batch(
            obs=macros.start_obs[valid_idx],
            next_obs=next_flat_batch[valid_idx],
            action=scaled_goals,
            rewards=macros.total_rewards[valid_idx],
            dones=dones_bool[valid_idx].astype(np.float32),
            timeouts=timeouts,
            lengths=macros.lengths[valid_idx],
            micro_obs=macros.micro_obs[valid_idx],
            micro_actions=macros.micro_actions[valid_idx],
            micro_projected_obs=macros.micro_projected_obs[valid_idx],
            final_projected_next=macros.final_projected_next[valid_idx],
        )
    macros.reset_envs(done_macro_idx)


def parse_predict_observations(
    observation: np.ndarray | Mapping[str, np.ndarray],
    observation_space: spaces.Space[Any],
    flattener: BatchObservationFlattener,
    project_fn: Callable[[Any], np.ndarray],
    is_identity: bool,
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Flatten and project single or vectorized observations for ``predict``."""
    if isinstance(observation, Mapping):
        if not isinstance(observation_space, spaces.Dict):
            raise TypeError("Mapping observation requires Dict space.")
        key0 = next(iter(observation_space.spaces.keys()))
        key_space = observation_space.spaces[key0]
        key_obs = np.asarray(observation[key0])
        key_shape = key_space.shape if key_space.shape is not None else ()
        is_batched = key_obs.ndim > len(key_shape)
        n_envs = int(key_obs.shape[0]) if is_batched else 1
        obs_in: np.ndarray | Mapping[str, np.ndarray] = observation
    else:
        obs_arr = np.asarray(observation)
        if observation_space.shape is None:
            raise ValueError("Observation space shape must be defined.")
        is_batched = obs_arr.ndim > len(observation_space.shape)
        n_envs = int(obs_arr.shape[0]) if is_batched else 1
        obs_in = obs_arr

    if is_batched:
        flat = flattener.flatten_batch(obs_in, n_envs)
        proj = (
            flat
            if is_identity
            else np.stack(
                [
                    project_fn(extract_env_observation(obs_in, i))
                    for i in range(n_envs)
                ]
            )
        )
        return flat, proj, True, n_envs
    flat = flattener.flatten_single(obs_in)[None, :]
    proj = flat if is_identity else project_fn(obs_in)[None, :]
    return flat, proj, False, 1


def run_hiro_predict(
    algo: HIRO,
    observation: np.ndarray | Mapping[str, np.ndarray],
    state: tuple[np.ndarray, ...] | None,
    episode_start: np.ndarray | None,
    deterministic: bool,
) -> tuple[np.ndarray, tuple[np.ndarray, ...] | None]:
    """Execute hierarchical inference with Nachum et al. (2018) goal shifts."""
    flat_batch, proj_batch, is_batched, n_envs = parse_predict_observations(
        observation,
        algo.observation_space,
        algo._obs_flattener,
        algo._project_state,
        algo._projection.is_identity,
    )
    goal_dim = int(algo.subgoal_space.shape[0])
    if algo._predict_has_goal.shape[0] != n_envs:
        algo._predict_has_goal = np.zeros(n_envs, dtype=bool)
        algo._predict_goal_steps_arr = np.zeros(n_envs, dtype=np.int32)
        algo._predict_start_goals = np.zeros(
            (n_envs, goal_dim), dtype=np.float32
        )
        algo._predict_start_proj = np.zeros(
            (n_envs, goal_dim), dtype=np.float32
        )

    if episode_start is not None:
        ep_arr = np.asarray(episode_start, dtype=bool).reshape(-1)
        if ep_arr.size == 1 and n_envs > 1:
            ep_arr = np.repeat(ep_arr, n_envs)
        lim = min(n_envs, ep_arr.size)
        algo._predict_has_goal[:lim][ep_arr[:lim]] = False
        algo._predict_goal_steps_arr[:lim][ep_arr[:lim]] = 0

    need_idx = np.flatnonzero(~algo._predict_has_goal)
    if need_idx.size > 0:
        sampled = algo._sample_manager_goals(
            flat_batch[need_idx], deterministic=deterministic, warmup=False
        )
        algo._predict_start_goals[need_idx] = sampled
        algo._predict_start_proj[need_idx] = proj_batch[need_idx]
        algo._predict_has_goal[need_idx] = True
        algo._predict_goal_steps_arr[need_idx] = 0

    goals = algo._predict_start_goals + (algo._predict_start_proj - proj_batch)
    worker_in = np.concatenate([flat_batch, goals], axis=1).astype(
        np.float32, copy=False
    )
    actions, _ = algo._sample_worker_actions_with_scaled(
        worker_in, deterministic=deterministic, warmup=False
    )

    algo._predict_goal_steps_arr += 1
    expired = algo._predict_goal_steps_arr >= algo.subgoal_freq
    algo._predict_has_goal[expired] = False
    algo._predict_goal_steps_arr[expired] = 0
    return (actions[0] if not is_batched else actions), state


def run_hiro_learn_loop(
    algo: HIRO,
    total_timesteps: int,
    callback: BaseCallback,
    log_interval: int,
) -> None:
    """Execute the vectorized two-timescale HIRO rollout and training loop."""
    if algo.env is None or algo._last_obs is None:
        raise RuntimeError("HIRO environment must be initialized before learn.")
    if algo.worker.replay_buffer is None or not isinstance(
        algo.manager.replay_buffer, HIROReplayBuffer
    ):
        raise RuntimeError("HIRO replay buffers are not initialized.")

    wkr_buf = algo.worker.replay_buffer
    mgr_buf = algo.manager.replay_buffer
    n_envs = algo.env.num_envs
    obs_dim = algo._obs_flattener.obs_dim
    steps_since_train = 0
    cached_raw = algo._last_obs
    vec_obs = cast(np.ndarray | Mapping[str, np.ndarray], cached_raw)
    flat_obs = algo._obs_flattener.flatten_batch(vec_obs, n_envs)
    proj_obs = algo._project_batch(vec_obs, flat_obs, n_envs)

    while algo.num_timesteps < total_timesteps:
        if algo._last_obs is not cached_raw:
            cached_raw = algo._last_obs
            vec_obs = cast(np.ndarray | Mapping[str, np.ndarray], cached_raw)
            flat_obs = algo._obs_flattener.flatten_batch(vec_obs, n_envs)
            proj_obs = algo._project_batch(vec_obs, flat_obs, n_envs)

        warmup = algo.num_timesteps < algo.learning_starts
        need_idx = np.flatnonzero(~algo._has_active_goal)
        if need_idx.size > 0:
            new_goals = algo._sample_manager_goals(
                flat_obs[need_idx], deterministic=False, warmup=warmup
            )
            algo._active_goals_arr[need_idx] = new_goals
            algo._has_active_goal[need_idx] = True
            algo._goal_steps_arr[need_idx] = 0
            algo._vec_macros.start_envs(need_idx, flat_obs[need_idx], new_goals)

        algo._worker_obs_buf[:, :obs_dim] = flat_obs
        algo._worker_obs_buf[:, obs_dim:] = algo._active_goals_arr
        env_actions, stored_actions = algo._sample_worker_actions_with_scaled(
            algo._worker_obs_buf, deterministic=False, warmup=warmup
        )

        new_obs, rewards, dones, infos = algo.env.step(env_actions)
        new_vec = cast(np.ndarray | Mapping[str, np.ndarray], new_obs)
        reset_flat = algo._obs_flattener.flatten_batch(new_vec, n_envs)
        reset_proj = algo._project_batch(new_vec, reset_flat, n_envs)

        dones_bool = np.asarray(dones, dtype=bool).reshape(-1)
        done_idx = np.flatnonzero(dones_bool)
        next_flat, next_proj = resolve_transition_next_obs(
            reset_flat,
            reset_proj,
            done_idx,
            infos,
            algo._obs_flattener,
            algo._project_state,
            algo._projection.is_identity,
        )

        next_goals = proj_obs + algo._active_goals_arr - next_proj
        int_rew = -np.sqrt(np.sum(next_goals * next_goals, axis=1))
        algo._worker_next_obs_buf[:, :obs_dim] = next_flat
        algo._worker_next_obs_buf[:, obs_dim:] = next_goals
        wkr_buf.add(
            obs=algo._worker_obs_buf,
            next_obs=algo._worker_next_obs_buf,
            action=stored_actions,
            reward=int_rew,
            done=dones_bool.astype(np.float32),
            infos=infos,
        )

        algo._vec_macros.append_step(
            flat_obs, stored_actions, proj_obs, next_proj, rewards
        )
        algo._goal_steps_arr += 1
        macro_done = dones_bool | (algo._goal_steps_arr >= algo.subgoal_freq)
        cont_mask = ~macro_done
        algo._active_goals_arr[cont_mask] = next_goals[cont_mask]
        if np.any(macro_done):
            done_macro_idx = np.flatnonzero(macro_done)
            flush_completed_macros(
                algo._vec_macros,
                done_macro_idx,
                next_flat,
                dones_bool,
                infos,
                algo.subgoal_space,
                mgr_buf,
            )
            algo._has_active_goal[done_macro_idx] = False
            algo._goal_steps_arr[done_macro_idx] = 0

        for _ in range(int(done_idx.size)):
            algo._episode_num += 1
            if log_interval > 0 and algo._episode_num % log_interval == 0:
                algo.dump_logs()

        algo.num_timesteps += n_envs
        algo._update_info_buffer(infos, dones)
        algo._last_obs = new_obs
        cached_raw = new_obs
        flat_obs, proj_obs = reset_flat, reset_proj

        callback.update_locals(locals())
        if not callback.on_step():
            break

        steps_since_train += 1
        if (
            algo.num_timesteps > algo.learning_starts
            and algo.train_freq > 0
            and steps_since_train >= algo.train_freq
        ):
            steps_since_train = 0
            algo._update_current_progress_remaining(
                algo.num_timesteps, total_timesteps
            )
            eff_steps = (
                algo.gradient_steps
                if algo.gradient_steps >= 0
                else algo.train_freq
            )
            if eff_steps > 0:
                mgr_steps = algo._next_manager_grad_steps(eff_steps)
                algo.train(
                    gradient_steps=eff_steps,
                    batch_size=algo.batch_size,
                    manager_gradient_steps=mgr_steps,
                )
