"""Sub-model setup, space configuration, and logging helpers for HIRO."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch as th
from gymnasium import spaces
from gymnasium.spaces import utils as space_utils
from stable_baselines3 import DQN, TD3
from stable_baselines3.common.utils import safe_mean

from .buffers import HIROReplayBuffer
from .policies import (
    BatchObservationFlattener,
    SubgoalProjectionWrapper,
    build_worker_observation_space,
    compute_multi_discrete_strides,
)
from .rollout import VectorMacroAccumulator, _SpaceOverrideVecEnv
from .training import train_td3_fast

if TYPE_CHECKING:
    from .hiro import HIRO


def configure_hiro_spaces(
    algo: HIRO,
    subgoal_space: spaces.Box | None,
    state_to_goal_proj_fn: Callable[[Any], np.ndarray] | None,
) -> None:
    """Configure action/observation spaces and projection on ``HIRO``."""
    algo._discrete_worker = isinstance(
        algo.action_space, (spaces.Discrete, spaces.MultiDiscrete)
    )
    algo._env_action_space = algo.action_space
    algo._multi_discrete_nvec = None
    if isinstance(algo.action_space, spaces.MultiDiscrete):
        algo._multi_discrete_nvec = algo.action_space.nvec.copy()
        algo._worker_discrete_space = spaces.Discrete(
            int(np.prod(algo._multi_discrete_nvec))
        )
    elif isinstance(algo.action_space, spaces.Discrete):
        algo._worker_discrete_space = algo.action_space
    else:
        algo._worker_discrete_space = None

    algo._projection = SubgoalProjectionWrapper(
        state_to_goal_proj_fn, observation_space=algo.observation_space
    )
    flat_obs = space_utils.flatten_space(algo.observation_space)
    if not isinstance(flat_obs, spaces.Box):
        raise TypeError("HIRO supports observation spaces that flatten to Box.")
    algo._flat_obs_space = flat_obs

    if subgoal_space is None:
        if state_to_goal_proj_fn is not None:
            raise ValueError(
                "subgoal_space must be provided when using a custom "
                "projection function."
            )
        subgoal_space = spaces.Box(
            low=flat_obs.low.astype(np.float32),
            high=flat_obs.high.astype(np.float32),
            dtype=np.float32,
        )
    algo.subgoal_space = subgoal_space
    algo.worker_observation_space = build_worker_observation_space(
        algo.observation_space, algo.subgoal_space
    )
    algo._worker_action_dim = (
        1
        if algo._discrete_worker
        else int(cast(spaces.Box, algo._env_action_space).shape[0])
    )


def init_hiro_runtime_state(algo: HIRO) -> None:
    """Initialize or reconcile runtime buffers across fresh and loaded runs."""
    algo.__dict__.setdefault("manager_gradient_steps", None)
    algo._multi_discrete_strides = (
        compute_multi_discrete_strides(algo._multi_discrete_nvec)
        if algo._multi_discrete_nvec is not None
        else None
    )
    algo._obs_flattener = BatchObservationFlattener(algo.observation_space)
    obs_dim = int(algo._obs_flattener.obs_dim)
    goal_dim = int(algo.subgoal_space.shape[0])

    algo._has_active_goal = np.zeros(algo.n_envs, dtype=bool)
    algo._active_goals_arr = np.zeros((algo.n_envs, goal_dim), dtype=np.float32)
    algo._goal_steps_arr = np.zeros(algo.n_envs, dtype=np.int32)
    algo._vec_macros = VectorMacroAccumulator(
        n_envs=algo.n_envs,
        subgoal_freq=algo.subgoal_freq,
        obs_dim=obs_dim,
        action_dim=algo._worker_action_dim,
        goal_dim=goal_dim,
    )
    algo._worker_obs_buf = np.zeros(
        (algo.n_envs, obs_dim + goal_dim), dtype=np.float32
    )
    algo._worker_next_obs_buf = np.zeros(
        (algo.n_envs, obs_dim + goal_dim), dtype=np.float32
    )
    algo._manager_grad_credit = 0

    algo._predict_has_goal = np.zeros(algo.n_envs, dtype=bool)
    algo._predict_goal_steps_arr = np.zeros(algo.n_envs, dtype=np.int32)
    algo._predict_start_goals = np.zeros(
        (algo.n_envs, goal_dim), dtype=np.float32
    )
    algo._predict_start_proj = np.zeros(
        (algo.n_envs, goal_dim), dtype=np.float32
    )


def build_hiro_submodels(algo: HIRO) -> tuple[TD3, TD3 | DQN]:
    """Instantiate manager ``TD3`` and worker ``TD3``/``DQN`` sub-models."""
    manager_env = _SpaceOverrideVecEnv(
        num_envs=1,
        observation_space=algo._flat_obs_space,
        action_space=algo.subgoal_space,
    )
    worker_act_space: spaces.Space[Any] = (
        cast(spaces.Space[Any], algo._worker_discrete_space)
        if algo._discrete_worker
        else algo._env_action_space
    )
    worker_env = _SpaceOverrideVecEnv(
        num_envs=algo.n_envs,
        observation_space=algo.worker_observation_space,
        action_space=worker_act_space,
    )
    shared_kwarg_by_name: dict[str, Any] = {
        "learning_rate": algo.learning_rate,
        "buffer_size": algo.buffer_size,
        "learning_starts": algo.learning_starts,
        "batch_size": algo.batch_size,
        "tau": algo.tau,
        "gamma": algo.gamma,
        "train_freq": 1,
        "gradient_steps": 1,
        "verbose": algo.verbose,
        "device": algo.device,
        "seed": algo.seed,
    }
    mgr_kwarg_by_name: dict[str, Any] = {
        **shared_kwarg_by_name,
        "replay_buffer_class": HIROReplayBuffer,
        "replay_buffer_kwargs": {
            "subgoal_freq": algo.subgoal_freq,
            "state_to_goal_proj_fn": algo._project_state,
            "worker_action_dim": algo._worker_action_dim,
            "discrete_worker": algo._discrete_worker,
            "correction_candidate_count": algo.correction_candidate_count,
            "correction_noise_scale": algo.correction_noise_scale,
            "correction_action_sigma": algo.correction_action_sigma,
        },
        **algo._manager_kwargs,
    }
    manager = TD3(
        algo._td3_policy,
        manager_env,
        _init_setup_model=True,
        **mgr_kwarg_by_name,
    )
    if algo._discrete_worker:
        wkr_dqn_by_name: dict[str, Any] = {
            **shared_kwarg_by_name,
            "exploration_initial_eps": 0.0,
            "exploration_final_eps": 0.0,
            **algo._worker_kwargs,
        }
        worker: TD3 | DQN = DQN(
            algo._td3_policy,
            worker_env,
            _init_setup_model=True,
            **wkr_dqn_by_name,
        )
    else:
        wkr_td3_by_name: dict[str, Any] = {
            **shared_kwarg_by_name,
            **algo._worker_kwargs,
        }
        worker = TD3(
            algo._td3_policy,
            worker_env,
            _init_setup_model=True,
            **wkr_td3_by_name,
        )
    return manager, worker


def make_worker_fallback_fn(
    worker: TD3 | DQN, discrete_worker: bool
) -> Callable[[np.ndarray], np.ndarray]:
    """Create NumPy fallback callable scoring worker actions or Q-values."""
    if discrete_worker:
        dqn_worker = cast(DQN, worker)
        return lambda obs: _eval_module_np(
            dqn_worker.q_net, obs, dqn_worker.device
        )
    td3_worker = cast(TD3, worker)
    return lambda obs: _eval_module_np(td3_worker.actor, obs, td3_worker.device)


def _eval_module_np(
    module: th.nn.Module, obs: np.ndarray, device: th.device
) -> np.ndarray:
    """Evaluate a PyTorch module on a NumPy float32 batch without gradients."""
    with th.inference_mode():
        obs_t = th.as_tensor(obs, dtype=th.float32, device=device)
        return module(obs_t).cpu().numpy()


def record_hiro_logs(algo: HIRO) -> None:
    """Record and dump rollout and training statistics in SB3 logger format."""
    if algo.ep_info_buffer is None or algo.ep_success_buffer is None:
        return
    elapsed = max(
        (time.time_ns() - algo.start_time) / 1e9, sys.float_info.epsilon
    )
    fps = int((algo.num_timesteps - algo._num_timesteps_at_start) / elapsed)
    algo.logger.record(
        "time/episodes", algo._episode_num, exclude="tensorboard"
    )
    if len(algo.ep_info_buffer) > 0 and len(algo.ep_info_buffer[0]) > 0:
        algo.logger.record(
            "rollout/ep_rew_mean",
            safe_mean([ep["r"] for ep in algo.ep_info_buffer]),
        )
        algo.logger.record(
            "rollout/ep_len_mean",
            safe_mean([ep["l"] for ep in algo.ep_info_buffer]),
        )
    algo.logger.record("time/fps", fps)
    algo.logger.record("time/time_elapsed", int(elapsed), exclude="tensorboard")
    algo.logger.record(
        "time/total_timesteps", algo.num_timesteps, exclude="tensorboard"
    )
    algo.logger.record(
        "train/manager_n_updates",
        algo.manager._n_updates,
        exclude="tensorboard",
    )
    algo.logger.record(
        "train/worker_n_updates",
        algo.worker._n_updates,
        exclude="tensorboard",
    )
    if len(algo.ep_success_buffer) > 0:
        algo.logger.record(
            "rollout/success_rate", safe_mean(algo.ep_success_buffer)
        )
    algo.logger.dump(step=algo.num_timesteps)


def run_hiro_train_step(
    algo: HIRO,
    gradient_steps: int,
    batch_size: int,
    manager_gradient_steps: int | None,
) -> None:
    """Execute one coupled worker and manager gradient update batch."""
    wkr_buf = algo.worker.replay_buffer
    wkr_size = wkr_buf.size() if wkr_buf is not None else 0
    if wkr_size > 0 and gradient_steps > 0:
        algo.worker._current_progress_remaining = (
            algo._current_progress_remaining
        )
        wkr_bs = min(batch_size, wkr_size)
        if isinstance(algo.worker, TD3):
            train_td3_fast(algo.worker, gradient_steps, wkr_bs)
        else:
            algo.worker.train(gradient_steps=gradient_steps, batch_size=wkr_bs)
            algo.worker.policy.set_training_mode(False)

    mgr_steps = (
        gradient_steps
        if manager_gradient_steps is None
        else manager_gradient_steps
    )
    mgr_buf = algo.manager.replay_buffer
    mgr_size = mgr_buf.size() if mgr_buf is not None else 0
    if mgr_size > 0 and mgr_steps > 0:
        algo.manager._current_progress_remaining = (
            algo._current_progress_remaining
        )
        train_td3_fast(algo.manager, mgr_steps, min(batch_size, mgr_size))
