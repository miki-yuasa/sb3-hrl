"""HIRO algorithm implementation built on Stable-Baselines3 primitives."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import DQN, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback

from .buffers import HIROReplayBuffer
from .execution import run_hiro_learn_loop, run_hiro_predict
from .policies import (
    BatchObservationFlattener,
    SubgoalProjectionWrapper,
    extract_env_observation,
)
from .rollout import VectorMacroAccumulator, _MacroTransitionAccumulator
from .setup import (
    build_hiro_submodels,
    configure_hiro_spaces,
    init_hiro_runtime_state,
    make_worker_fallback_fn,
    record_hiro_logs,
    run_hiro_train_step,
)
from .training import sample_td3_actions, sample_worker_actions

__all__ = ["HIRO", "HIROReplayBuffer", "_MacroTransitionAccumulator"]


class HIRO(BaseAlgorithm):
    """Hierarchical Reinforcement Learning with Off-policy correction (HIRO)."""

    policy_aliases = TD3.policy_aliases

    def __init__(
        self,
        policy: str | type[BasePolicy],
        env: GymEnv | str,
        learning_rate: float = 1e-3,
        buffer_size: int = 1_000_000,
        learning_starts: int = 1_000,
        batch_size: int = 256,
        tau: float = 0.005,
        gamma: float = 0.99,
        train_freq: int = 1,
        gradient_steps: int = 1,
        subgoal_freq: int = 10,
        subgoal_space: spaces.Box | None = None,
        state_to_goal_proj_fn: Callable[[Any], np.ndarray] | None = None,
        manager_exploration_noise: float = 0.1,
        worker_exploration_noise: float = 0.1,
        correction_candidate_count: int = 10,
        correction_noise_scale: float = 0.5,
        correction_action_sigma: float = 0.2,
        manager_kwargs: Mapping[str, Any] | None = None,
        worker_kwargs: Mapping[str, Any] | None = None,
        stats_window_size: int = 100,
        tensorboard_log: str | None = None,
        verbose: int = 0,
        device: th.device | str = "auto",
        seed: int | None = None,
        _init_setup_model: bool = True,
        manager_gradient_steps: int | None = None,
    ) -> None:
        # Dict spaces require MultiInputPolicy for BaseAlgorithm validation.
        use_multi = (
            isinstance(policy, str)
            and env is not None
            and not isinstance(env, str)
            and isinstance(env.observation_space, spaces.Dict)
        )
        super().__init__(
            policy="MultiInputPolicy" if use_multi else policy,
            env=env,
            learning_rate=learning_rate,
            policy_kwargs=None,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            support_multi_env=True,
            monitor_wrapper=True,
            seed=seed,
            use_sde=False,
            sde_sample_freq=-1,
            supported_action_spaces=(
                spaces.Box,
                spaces.Discrete,
                spaces.MultiDiscrete,
            ),
        )
        if not _init_setup_model:
            return

        self.buffer_size = buffer_size
        self.learning_starts = learning_starts
        self.batch_size = batch_size
        self.tau = tau
        self.gamma = gamma
        self.train_freq = train_freq
        self.gradient_steps = gradient_steps
        self.manager_gradient_steps = manager_gradient_steps
        self.subgoal_freq = subgoal_freq
        self.manager_exploration_noise = manager_exploration_noise
        self.worker_exploration_noise = worker_exploration_noise
        self._manager_kwargs = dict(manager_kwargs) if manager_kwargs else {}
        self._worker_kwargs = dict(worker_kwargs) if worker_kwargs else {}
        self._td3_policy = "MlpPolicy"
        self.correction_candidate_count = correction_candidate_count
        self.correction_noise_scale = correction_noise_scale
        self.correction_action_sigma = correction_action_sigma

        self._discrete_worker: bool
        self._env_action_space: spaces.Space[Any]
        self._multi_discrete_nvec: np.ndarray | None = None
        self._worker_discrete_space: spaces.Discrete | None = None
        self._projection: SubgoalProjectionWrapper
        self._flat_obs_space: spaces.Box
        self.subgoal_space: spaces.Box
        self.worker_observation_space: spaces.Box
        self._worker_action_dim: int
        self.manager: TD3
        self.worker: TD3 | DQN
        self._obs_flattener: BatchObservationFlattener
        self._vec_macros: VectorMacroAccumulator
        self._multi_discrete_strides: np.ndarray | None = None
        self._has_active_goal: np.ndarray
        self._active_goals_arr: np.ndarray
        self._goal_steps_arr: np.ndarray
        self._worker_obs_buf: np.ndarray
        self._worker_next_obs_buf: np.ndarray
        self._manager_grad_credit: int = 0
        self._predict_has_goal: np.ndarray
        self._predict_goal_steps_arr: np.ndarray
        self._predict_start_goals: np.ndarray
        self._predict_start_proj: np.ndarray

        configure_hiro_spaces(self, subgoal_space, state_to_goal_proj_fn)
        self._setup_model()

    def _setup_model(self) -> None:
        """Initialize manager and worker agents, buffers, and runtime state."""
        init_hiro_runtime_state(self)
        self.manager, self.worker = build_hiro_submodels(self)
        if not isinstance(self.manager.replay_buffer, HIROReplayBuffer):
            raise TypeError("HIRO manager requires HIROReplayBuffer.")
        self.manager.replay_buffer.set_worker_module(
            self.worker,
            obs_dim=self._obs_flattener.obs_dim,
            fallback_fn=make_worker_fallback_fn(
                self.worker, self._discrete_worker
            ),
        )
        self.manager.policy.set_training_mode(False)
        self.worker.policy.set_training_mode(False)
        self.policy = self.manager.policy

    def _project_state(
        self, observation: np.ndarray | Mapping[str, np.ndarray]
    ) -> np.ndarray:
        """Project a single observation into subgoal coordinates."""
        projected = self._projection(observation)
        if projected.shape != self.subgoal_space.shape:
            raise ValueError(
                f"Projected goal shape {projected.shape} does not match "
                f"subgoal space {self.subgoal_space.shape}."
            )
        return projected

    def _project_batch(
        self,
        vec_obs: np.ndarray | Mapping[str, np.ndarray],
        flat_obs_batch: np.ndarray,
        n_envs: int,
    ) -> np.ndarray:
        """Project a batch of vectorized observations into subgoal space."""
        if self._projection.is_identity:
            return flat_obs_batch
        return np.stack(
            [
                self._project_state(extract_env_observation(vec_obs, i))
                for i in range(n_envs)
            ]
        )

    def _sample_manager_goals(
        self,
        flat_obs: np.ndarray,
        deterministic: bool = False,
        *,
        warmup: bool = False,
    ) -> np.ndarray:
        """Sample manager subgoals for a 2D batch of flattened observations."""
        goals, _ = sample_td3_actions(
            self.manager,
            flat_obs,
            self.subgoal_space,
            deterministic=deterministic,
            exploration_noise=self.manager_exploration_noise,
            warmup=warmup,
        )
        return goals

    def _sample_worker_actions_with_scaled(
        self,
        worker_obs: np.ndarray,
        deterministic: bool = False,
        *,
        warmup: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample worker environment actions and buffer-scaled actions."""
        return sample_worker_actions(
            self.worker,
            worker_obs,
            discrete_worker=self._discrete_worker,
            env_action_space=self._env_action_space,
            worker_discrete_space=self._worker_discrete_space,
            deterministic=deterministic,
            exploration_noise=self.worker_exploration_noise,
            warmup=warmup,
            multi_discrete_nvec=self._multi_discrete_nvec,
            multi_discrete_strides=self._multi_discrete_strides,
        )

    def train(
        self,
        gradient_steps: int,
        batch_size: int,
        *,
        manager_gradient_steps: int | None = None,
    ) -> None:
        """Update worker and manager components."""
        run_hiro_train_step(
            self, gradient_steps, batch_size, manager_gradient_steps
        )

    def dump_logs(self) -> None:
        """Write rollout and training metrics in Stable-Baselines3 format."""
        record_hiro_logs(self)

    def _next_manager_grad_steps(self, worker_grad_steps: int) -> int:
        """Compute paper-faithful 1/c manager updates via credit carry."""
        if self.manager_gradient_steps is not None:
            return self.manager_gradient_steps
        self._manager_grad_credit += worker_grad_steps
        mgr_steps = self._manager_grad_credit // self.subgoal_freq
        self._manager_grad_credit %= self.subgoal_freq
        return mgr_steps

    def learn(
        self,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 4,
        tb_log_name: str = "HIRO",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> HIRO:
        """Train the HIRO two-level hierarchy."""
        total_timesteps, callback = self._setup_learn(
            total_timesteps=total_timesteps,
            callback=callback,
            reset_num_timesteps=reset_num_timesteps,
            tb_log_name=tb_log_name,
            progress_bar=progress_bar,
        )
        if reset_num_timesteps:
            self._has_active_goal[:] = False
            self._goal_steps_arr[:] = 0
            self._vec_macros.reset_envs(np.arange(self.n_envs, dtype=np.int64))
            self._manager_grad_credit = 0

        self.manager.set_logger(self.logger)
        self.worker.set_logger(self.logger)
        callback.on_training_start(locals(), globals())
        run_hiro_learn_loop(self, total_timesteps, callback, log_interval)
        callback.on_training_end()
        return self

    def predict(
        self,
        observation: np.ndarray | Mapping[str, np.ndarray],
        state: tuple[np.ndarray, ...] | None = None,
        episode_start: np.ndarray | None = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...] | None]:
        """Predict low-level environment actions with HIRO goal transitions."""
        return run_hiro_predict(
            self, observation, state, episode_start, deterministic
        )

    def _excluded_save_params(self) -> list[str]:
        """Exclude nested models and recreated runtime scratch buffers."""
        return [
            *super()._excluded_save_params(),
            "manager",
            "worker",
            "_obs_flattener",
            "_vec_macros",
            "_worker_obs_buf",
            "_worker_next_obs_buf",
        ]

    def _get_torch_save_params(self) -> tuple[list[str], list[str]]:
        """Register nested model state dicts for Stable-Baselines3 save/load."""
        state_dicts = [
            "manager.policy",
            "manager.actor.optimizer",
            "manager.critic.optimizer",
            "worker.policy",
        ]
        if self._discrete_worker:
            state_dicts.append("worker.policy.optimizer")
        else:
            state_dicts.extend(
                ["worker.actor.optimizer", "worker.critic.optimizer"]
            )
        return state_dicts, []
