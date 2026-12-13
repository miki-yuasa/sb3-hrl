"""Manager replay buffer with GPU-native HIRO off-policy goal relabeling."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import DQN, TD3
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples

from .relabeling import relabel_goals_numpy, relabel_goals_torch


class HIROReplayBuffer(ReplayBuffer):
    """Replay buffer for HIRO manager transitions with off-policy correction."""

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space[Any],
        action_space: spaces.Space[Any],
        device: th.device | str = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
        *,
        subgoal_freq: int,
        state_to_goal_proj_fn: Callable[[Any], np.ndarray],
        worker_action_dim: int,
        discrete_worker: bool = False,
        correction_candidate_count: int = 10,
        correction_noise_scale: float = 0.5,
        correction_action_sigma: float = 0.2,
    ) -> None:
        super().__init__(
            buffer_size=buffer_size,
            observation_space=observation_space,
            action_space=action_space,
            device=device,
            n_envs=n_envs,
            optimize_memory_usage=optimize_memory_usage,
            handle_timeout_termination=handle_timeout_termination,
        )
        if not isinstance(action_space, spaces.Box):
            raise TypeError(
                "HIROReplayBuffer requires Box action space for subgoals."
            )
        self._subgoal_action_space = action_space
        self.subgoal_freq = subgoal_freq
        self.state_to_goal_proj_fn = state_to_goal_proj_fn
        self.worker_action_dim = worker_action_dim
        self._discrete_worker = discrete_worker
        self.correction_candidate_count = correction_candidate_count
        self.correction_noise_scale = correction_noise_scale
        self.correction_action_sigma = correction_action_sigma

        obs_dim = int(self.obs_shape[0])
        goal_dim = int(self._subgoal_action_space.shape[0])
        self.micro_obs = np.zeros(
            (self.buffer_size, self.n_envs, subgoal_freq, obs_dim),
            dtype=np.float32,
        )
        self.micro_actions = np.zeros(
            (self.buffer_size, self.n_envs, subgoal_freq, worker_action_dim),
            dtype=np.float32,
        )
        self.micro_goal_shifts = np.zeros(
            (self.buffer_size, self.n_envs, subgoal_freq, goal_dim),
            dtype=np.float32,
        )
        self.micro_delta_goals = np.zeros(
            (self.buffer_size, self.n_envs, goal_dim),
            dtype=np.float32,
        )
        self.micro_lengths = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.int32
        )

        self._low_level_action_fn: Callable[[np.ndarray], np.ndarray] | None = (
            None
        )
        self._worker_ref: tuple[TD3 | DQN, int] | None = None
        low_t = th.as_tensor(
            action_space.low, dtype=th.float32, device=self.device
        )
        high_t = th.as_tensor(
            action_space.high, dtype=th.float32, device=self.device
        )
        self._bounds_t = (low_t, high_t, th.clamp(high_t - low_t, min=1e-6))

    def set_low_level_action_fn(
        self, action_fn: Callable[[np.ndarray], np.ndarray]
    ) -> None:
        """Set custom NumPy callable used to score action likelihoods."""
        self._low_level_action_fn = action_fn
        self._worker_ref = None

    def set_worker_module(
        self,
        worker: TD3 | DQN,
        obs_dim: int,
        fallback_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        """Bind worker PyTorch network for on-device goal relabeling."""
        self._worker_ref = (worker, obs_dim)
        self._low_level_action_fn = fallback_fn

    def add(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> None:
        """Add one manager macro-transition and attached micro-trajectory."""
        micro_obs = np.asarray(kwargs["micro_observations"], dtype=np.float32)
        micro_act = np.asarray(kwargs["micro_actions"], dtype=np.float32)
        proj_obs = np.asarray(
            kwargs["micro_projected_observations"], dtype=np.float32
        )
        proj_next = np.asarray(
            kwargs["micro_projected_next_observations"], dtype=np.float32
        )

        length = int(micro_obs.shape[0])
        if length == 0 or length > self.subgoal_freq:
            raise ValueError(
                "micro_observations length must be in [1, subgoal_freq]."
            )

        pos = self.pos
        self.micro_lengths[pos] = length
        self.micro_obs[pos, 0, :length] = micro_obs
        self.micro_actions[pos, 0, :length] = micro_act
        self.micro_delta_goals[pos, 0] = proj_next[length - 1] - proj_obs[0]
        self.micro_goal_shifts[pos, 0, 0] = 0.0
        if length > 1:
            np.cumsum(
                proj_obs[: length - 1] - proj_next[: length - 1],
                axis=0,
                out=self.micro_goal_shifts[pos, 0, 1:length],
            )

        super().add(
            obs=obs,
            next_obs=next_obs,
            action=action,
            reward=reward,
            done=done,
            infos=cast(list[dict[str, Any]], infos),
        )

    def add_batch(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        timeouts: np.ndarray,
        lengths: np.ndarray,
        micro_obs: np.ndarray,
        micro_actions: np.ndarray,
        micro_projected_obs: np.ndarray,
        final_projected_next: np.ndarray,
    ) -> None:
        """Insert a batch of macro-transitions into the ring buffer."""
        count = int(obs.shape[0])
        if count == 0:
            return
        indices = (np.arange(count, dtype=np.int64) + self.pos) % (
            self.buffer_size
        )
        self.observations[indices, 0] = obs
        if self.optimize_memory_usage:
            next_indices = (indices + 1) % self.buffer_size
            self.observations[next_indices, 0] = next_obs
        else:
            self.next_observations[indices, 0] = next_obs
        self.actions[indices, 0] = action
        self.rewards[indices, 0] = rewards
        self.dones[indices, 0] = dones
        if self.handle_timeout_termination:
            self.timeouts[indices, 0] = timeouts

        self.micro_lengths[indices, 0] = lengths
        self.micro_obs[indices, 0] = micro_obs
        self.micro_actions[indices, 0] = micro_actions
        self.micro_delta_goals[indices, 0] = (
            final_projected_next - micro_projected_obs[:, 0]
        )
        self.micro_goal_shifts[indices, 0] = (
            micro_projected_obs[:, 0:1, :] - micro_projected_obs
        )

        new_pos = self.pos + count
        if new_pos >= self.buffer_size:
            self.full = True
        self.pos = new_pos % self.buffer_size

    def _get_samples(
        self, batch_inds: np.ndarray, env: Any = None
    ) -> ReplayBufferSamples:
        """Sample manager transitions and apply HIRO off-policy correction."""
        env_indices = np.random.randint(
            0, high=self.n_envs, size=(len(batch_inds),)
        )
        if self.optimize_memory_usage:
            raw_next = self.observations[
                (batch_inds + 1) % self.buffer_size, env_indices, :
            ]
        else:
            raw_next = self.next_observations[batch_inds, env_indices, :]

        obs = self._normalize_obs(
            self.observations[batch_inds, env_indices, :], env
        )
        next_obs = self._normalize_obs(raw_next, env)
        raw_actions = self.actions[batch_inds, env_indices, :]
        rewards = self._normalize_reward(
            self.rewards[batch_inds, env_indices].reshape(-1, 1), env
        )
        dones = (
            self.dones[batch_inds, env_indices]
            * (1 - self.timeouts[batch_inds, env_indices])
        ).reshape(-1, 1)

        if self._worker_ref is not None:
            actions_t = self._relabel_goals_torch(
                batch_inds, env_indices, raw_actions
            )
        elif self._low_level_action_fn is not None:
            actions_t = self.to_torch(
                self._relabel_goals(batch_inds, env_indices, raw_actions)
            )
        else:
            actions_t = self.to_torch(raw_actions.copy())

        return ReplayBufferSamples(
            observations=self.to_torch(cast(np.ndarray, obs)),
            actions=actions_t,
            next_observations=self.to_torch(cast(np.ndarray, next_obs)),
            dones=self.to_torch(dones),
            rewards=self.to_torch(rewards),
        )

    def _relabel_goals_torch(
        self,
        batch_inds: np.ndarray,
        env_indices: np.ndarray,
        current_actions: np.ndarray,
    ) -> th.Tensor:
        """Relabel sampled manager subgoals on device in strict FP32."""
        if self._worker_ref is None:
            raise RuntimeError("Worker module is not bound for torch relabel.")
        worker, obs_dim = self._worker_ref
        return relabel_goals_torch(
            micro_obs=self.micro_obs,
            micro_shifts=self.micro_goal_shifts,
            micro_deltas=self.micro_delta_goals,
            micro_actions=self.micro_actions,
            micro_lengths=self.micro_lengths,
            batch_inds=batch_inds,
            env_indices=env_indices,
            current_actions=current_actions,
            worker=worker,
            obs_dim=obs_dim,
            device=self.device,
            bounds=self._bounds_t,
            subgoal_freq=self.subgoal_freq,
            discrete_worker=self._discrete_worker,
            candidate_count=self.correction_candidate_count,
            noise_scale=self.correction_noise_scale,
            action_sigma=self.correction_action_sigma,
        )

    def _relabel_goals(
        self,
        batch_inds: np.ndarray,
        env_indices: np.ndarray,
        current_actions: np.ndarray,
    ) -> np.ndarray:
        """Relabel sampled manager subgoals and return a NumPy array."""
        if self._worker_ref is not None:
            return (
                self._relabel_goals_torch(
                    batch_inds, env_indices, current_actions
                )
                .cpu()
                .numpy()
            )
        if self._low_level_action_fn is None:
            return current_actions.copy()
        return relabel_goals_numpy(
            states=self.micro_obs[batch_inds, env_indices],
            shifts=self.micro_goal_shifts[batch_inds, env_indices],
            delta_goals=self.micro_delta_goals[batch_inds, env_indices],
            actual_actions=self.micro_actions[batch_inds, env_indices],
            lengths=self.micro_lengths[batch_inds, env_indices],
            current_actions=current_actions,
            subgoal_space=self._subgoal_action_space,
            action_fn=self._low_level_action_fn,
            discrete_worker=self._discrete_worker,
            candidate_count=self.correction_candidate_count,
            noise_scale=self.correction_noise_scale,
            action_sigma=self.correction_action_sigma,
        )
