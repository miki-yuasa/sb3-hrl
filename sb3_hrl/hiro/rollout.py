"""Rollout macro-transition accumulators and stub VecEnv helpers for HIRO."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv


class _MacroTransitionAccumulator:
    """Single-environment macro-transition state with pre-allocated storage.

    Attributes:
        start_obs: Flattened manager start observation at macro-step start.
        start_goal: Initial subgoal proposed by the manager for this macro-step.
        total_reward: Accumulated extrinsic reward over the macro-transition.
    """

    def __init__(
        self,
        subgoal_freq: int,
        obs_dim: int,
        action_dim: int,
        goal_dim: int,
    ) -> None:
        self._subgoal_freq = subgoal_freq
        self._micro_obs = np.zeros((subgoal_freq, obs_dim), dtype=np.float32)
        self._micro_next_obs = np.zeros(
            (subgoal_freq, obs_dim), dtype=np.float32
        )
        self._micro_actions = np.zeros(
            (subgoal_freq, action_dim), dtype=np.float32
        )
        self._micro_projected_obs = np.zeros(
            (subgoal_freq, goal_dim), dtype=np.float32
        )
        self._micro_projected_next_obs = np.zeros(
            (subgoal_freq, goal_dim), dtype=np.float32
        )
        self.start_obs: np.ndarray | None = None
        self.start_goal: np.ndarray | None = None
        self.total_reward: float = 0.0
        self._length: int = 0

    @property
    def length(self) -> int:
        """Number of micro-steps recorded so far."""
        return self._length

    @property
    def micro_obs(self) -> np.ndarray:
        """Recorded flattened states."""
        return self._micro_obs[: self._length]

    @property
    def micro_next_obs(self) -> np.ndarray:
        """Recorded flattened next-states."""
        return self._micro_next_obs[: self._length]

    @property
    def micro_actions(self) -> np.ndarray:
        """Recorded scaled worker actions."""
        return self._micro_actions[: self._length]

    @property
    def micro_projected_obs(self) -> np.ndarray:
        """Recorded projected states."""
        return self._micro_projected_obs[: self._length]

    @property
    def micro_projected_next_obs(self) -> np.ndarray:
        """Recorded projected next-states."""
        return self._micro_projected_next_obs[: self._length]

    def reset(self) -> None:
        """Reset accumulator state for a new macro-step."""
        self.start_obs = None
        self.start_goal = None
        self.total_reward = 0.0
        self._length = 0

    def append_micro(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: np.ndarray,
        proj_obs: np.ndarray,
        proj_next: np.ndarray,
    ) -> None:
        """Write one micro-step into pre-allocated storage."""
        idx = self._length
        self._micro_obs[idx] = obs
        self._micro_next_obs[idx] = next_obs
        self._micro_actions[idx] = action
        self._micro_projected_obs[idx] = proj_obs
        self._micro_projected_next_obs[idx] = proj_next
        self._length += 1


class VectorMacroAccumulator:
    """Vectorized macro-transition accumulator across parallel environments.

    Attributes:
        start_obs: Start flattened observations of shape ``(n_envs, obs_dim)``.
        start_goals: Initial manager subgoals of shape ``(n_envs, goal_dim)``.
        total_rewards: Accumulated macro rewards of shape ``(n_envs,)``.
        lengths: Recorded micro-step counts of shape ``(n_envs,)``.
        micro_obs: Micro-step flattened states ``(n_envs, c, obs_dim)``.
        micro_actions: Micro-step scaled actions ``(n_envs, c, act_dim)``.
        micro_projected_obs: Projected states ``(n_envs, c, goal_dim)``.
        final_projected_next: Latest projected next ``(n_envs, goal_dim)``.
    """

    def __init__(
        self,
        n_envs: int,
        subgoal_freq: int,
        obs_dim: int,
        action_dim: int,
        goal_dim: int,
    ) -> None:
        self.n_envs = n_envs
        self.subgoal_freq = subgoal_freq
        self.start_obs = np.zeros((n_envs, obs_dim), dtype=np.float32)
        self.start_goals = np.zeros((n_envs, goal_dim), dtype=np.float32)
        self.total_rewards = np.zeros(n_envs, dtype=np.float32)
        self.lengths = np.zeros(n_envs, dtype=np.int32)
        self.micro_obs = np.zeros(
            (n_envs, subgoal_freq, obs_dim), dtype=np.float32
        )
        self.micro_actions = np.zeros(
            (n_envs, subgoal_freq, action_dim), dtype=np.float32
        )
        self.micro_projected_obs = np.zeros(
            (n_envs, subgoal_freq, goal_dim), dtype=np.float32
        )
        self.final_projected_next = np.zeros(
            (n_envs, goal_dim), dtype=np.float32
        )
        self._env_arange = np.arange(n_envs, dtype=np.int64)

    def start_envs(
        self,
        env_indices: np.ndarray,
        start_obs: np.ndarray,
        start_goals: np.ndarray,
    ) -> None:
        """Initialize macro-transition tracking for selected environments."""
        self.start_obs[env_indices] = start_obs
        self.start_goals[env_indices] = start_goals
        self.total_rewards[env_indices] = 0.0
        self.lengths[env_indices] = 0

    def append_step(
        self,
        obs_batch: np.ndarray,
        action_batch: np.ndarray,
        proj_obs_batch: np.ndarray,
        proj_next_batch: np.ndarray,
        rewards: np.ndarray,
    ) -> None:
        """Record one micro-step across all parallel environments."""
        cursors = self.lengths
        self.micro_obs[self._env_arange, cursors] = obs_batch
        self.micro_actions[self._env_arange, cursors] = action_batch
        self.micro_projected_obs[self._env_arange, cursors] = proj_obs_batch
        np.copyto(self.final_projected_next, proj_next_batch)
        self.total_rewards += np.asarray(rewards, dtype=np.float32).reshape(-1)
        self.lengths += 1

    def reset_envs(self, env_indices: np.ndarray) -> None:
        """Reset macro accumulators for finished environments."""
        self.total_rewards[env_indices] = 0.0
        self.lengths[env_indices] = 0


class _SpaceOverrideVecEnv(VecEnv):
    """Stub ``VecEnv`` exposing custom observation and action spaces for SB3."""

    def __init__(
        self,
        num_envs: int,
        observation_space: spaces.Space[Any],
        action_space: spaces.Space[Any],
    ) -> None:
        super().__init__(num_envs, observation_space, action_space)

    def reset(self) -> np.ndarray:
        """Raise ``NotImplementedError`` since stub is never stepped."""
        raise NotImplementedError(
            "_SpaceOverrideVecEnv is a stub and should not be stepped."
        )

    def step_async(self, actions: np.ndarray) -> None:
        """Raise ``NotImplementedError`` since stub is never stepped."""
        del actions
        raise NotImplementedError(
            "_SpaceOverrideVecEnv is a stub and should not be stepped."
        )

    def step_wait(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Raise ``NotImplementedError`` since stub is never stepped."""
        raise NotImplementedError(
            "_SpaceOverrideVecEnv is a stub and should not be stepped."
        )

    def close(self) -> None:
        """Close stub resources (no-op)."""

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        """Return ``None`` placeholder attributes per environment."""
        del attr_name, indices
        return [None] * self.num_envs

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        """Ignore attribute assignment on stub environments."""
        del attr_name, value, indices

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: Any = None,
        **method_kwargs: Any,
    ) -> list[Any]:
        """Return ``None`` placeholders for stub environment method calls."""
        del method_name, method_args, indices, method_kwargs
        return [None] * self.num_envs

    def env_is_wrapped(
        self, wrapper_class: Any, indices: Any = None
    ) -> list[bool]:
        """Report stub environments as unwrapped."""
        del wrapper_class, indices
        return [False] * self.num_envs
