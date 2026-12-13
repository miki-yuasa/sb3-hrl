"""Policy-side observation, projection, and action space utilities for HIRO."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
from gymnasium import spaces
from gymnasium.spaces import utils as space_utils


class SubgoalProjectionWrapper:
    """Callable wrapper for projecting environment states into subgoal space."""

    def __init__(
        self,
        projection_fn: Callable[[Any], np.ndarray] | None = None,
        observation_space: spaces.Space[Any] | None = None,
    ) -> None:
        self._projection_fn = projection_fn
        self._observation_space = observation_space

    @property
    def is_identity(self) -> bool:
        """Whether this projection is the identity mapping."""
        return self._projection_fn is None

    def __call__(
        self, observation: np.ndarray | Mapping[str, np.ndarray]
    ) -> np.ndarray:
        """Project a single environment observation into subgoal coordinates.

        Args:
            observation: Environment observation in its original format.

        Returns:
            Projected 1D subgoal vector with ``dtype=float32``.

        Raises:
            ValueError: If identity projection lacks an observation space for
                dict observations, or if the custom projection is not 1D.
        """
        if self._projection_fn is None:
            if self._observation_space is not None:
                return flatten_observation(self._observation_space, observation)
            if isinstance(observation, Mapping):
                raise ValueError(
                    "Identity projection for dict observations requires "
                    "observation_space."
                )
            return np.asarray(observation, dtype=np.float32).reshape(-1)

        projected = np.asarray(
            self._projection_fn(observation), dtype=np.float32
        )
        if projected.ndim != 1:
            raise ValueError(
                "Projection function must return a 1D subgoal vector."
            )
        return projected


def extract_env_observation(
    vec_obs: np.ndarray | Mapping[str, np.ndarray],
    env_idx: int = 0,
) -> np.ndarray | dict[str, np.ndarray]:
    """Extract a single-environment observation from vectorized output.

    Args:
        vec_obs: Vectorized array or dictionary of arrays from a ``VecEnv``.
        env_idx: Environment index to extract.

    Returns:
        Observation for ``env_idx`` in single-environment format.
    """
    if isinstance(vec_obs, Mapping):
        return {key: value[env_idx] for key, value in vec_obs.items()}
    return vec_obs[env_idx]


def flatten_observation(
    observation_space: spaces.Space[Any],
    observation: np.ndarray | Mapping[str, np.ndarray],
) -> np.ndarray:
    """Flatten a single observation according to a Gymnasium space.

    Args:
        observation_space: Original environment observation space.
        observation: Single-environment observation to flatten.

    Returns:
        Flattened 1D ``float32`` observation vector.
    """
    if isinstance(observation_space, spaces.Box):
        return np.asarray(observation, dtype=np.float32).ravel()
    flat = space_utils.flatten(observation_space, observation)
    return np.asarray(flat, dtype=np.float32)


class BatchObservationFlattener:
    """Compiled batch observation flattener for Box and Dict spaces."""

    def __init__(self, observation_space: spaces.Space[Any]) -> None:
        flat_space = space_utils.flatten_space(observation_space)
        if not isinstance(flat_space, spaces.Box):
            raise TypeError(
                "HIRO supports observation spaces that flatten to Box."
            )
        self._observation_space = observation_space
        self.obs_dim = int(flat_space.shape[0])
        self._is_box = isinstance(observation_space, spaces.Box)
        self._key_slices: tuple[tuple[str, int, int], ...] | None = None

        if isinstance(observation_space, spaces.Dict) and all(
            isinstance(sub, spaces.Box)
            for sub in observation_space.spaces.values()
        ):
            slices: list[tuple[str, int, int]] = []
            cursor = 0
            for key, sub in observation_space.spaces.items():
                box_sub = cast(spaces.Box, sub)
                width = int(np.prod(box_sub.shape))
                slices.append((key, cursor, cursor + width))
                cursor += width
            self._key_slices = tuple(slices)

    def flatten_single(
        self, observation: np.ndarray | Mapping[str, np.ndarray]
    ) -> np.ndarray:
        """Flatten a single-environment observation without singledispatch.

        Args:
            observation: Single-environment observation.

        Returns:
            Flattened 1D ``float32`` array of shape ``(obs_dim,)``.
        """
        if self._is_box:
            return np.asarray(observation, dtype=np.float32).reshape(
                self.obs_dim
            )
        if self._key_slices is not None:
            obs_by_key = cast(Mapping[str, np.ndarray], observation)
            out = np.empty(self.obs_dim, dtype=np.float32)
            for key, start, end in self._key_slices:
                out[start:end] = np.asarray(
                    obs_by_key[key], dtype=np.float32
                ).reshape(end - start)
            return out
        return flatten_observation(self._observation_space, observation)

    def flatten_batch(
        self,
        vec_obs: np.ndarray | Mapping[str, np.ndarray],
        n_envs: int,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Flatten vectorized observations into ``(n_envs, obs_dim)``.

        Args:
            vec_obs: Vectorized observation batch.
            n_envs: Batch dimension size.
            out: Optional pre-allocated ``(n_envs, obs_dim)`` buffer.

        Returns:
            Flattened 2D ``float32`` array of shape ``(n_envs, obs_dim)``.
        """
        if self._is_box:
            arr = np.asarray(vec_obs, dtype=np.float32).reshape(
                n_envs, self.obs_dim
            )
            if out is not None:
                np.copyto(out, arr)
                return out
            return arr

        target = (
            out
            if out is not None
            else np.empty((n_envs, self.obs_dim), dtype=np.float32)
        )
        if self._key_slices is not None:
            obs_by_key = cast(Mapping[str, np.ndarray], vec_obs)
            for key, start, end in self._key_slices:
                target[:, start:end] = np.asarray(
                    obs_by_key[key], dtype=np.float32
                ).reshape(n_envs, end - start)
            return target

        for env_idx in range(n_envs):
            target[env_idx] = flatten_observation(
                self._observation_space,
                extract_env_observation(vec_obs, env_idx),
            )
        return target


def build_worker_observation_space(
    observation_space: spaces.Space[Any], subgoal_space: spaces.Box
) -> spaces.Box:
    """Construct the concatenated low-level worker observation space.

    Args:
        observation_space: Environment observation space.
        subgoal_space: Subgoal action space used by the manager policy.

    Returns:
        Concatenated ``Box`` space ``[flatten(obs), goal]``.

    Raises:
        TypeError: If ``observation_space`` does not flatten to ``spaces.Box``.
    """
    flat_obs_space = space_utils.flatten_space(observation_space)
    if not isinstance(flat_obs_space, spaces.Box):
        raise TypeError(
            "HIRO worker currently requires flattenable Box observations."
        )

    low = np.concatenate(
        [
            flat_obs_space.low.astype(np.float32),
            subgoal_space.low.astype(np.float32),
        ],
        axis=0,
    )
    high = np.concatenate(
        [
            flat_obs_space.high.astype(np.float32),
            subgoal_space.high.astype(np.float32),
        ],
        axis=0,
    )
    return spaces.Box(low=low, high=high, dtype=np.float32)


def make_worker_observation(
    flat_observation: np.ndarray, subgoal: np.ndarray
) -> np.ndarray:
    """Concatenate flattened state and subgoal into a 1D worker observation.

    Args:
        flat_observation: Flattened environment observation.
        subgoal: Current manager subgoal.

    Returns:
        Concatenated ``float32`` worker observation vector.
    """
    return np.concatenate([flat_observation, subgoal], axis=0).astype(
        np.float32, copy=False
    )


def compute_multi_discrete_strides(nvec: np.ndarray) -> np.ndarray:
    """Compute big-endian mixed-radix strides for ``MultiDiscrete`` encoding.

    Args:
        nvec: ``MultiDiscrete.nvec`` cardinalities.

    Returns:
        1D ``int64`` array of positional radix multipliers.
    """
    n_dims = len(nvec)
    strides = np.ones(n_dims, dtype=np.int64)
    if n_dims > 1:
        strides[:-1] = np.cumprod(nvec[:0:-1], dtype=np.int64)[::-1]
    return strides


def decode_multi_discrete_batch(
    flat_indices: np.ndarray, nvec: np.ndarray, strides: np.ndarray
) -> np.ndarray:
    """Decode a 1D batch of flat integer indices into ``MultiDiscrete`` actions.

    Args:
        flat_indices: 1D array of flat action indices.
        nvec: ``MultiDiscrete.nvec`` cardinalities.
        strides: Positional radix multipliers from
            ``compute_multi_discrete_strides``.

    Returns:
        2D ``int64`` array of shape ``(batch_size, n_dims)``.
    """
    flat_col = np.asarray(flat_indices, dtype=np.int64).reshape(-1, 1)
    return (flat_col // strides[None, :]) % np.asarray(nvec, dtype=np.int64)[
        None, :
    ]
