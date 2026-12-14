"""Compiled observation flattening and vectorized random action sampling."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal, NamedTuple, cast

import numpy as np
from gymnasium import spaces
from gymnasium.spaces import utils as space_utils

_FieldKind = Literal["dense", "discrete", "multidiscrete", "generic"]
_EMPTY_INT64 = np.empty((0,), dtype=np.int64)


class _FieldSpec(NamedTuple):
    """Precompiled metadata for encoding one observation field."""

    key: str
    kind: _FieldKind
    col_start: int
    col_end: int
    subspace_ndim: int
    subspace: spaces.Space[Any]
    discrete_start: int
    md_offsets: np.ndarray
    md_start: np.ndarray


def _flat_width(subspace: spaces.Space[Any]) -> int:
    """Compute flattened 1D width of ``subspace``."""
    flat_sub = space_utils.flatten_space(subspace)
    return int(math.prod(flat_sub.shape or ()))


def _make_field_spec(
    key: str,
    subspace: spaces.Space[Any],
    col_start: int,
) -> _FieldSpec:
    """Build a precompiled field encoding specification."""
    shape = subspace.shape
    subspace_ndim = len(shape) if shape is not None else 0

    if isinstance(subspace, (spaces.Box, spaces.MultiBinary)):
        width = _flat_width(subspace)
        return _FieldSpec(
            key=key,
            kind="dense",
            col_start=col_start,
            col_end=col_start + width,
            subspace_ndim=subspace_ndim,
            subspace=subspace,
            discrete_start=0,
            md_offsets=_EMPTY_INT64,
            md_start=_EMPTY_INT64,
        )

    if isinstance(subspace, spaces.Discrete):
        width = int(subspace.n)
        return _FieldSpec(
            key=key,
            kind="discrete",
            col_start=col_start,
            col_end=col_start + width,
            subspace_ndim=0,
            subspace=subspace,
            discrete_start=int(subspace.start),
            md_offsets=_EMPTY_INT64,
            md_start=_EMPTY_INT64,
        )

    if isinstance(subspace, spaces.MultiDiscrete):
        nvec = subspace.nvec.reshape(-1)
        width = int(np.sum(nvec))
        offsets = np.zeros((len(nvec),), dtype=np.int64)
        offsets[1:] = np.cumsum(nvec[:-1])
        md_start = np.asarray(subspace.start, dtype=np.int64).reshape(-1)
        return _FieldSpec(
            key=key,
            kind="multidiscrete",
            col_start=col_start,
            col_end=col_start + width,
            subspace_ndim=subspace_ndim,
            subspace=subspace,
            discrete_start=0,
            md_offsets=offsets,
            md_start=md_start,
        )

    width = _flat_width(subspace)
    return _FieldSpec(
        key=key,
        kind="generic",
        col_start=col_start,
        col_end=col_start + width,
        subspace_ndim=subspace_ndim,
        subspace=subspace,
        discrete_start=0,
        md_offsets=_EMPTY_INT64,
        md_start=_EMPTY_INT64,
    )


def _encode_field_single(
    spec: _FieldSpec,
    value: Any,
    out: np.ndarray,
) -> None:
    """Write one flattened single-environment field into ``out``."""
    s, e = spec.col_start, spec.col_end
    if spec.kind == "dense":
        out[s:e] = np.asarray(value, dtype=np.float32).reshape(e - s)
        return
    if spec.kind == "discrete":
        out[s:e] = 0.0
        idx = int(np.asarray(value).item()) - spec.discrete_start
        out[s + idx] = 1.0
        return
    if spec.kind == "multidiscrete":
        out[s:e] = 0.0
        raw = np.asarray(value, dtype=np.int64).reshape(-1)
        cols = (raw - spec.md_start) + spec.md_offsets + s
        out[cols] = 1.0
        return
    flat = space_utils.flatten(spec.subspace, value)
    out[s:e] = np.asarray(flat, dtype=np.float32).reshape(e - s)


def _encode_field_batch(
    spec: _FieldSpec,
    value: Any,
    batch_size: int,
    out: np.ndarray,
) -> None:
    """Write one flattened batched field into ``out[:batch_size]``."""
    s, e = spec.col_start, spec.col_end
    arr = np.asarray(value)
    if spec.kind == "dense":
        out[:batch_size, s:e] = arr.reshape(batch_size, e - s)
        return
    if spec.kind == "discrete":
        out[:batch_size, s:e] = 0.0
        cols = arr.reshape(batch_size).astype(np.int64) - spec.discrete_start
        out[np.arange(batch_size), s + cols] = 1.0
        return
    if spec.kind == "multidiscrete":
        out[:batch_size, s:e] = 0.0
        raw = arr.reshape(batch_size, -1).astype(np.int64)
        cols = (raw - spec.md_start) + spec.md_offsets + s
        out[np.arange(batch_size)[:, None], cols] = 1.0
        return
    for i in range(batch_size):
        flat = space_utils.flatten(spec.subspace, arr[i])
        out[i, s:e] = np.asarray(flat, dtype=np.float32).reshape(e - s)


class ObservationFlattener:
    """Precompiled single and batched observation encoder for Gymnasium spaces.

    Attributes:
        flat_space: Flattened ``spaces.Box`` representation of the space.
        obs_dim: Total flattened 1D feature dimension.
        obs_ndim: Number of dimensions of a single unbatched observation.
    """

    def __init__(self, observation_space: spaces.Space[Any]) -> None:
        flat_space = space_utils.flatten_space(observation_space)
        if not isinstance(flat_space, spaces.Box):
            raise TypeError(
                "ALLO requires a flattenable Box observation space."
            )
        self.flat_space: spaces.Box = flat_space
        self.obs_dim: int = int(math.prod(flat_space.shape))
        shape = observation_space.shape
        self.obs_ndim: int = len(shape) if shape is not None else 0
        self._is_dict: bool = isinstance(observation_space, spaces.Dict)
        self._is_simple_box: bool = isinstance(observation_space, spaces.Box)

        specs: list[_FieldSpec] = []
        cursor = 0
        if isinstance(observation_space, spaces.Dict):
            for key, sub in observation_space.spaces.items():
                spec = _make_field_spec(key, sub, cursor)
                specs.append(spec)
                cursor = spec.col_end
        else:
            specs.append(_make_field_spec("", observation_space, 0))
        self._specs: tuple[_FieldSpec, ...] = tuple(specs)

    def flatten_single(
        self,
        observation: Any,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Flatten one unbatched observation into ``(obs_dim,)`` float32."""
        if self._is_simple_box and out is None:
            return np.asarray(observation, dtype=np.float32).reshape(
                self.obs_dim
            )
        target = (
            out
            if out is not None
            else np.empty((self.obs_dim,), dtype=np.float32)
        )
        if self._is_dict:
            obs_by_key = cast(Mapping[str, Any], observation)
            for spec in self._specs:
                _encode_field_single(spec, obs_by_key[spec.key], target)
        else:
            _encode_field_single(self._specs[0], observation, target)
        return target

    def flatten_batch(
        self,
        observations: Any,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Flatten single or vectorized observations into ``(B, obs_dim)``."""
        if self._is_dict:
            obs_by_key = cast(Mapping[str, Any], observations)
            first_spec = self._specs[0]
            first_val = np.asarray(obs_by_key[first_spec.key])
            if first_val.ndim <= first_spec.subspace_ndim:
                row = out[0] if out is not None else None
                flat_one = self.flatten_single(obs_by_key, out=row)
                return out[:1] if out is not None else flat_one[None, :]
            batch_size = int(first_val.shape[0])
            target = (
                out[:batch_size]
                if out is not None
                else np.empty((batch_size, self.obs_dim), dtype=np.float32)
            )
            for spec in self._specs:
                _encode_field_batch(
                    spec, obs_by_key[spec.key], batch_size, target
                )
            return target

        arr = np.asarray(observations)
        first_spec = self._specs[0]
        if arr.ndim <= first_spec.subspace_ndim:
            row = out[0] if out is not None else None
            flat_one = self.flatten_single(arr, out=row)
            return out[:1] if out is not None else flat_one[None, :]

        batch_size = int(arr.shape[0])
        if self._is_simple_box and out is None:
            return arr.reshape(batch_size, self.obs_dim).astype(
                np.float32, copy=False
            )
        target = (
            out[:batch_size]
            if out is not None
            else np.empty((batch_size, self.obs_dim), dtype=np.float32)
        )
        _encode_field_batch(first_spec, arr, batch_size, target)
        return target


def sample_random_actions(
    action_space: spaces.Space[Any],
    batch_size: int,
) -> np.ndarray:
    """Sample a batch of random actions using vectorized space RNG calls."""
    rng = action_space.np_random
    if isinstance(action_space, spaces.Discrete):
        dt = action_space.dtype or np.dtype(np.int64)
        samples = rng.integers(
            0, int(action_space.n), size=(batch_size,), dtype=dt
        )
        return samples + dt.type(action_space.start)

    if isinstance(action_space, spaces.MultiDiscrete):
        dt = action_space.dtype or np.dtype(np.int64)
        samples = rng.integers(
            0,
            action_space.nvec,
            size=(batch_size, *action_space.nvec.shape),
            dtype=dt,
        )
        return samples + action_space.start

    if isinstance(action_space, spaces.Box) and action_space.is_bounded("both"):
        dt = action_space.dtype or np.dtype(np.float32)
        raw = rng.uniform(
            low=action_space.low,
            high=action_space.high,
            size=(batch_size, *action_space.shape),
        )
        return raw.astype(dt, copy=False)

    return np.array([action_space.sample() for _ in range(batch_size)])
