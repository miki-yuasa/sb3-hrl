"""Contiguous transition caching and chunked episodic pair sampling for ALLO."""

from __future__ import annotations

import numpy as np
import torch as th
from stable_baselines3.common import buffers

_CHUNK_STEPS = 64


def compute_episode_end_slots(
    replay_buffer: buffers.ReplayBuffer,
) -> np.ndarray:
    """Compute per-(slot, env) inclusive episode-ending slot indices."""
    size = replay_buffer.size()
    boundary = np.asarray(replay_buffer.dones[:size] > 0.5, dtype=bool).copy()
    boundary[size - 1, :] = True
    if replay_buffer.full and replay_buffer.pos > 0:
        boundary[replay_buffer.pos - 1, :] = True

    slot_grid = np.arange(size, dtype=np.int64)[:, None]
    idx_grid = np.where(boundary, slot_grid, size - 1)
    return np.minimum.accumulate(idx_grid[::-1], axis=0)[::-1]


class TransitionSampler:
    """Contiguous GPU/CPU transition cache and chunked ALLO batch sampler.

    Attributes:
        lag_values: Truncated geometric lag integers ``1..pair_horizon``.
        lag_probs: Normalized truncated geometric probabilities.
        lag_cdf: Cumulative distribution of ``lag_probs`` for ``searchsorted``.
        th_lag_values: On-device tensor of ``lag_values``.
        th_lag_probs: On-device tensor of ``lag_probs``.
        gpu_obs: Optional GPU view of ``observations`` ``(N, obs_dim)``.
        gpu_next_obs: Optional GPU view of ``next_observations``.
    """

    def __init__(
        self,
        pair_horizon: int,
        gamma_pairs: float,
        obs_dim: int,
        n_envs: int,
        device: th.device,
    ) -> None:
        self._pair_horizon = int(pair_horizon)
        self._obs_dim = int(obs_dim)
        self._n_envs = int(n_envs)
        self._device = device

        self.lag_values = np.arange(1, self._pair_horizon + 1, dtype=np.int64)
        weights = (1.0 - gamma_pairs) * np.power(
            gamma_pairs, self.lag_values - 1
        )
        self.lag_probs = weights / np.sum(weights)
        self.lag_cdf = np.cumsum(self.lag_probs)
        self.lag_cdf[-1] = 1.0

        self.th_lag_values = th.as_tensor(
            self.lag_values, dtype=th.int64, device=device
        )
        self.th_lag_probs = th.as_tensor(
            self.lag_probs, dtype=th.float32, device=device
        )
        self._th_lag_cdf = th.as_tensor(
            self.lag_cdf, dtype=th.float32, device=device
        )

        self.gpu_transitions: th.Tensor | None = None
        self.gpu_obs: th.Tensor | None = None
        self.gpu_next_obs: th.Tensor | None = None
        self._gpu_end_flat_next: th.Tensor | None = None
        self._cpu_end_slots: np.ndarray | None = None
        self._cached_sig: tuple[int, int, bool] | None = None

        self._chunk_indices: th.Tensor | None = None
        self._chunk_cursor: int = _CHUNK_STEPS
        self._chunk_batch_size: int = 0

    def _clear_gpu_cache(self) -> None:
        """Reset all GPU transition buffers and pre-sampled index chunks."""
        self.gpu_transitions = None
        self.gpu_obs = None
        self.gpu_next_obs = None
        self._gpu_end_flat_next = None
        self._chunk_indices = None
        self._chunk_cursor = _CHUNK_STEPS

    def _buffer_sig(
        self, replay_buffer: buffers.ReplayBuffer
    ) -> tuple[int, int, bool]:
        """Return a lightweight mutation signature for ``replay_buffer``."""
        return (
            replay_buffer.size(),
            int(replay_buffer.pos),
            bool(replay_buffer.full),
        )

    def setup_gpu_cache(
        self,
        replay_buffer: buffers.ReplayBuffer,
        verbose: int = 0,
    ) -> None:
        """Cache transitions in one contiguous GPU tensor when VRAM permits."""
        self._clear_gpu_cache()
        self._cpu_end_slots = None
        if not (th.cuda.is_available() and self._device.type == "cuda"):
            return

        size = replay_buffer.size()
        if size <= 0:
            return

        total = size * self._n_envs
        req_bytes = 2 * total * self._obs_dim * 4
        dev_idx = self._device.index if self._device.index is not None else 0
        try:
            free_bytes = th.cuda.mem_get_info(dev_idx)[0]
            if req_bytes >= free_bytes * 0.4:
                return
            transitions = th.empty(
                (2 * total, self._obs_dim),
                dtype=th.float32,
                device=self._device,
            )
            obs_src = th.as_tensor(
                replay_buffer.observations[:size], dtype=th.float32
            ).reshape(total, self._obs_dim)
            next_src = th.as_tensor(
                replay_buffer.next_observations[:size], dtype=th.float32
            ).reshape(total, self._obs_dim)
            transitions[:total].copy_(obs_src)
            transitions[total:].copy_(next_src)

            end_slots = compute_episode_end_slots(replay_buffer)
            env_grid = np.arange(self._n_envs, dtype=np.int64)[None, :]
            end_flat_next = total + (
                end_slots * self._n_envs + env_grid
            ).reshape(-1)

            self.gpu_transitions = transitions
            self.gpu_obs = transitions[:total]
            self.gpu_next_obs = transitions[total:]
            self._gpu_end_flat_next = th.as_tensor(
                end_flat_next, dtype=th.int64, device=self._device
            )
            self._cpu_end_slots = end_slots
            self._cached_sig = self._buffer_sig(replay_buffer)
            if verbose >= 1:
                mb = req_bytes / (1024**2)
                print(
                    f"[ALLO] Replay buffer cached in GPU memory: "
                    f"{mb:.1f} MB ({total} transitions)."
                )
        except (RuntimeError, ValueError):
            self._clear_gpu_cache()

    def _ensure_cpu_end_slots(
        self, replay_buffer: buffers.ReplayBuffer
    ) -> np.ndarray:
        """Return cached CPU episode-end table, rebuilding on buffer change."""
        sig = self._buffer_sig(replay_buffer)
        if self._cpu_end_slots is None or self._cached_sig != sig:
            self._cpu_end_slots = compute_episode_end_slots(replay_buffer)
            self._cached_sig = sig
        return self._cpu_end_slots

    def sample_uniform_np(
        self,
        replay_buffer: buffers.ReplayBuffer,
        batch_size: int,
    ) -> np.ndarray:
        """Sample uncorrelated states on CPU as ``(batch_size, obs_dim)``."""
        size = replay_buffer.size()
        slots = np.random.randint(0, size, size=batch_size)
        envs = np.random.randint(0, self._n_envs, size=batch_size)
        return replay_buffer.observations[slots, envs]

    def sample_discounted_pairs_np(
        self,
        replay_buffer: buffers.ReplayBuffer,
        batch_size: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample episode-clamped discounted state pairs on CPU."""
        size = replay_buffer.size()
        if size < 2:
            raise RuntimeError(
                "Replay buffer does not contain enough transitions."
            )
        end_slots = self._ensure_cpu_end_slots(replay_buffer)
        lag_idx = np.searchsorted(self.lag_cdf, np.random.random(batch_size))
        lags = self.lag_values[lag_idx]

        first_slots = np.random.randint(0, size, size=batch_size)
        envs = np.random.randint(0, self._n_envs, size=batch_size)
        second_slots = np.minimum(
            first_slots + (lags - 1), end_slots[first_slots, envs]
        )
        return (
            replay_buffer.observations[first_slots, envs],
            replay_buffer.next_observations[second_slots, envs],
        )

    def _refill_gpu_chunk(self, batch_size: int, total: int) -> None:
        """Pre-sample ``_CHUNK_STEPS`` batches of flat GPU indices."""
        end_flat_next = self._gpu_end_flat_next
        if end_flat_next is None:
            return
        kb = _CHUNK_STEPS * batch_size
        lag_idx = th.searchsorted(
            self._th_lag_cdf, th.rand((kb,), device=self._device)
        )
        lags = self.th_lag_values[lag_idx].view(_CHUNK_STEPS, batch_size)

        draws = th.randint(
            0, total, (_CHUNK_STEPS, 3 * batch_size), device=self._device
        )
        idx1 = draws[:, :batch_size]
        u_idx = draws[:, batch_size:]
        raw_idx2 = total + idx1 + (lags - 1) * self._n_envs
        idx2 = th.minimum(raw_idx2, end_flat_next[idx1])
        self._chunk_indices = th.cat([idx1, idx2, u_idx], dim=1)
        self._chunk_cursor = 0
        self._chunk_batch_size = batch_size

    def sample_concat_states(
        self,
        replay_buffer: buffers.ReplayBuffer,
        batch_size: int,
        out: th.Tensor | None = None,
    ) -> th.Tensor:
        """Sample concatenated ``[s1; s2; uncorr1; uncorr2]`` on device."""
        slots = replay_buffer.size()
        if slots < max(self._pair_horizon + 1, 2):
            raise RuntimeError(
                "Not enough replay data to run ALLO training step."
            )

        sig = self._buffer_sig(replay_buffer)
        if self.gpu_transitions is not None and self._cached_sig != sig:
            self.setup_gpu_cache(replay_buffer)

        if (
            self.gpu_transitions is not None
            and self._gpu_end_flat_next is not None
        ):
            if (
                self._chunk_indices is None
                or self._chunk_cursor >= _CHUNK_STEPS
                or self._chunk_batch_size != batch_size
            ):
                self._refill_gpu_chunk(batch_size, slots * self._n_envs)
            chunk = self._chunk_indices
            if chunk is not None:
                row_idx = chunk[self._chunk_cursor]
                self._chunk_cursor += 1
                if out is not None:
                    return th.index_select(
                        self.gpu_transitions, 0, row_idx, out=out
                    )
                return self.gpu_transitions.index_select(0, row_idx)

        end_slots = self._ensure_cpu_end_slots(replay_buffer)
        lag_idx = np.searchsorted(self.lag_cdf, np.random.random(batch_size))
        lags = self.lag_values[lag_idx]
        draws = np.random.randint(0, slots, size=(3, batch_size))
        envs = np.random.randint(0, self._n_envs, size=(3, batch_size))
        second_slots = np.minimum(
            draws[0] + (lags - 1), end_slots[draws[0], envs[0]]
        )
        stacked = np.concatenate(
            [
                replay_buffer.observations[draws[0], envs[0]],
                replay_buffer.next_observations[second_slots, envs[0]],
                replay_buffer.observations[draws[1], envs[1]],
                replay_buffer.observations[draws[2], envs[2]],
            ],
            axis=0,
        )
        tensor = th.as_tensor(stacked, dtype=th.float32, device=self._device)
        if out is not None:
            out.copy_(tensor)
            return out
        return tensor
