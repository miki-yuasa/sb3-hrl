"""Augmented Lagrangian Laplacian Objective (ALLO) representation learner."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common import base_class, buffers, policies, type_aliases

from .collection import execute_allo_collection, setup_allo_components
from .engine import AlloStepEngine
from .execution import execute_allo_learn, init_allo_callback
from .flattener import ObservationFlattener, sample_random_actions
from .sampling import TransitionSampler

_ObsInput = np.ndarray | Mapping[str, np.ndarray]


class _LaplacianFeatureNet(th.nn.Module):
    """MLP feature extractor mapping flattened observations to modes."""

    def __init__(
        self,
        input_dim: int,
        feature_dim: int,
        hidden_dims: tuple[int, ...] = (256, 256),
    ) -> None:
        super().__init__()
        layers: list[th.nn.Module] = []
        prev = input_dim
        for hidden_dim in hidden_dims:
            layers.extend((th.nn.Linear(prev, hidden_dim), th.nn.ReLU()))
            prev = hidden_dim
        layers.append(th.nn.Linear(prev, feature_dim))
        self.model = th.nn.Sequential(*layers)

    def forward(self, observations: th.Tensor) -> th.Tensor:
        """Compute Laplacian feature vectors of shape ``(B, feature_dim)``."""
        return self.model(observations)


class _ALLOPolicy(policies.BasePolicy):
    """Lightweight random policy satisfying SB3's BaseAlgorithm API."""

    def _predict(
        self,
        observation: th.Tensor | dict[str, th.Tensor],
        deterministic: bool = False,
    ) -> th.Tensor:
        del deterministic
        first = (
            next(iter(observation.values()))
            if isinstance(observation, dict)
            else observation
        )
        actions = sample_random_actions(self.action_space, int(first.shape[0]))
        return th.as_tensor(actions, device=self.device)


class ALLO(base_class.BaseAlgorithm):
    """Offline ALLO pretrainer for Laplacian representation learning."""

    def __init__(
        self,
        env: type_aliases.GymEnv | str,
        representation_dim: int = 1,
        learning_rate: float = 3e-4,
        buffer_size: int = 100_000,
        batch_size: int = 256,
        gradient_steps: int = 1,
        gamma_pairs: float = 0.95,
        pair_horizon: int = 20,
        lr_duals: float = 5e-3,
        dual_momentum: float = 0.9,
        dual_min: float = 0.0,
        dual_max: float = 100.0,
        lr_barrier_coeff: float = 1e-3,
        barrier_init: float = 1.0,
        barrier_min: float = 1.0,
        barrier_max: float = 100.0,
        use_barrier_for_duals: bool = True,
        grad_clip_norm: float = 10.0,
        hidden_dims: tuple[int, ...] = (256, 256),
        auto_collect_if_needed: bool = True,
        stats_window_size: int = 100,
        tensorboard_log: str | None = None,
        verbose: int = 0,
        device: str | th.device = "auto",
        seed: int | None = None,
        policy: type[policies.BasePolicy] | policies.BasePolicy | None = None,
        _init_setup_model: bool = True,
        use_cuda_graph: bool = True,
    ) -> None:
        del policy
        super().__init__(
            policy=_ALLOPolicy,
            env=env,
            learning_rate=learning_rate,
            verbose=verbose,
            device=device,
            seed=seed,
            support_multi_env=True,
            monitor_wrapper=True,
            supported_action_spaces=(
                spaces.Box,
                spaces.Discrete,
                spaces.MultiDiscrete,
            ),
            tensorboard_log=tensorboard_log,
            stats_window_size=stats_window_size,
        )
        if representation_dim <= 0:
            raise ValueError("representation_dim must be positive.")

        self.representation_dim = int(representation_dim)
        self.buffer_size = int(buffer_size)
        self.batch_size = int(batch_size)
        self.gradient_steps = int(gradient_steps)
        self.gamma_pairs = float(gamma_pairs)
        self.pair_horizon = int(pair_horizon)
        self.lr_duals = float(lr_duals)
        self.dual_momentum = float(dual_momentum)
        self.dual_min = float(dual_min)
        self.dual_max = float(dual_max)
        self.lr_barrier_coeff = float(lr_barrier_coeff)
        self.barrier_int = float(barrier_init)
        self.barrier_min = float(barrier_min)
        self.barrier_max = float(barrier_max)
        self.use_barrier_for_duals = bool(use_barrier_for_duals)
        self.grad_clip_norm = float(grad_clip_norm)
        self.hidden_dims = tuple(hidden_dims)
        self.auto_collect_if_needed = bool(auto_collect_if_needed)
        self.use_cuda_graph = bool(use_cuda_graph)

        self.feature_net: _LaplacianFeatureNet
        self.optimizer: th.optim.Optimizer
        self._replay_buffer: buffers.ReplayBuffer | None = None
        self.dual_variables: th.Tensor
        self.dual_velocities: th.Tensor
        self.barrier_coeffs: th.Tensor
        self._flat_obs_space: spaces.Box
        self._obs_dim: int
        self._obs_ndim: int
        self._lag_values: np.ndarray
        self._lag_probs: np.ndarray
        self._th_lag_values: th.Tensor
        self._th_lag_probs: th.Tensor
        self._flattener: ObservationFlattener
        self._sampler: TransitionSampler
        self._engine: AlloStepEngine
        self._allo_last_obs: np.ndarray | dict[str, np.ndarray] | None = None
        self._allo_last_flat_obs: np.ndarray | None = None

        if _init_setup_model:
            self._setup_model()

    @property
    def replay_buffer(self) -> buffers.ReplayBuffer:
        """Lazily allocated SB3 replay buffer for offline transitions."""
        if self._replay_buffer is None:
            self._replay_buffer = buffers.ReplayBuffer(
                buffer_size=self.buffer_size,
                observation_space=self._flattener.flat_space,
                action_space=self.action_space,
                device=self.device,
                n_envs=self.n_envs,
            )
        return self._replay_buffer

    @replay_buffer.setter
    def replay_buffer(self, value: buffers.ReplayBuffer | None) -> None:
        self._replay_buffer = value

    @property
    def _gpu_obs(self) -> th.Tensor | None:
        return self._sampler.gpu_obs

    @property
    def _gpu_next_obs(self) -> th.Tensor | None:
        return self._sampler.gpu_next_obs

    def _setup_model(self) -> None:
        """Initialize flattener, feature network, dual tensors, and engine."""
        setup_allo_components(self, _LaplacianFeatureNet)

    def _setup_gpu_buffer(self) -> None:
        """Cache replay buffer transitions on GPU when VRAM permits."""
        self._sampler.setup_gpu_cache(self.replay_buffer, verbose=self.verbose)
        self._engine.invalidate_graph()

    def set_parameters(
        self,
        load_path_or_dict: str | dict[str, Any],
        exact_match: bool = True,
        device: th.device | str = "auto",
    ) -> None:
        """Load model parameters and normalize optimizer flags for device."""
        super().set_parameters(
            load_path_or_dict, exact_match=exact_match, device=device
        )
        is_cuda = th.cuda.is_available() and self.device.type == "cuda"
        for group in self.optimizer.param_groups:
            group["fused"] = is_cuda
            group["capturable"] = is_cuda
        self._engine.invalidate_graph()

    def _excluded_save_params(self) -> list[str]:
        """Exclude transient runtime caches and replay buffers from pickling."""
        return [
            *super()._excluded_save_params(),
            "env",
            "_replay_buffer",
            "_allo_last_obs",
            "_allo_last_flat_obs",
            "_flattener",
            "_sampler",
            "_engine",
            "_th_lag_values",
            "_th_lag_probs",
        ]

    def _get_torch_save_params(self) -> tuple[list[str], list[str]]:
        """Return torch state dicts and tensors serialized by SB3 save/load."""
        return (
            ["feature_net", "optimizer"],
            ["dual_variables", "dual_velocities", "barrier_coeffs"],
        )

    def _flatten_single_observation(self, observation: _ObsInput) -> np.ndarray:
        """Flatten one single-environment observation into ``(obs_dim,)``."""
        return self._flattener.flatten_single(observation)

    def _flatten_vec_observations(self, observations: _ObsInput) -> np.ndarray:
        """Flatten single or vectorized observations into ``(B, obs_dim)``."""
        return self._flattener.flatten_batch(observations)

    def _get_barrier_coeff(self) -> float:
        """Return current scalar barrier value ``barrier_coeffs[0, 0]``."""
        return float(self.barrier_coeffs[0, 0].item())

    def encode(self, observations: _ObsInput | th.Tensor) -> th.Tensor:
        """Encode observations into ``(B, representation_dim)`` features."""
        if isinstance(observations, th.Tensor):
            obs_tensor = observations.to(self.device, dtype=th.float32)
            if obs_tensor.ndim == self._obs_ndim:
                obs_tensor = obs_tensor.unsqueeze(0)
            obs_tensor = obs_tensor.reshape(obs_tensor.shape[0], -1)
        else:
            flat = self._flattener.flatten_batch(observations)
            obs_tensor = th.as_tensor(
                flat, dtype=th.float32, device=self.device
            )
        return self.feature_net(obs_tensor)

    def _sample_uniform_states(self, batch_size: int) -> np.ndarray:
        """Sample uncorrelated states on CPU."""
        return self._sampler.sample_uniform_np(self.replay_buffer, batch_size)

    def _sample_discounted_pairs(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample episode-clamped discounted state pairs on CPU."""
        return self._sampler.sample_discounted_pairs_np(
            self.replay_buffer, batch_size
        )

    def _sample_batch_tensors(
        self, batch_size: int
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        """Sample ``(s1, s2, uncorr1, uncorr2)`` state batches on device."""
        concat = self._sampler.sample_concat_states(
            self.replay_buffer, batch_size
        )
        s1, s2, u1, u2 = concat.chunk(4, dim=0)
        return s1, s2, u1, u2

    def collect_random_transitions(
        self,
        num_steps: int | None = None,
        progress_bar: bool = False,
    ) -> None:
        """Collect random-policy transitions into the replay buffer."""
        execute_allo_collection(
            self, num_steps=num_steps, progress_bar=progress_bar
        )

    def train_step(self, record_metrics: bool = True) -> dict[str, float]:
        """Run one ALLO primal-dual-barrier optimization step."""
        return self._engine.step(
            self._sampler,
            self.replay_buffer,
            self.batch_size,
            record_metrics=record_metrics,
        )

    def learn(
        self,
        total_timesteps: int,
        callback: type_aliases.MaybeCallback = None,
        log_interval: int = 10,
        tb_log_name: str = "ALLO",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> ALLO:
        """Train ALLO feature network offline for ``total_timesteps`` epochs."""
        return execute_allo_learn(
            self,
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _init_callback(
        self,
        callback: type_aliases.MaybeCallback,
        progress_bar: bool = False,
    ) -> base_class.BaseCallback:
        """Normalize callbacks and optionally attach progress bar tracking."""
        return init_allo_callback(self, callback, progress_bar=progress_bar)


__all__ = ["ALLO"]
