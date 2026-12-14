"""Environment wrappers for ALLO-driven HRL training."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common import base_class

from .allo import ALLO
from .flattener import ObservationFlattener


class LaplacianRewardWrapper(gym.Wrapper[Any, Any, Any, Any]):
    """Intrinsic reward wrapper based on directional Laplacian progress."""

    def __init__(
        self,
        env: gym.Env[Any, Any],
        allo: ALLO | th.nn.Module,
        eigenvector_index: int,
        device: str | th.device = "cpu",
    ) -> None:
        super().__init__(env)
        if eigenvector_index < 0:
            raise ValueError("eigenvector_index must be non-negative.")

        self.allo = allo
        self.eigenvector_index = int(eigenvector_index)
        self.device = th.device(device)
        self._flattener = ObservationFlattener(self.observation_space)
        self._single_buf = np.empty(
            (1, self._flattener.obs_dim), dtype=np.float32
        )
        self._pair_buf = np.empty(
            (2, self._flattener.obs_dim), dtype=np.float32
        )

        self._prev_obs: Any | None = None
        self._prev_coord: float | None = None
        self._cpu_shadow: th.nn.Module | None = None
        self._sync_inference_module()

    def _sync_inference_module(self) -> None:
        """Keep a CPU inference copy of ``feature_net`` when targeting CPU."""
        if not isinstance(self.allo, ALLO):
            self._cpu_shadow = None
            return
        if self.device.type == "cpu" and self.allo.device.type != "cpu":
            if self._cpu_shadow is None:
                self._cpu_shadow = (
                    copy.deepcopy(self.allo.feature_net).to(self.device).eval()
                )
            else:
                self._cpu_shadow.load_state_dict(
                    self.allo.feature_net.state_dict()
                )
        else:
            self._cpu_shadow = None

    def _forward_flat(self, flat_batch: np.ndarray) -> th.Tensor:
        """Evaluate feature network on a ``(B, obs_dim)`` float32 array."""
        with th.inference_mode():
            if self._cpu_shadow is not None:
                return self._cpu_shadow(th.from_numpy(flat_batch))
            if isinstance(self.allo, ALLO):
                exec_dev = (
                    self.device
                    if self.device == self.allo.device
                    else self.allo.device
                )
                tensor = (
                    th.from_numpy(flat_batch)
                    if exec_dev.type == "cpu"
                    else th.as_tensor(flat_batch, device=exec_dev)
                )
                return self.allo.feature_net(tensor)
            tensor = (
                th.from_numpy(flat_batch)
                if self.device.type == "cpu"
                else th.as_tensor(flat_batch, device=self.device)
            )
            return self.allo(tensor)

    def _encode(self, observation: Any) -> th.Tensor:
        """Encode one observation into a ``(representation_dim,)`` tensor."""
        self._flattener.flatten_single(observation, out=self._single_buf[0])
        return self._forward_flat(self._single_buf)[0]

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        """Reset wrapped environment and clear cached previous coordinate."""
        obs, info = self.env.reset(**kwargs)
        self._sync_inference_module()
        self._prev_obs = obs
        self._prev_coord = None
        return obs, info

    def step(
        self, action: Any
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Step wrapped env and replace reward with Laplacian progress."""
        if self._prev_obs is None:
            raise RuntimeError(
                "Call reset() before step() in LaplacianRewardWrapper."
            )

        obs_next, _reward, terminated, truncated, info = self.env.step(action)
        if self._prev_coord is None:
            self._flattener.flatten_single(
                self._prev_obs, out=self._pair_buf[0]
            )
            self._flattener.flatten_single(obs_next, out=self._pair_buf[1])
            feats = self._forward_flat(self._pair_buf)
            if self.eigenvector_index >= int(feats.shape[1]):
                raise IndexError(
                    "eigenvector_index exceeds learned representation size."
                )
            prev_val = float(feats[0, self.eigenvector_index].item())
            next_val = float(feats[1, self.eigenvector_index].item())
        else:
            self._flattener.flatten_single(obs_next, out=self._single_buf[0])
            feats = self._forward_flat(self._single_buf)
            if self.eigenvector_index >= int(feats.shape[1]):
                raise IndexError(
                    "eigenvector_index exceeds learned representation size."
                )
            prev_val = self._prev_coord
            next_val = float(feats[0, self.eigenvector_index].item())

        self._prev_obs = obs_next
        self._prev_coord = next_val
        return obs_next, next_val - prev_val, terminated, truncated, info


class HRLMetaEnv(gym.Env[Any, int]):
    """Hierarchical environment where high-level actions select subpolicies."""

    def __init__(
        self,
        env: gym.Env[Any, Any],
        subpolicies: Sequence[base_class.BaseAlgorithm],
        option_horizon: int = 10,
    ) -> None:
        super().__init__()
        if len(subpolicies) == 0:
            raise ValueError("HRLMetaEnv requires at least one subpolicy.")
        if option_horizon <= 0:
            raise ValueError("option_horizon must be positive.")

        self.env = env
        self.subpolicies = list(subpolicies)
        self.option_horizon = int(option_horizon)
        self.observation_space = env.observation_space
        self.action_space = spaces.Discrete(len(self.subpolicies))
        self._last_obs: Any | None = None

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        """Reset wrapped base environment."""
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(
        self, action: int
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Execute selected subpolicy for ``option_horizon`` primitive steps."""
        if self._last_obs is None:
            raise RuntimeError("Call reset() before step() in HRLMetaEnv.")
        if not self.action_space.contains(action):
            raise ValueError("Action index out of range for HRLMetaEnv.")

        option = self.subpolicies[int(action)]
        total_reward = 0.0
        terminated = False
        truncated = False
        val_by_info_key: dict[str, Any] = {}
        obs = self._last_obs

        with th.inference_mode():
            for _ in range(self.option_horizon):
                primitive_action, _ = option.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, val_by_info_key = (
                    self.env.step(primitive_action)
                )
                total_reward += float(reward)
                if terminated or truncated:
                    break

        self._last_obs = obs
        out_by_info_key = dict(val_by_info_key)
        out_by_info_key["meta_option_steps"] = self.option_horizon
        return obs, total_reward, terminated, truncated, out_by_info_key

    def render(self) -> Any:
        """Delegate rendering to wrapped environment."""
        return self.env.render()

    def close(self) -> None:
        """Close wrapped environment resources."""
        self.env.close()


__all__ = ["HRLMetaEnv", "LaplacianRewardWrapper"]
