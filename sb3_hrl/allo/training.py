"""Training utilities for ALLO low-level and meta-level policies."""

from __future__ import annotations

import functools
import pathlib
from collections.abc import Sequence

import gymnasium as gym
import stable_baselines3 as sb3
import torch as th
from gymnasium import spaces
from stable_baselines3.common import (
    base_class,
    env_util,
    off_policy_algorithm,
    on_policy_algorithm,
)

from .allo import ALLO
from .wrappers import HRLMetaEnv, LaplacianRewardWrapper

_CANDIDATE_LOADERS: tuple[type[base_class.BaseAlgorithm], ...] = (
    sb3.PPO,
    sb3.SAC,
    sb3.TD3,
    sb3.DQN,
)


def _make_wrapped_subpolicy_env(
    env_id: str,
    allo: ALLO | th.nn.Module,
    eigenvector_index: int,
) -> gym.Env[object, object]:
    """Create one base environment wrapped with ``LaplacianRewardWrapper``."""
    return LaplacianRewardWrapper(
        env=gym.make(env_id),
        allo=allo,
        eigenvector_index=eigenvector_index,
    )


def train_subpolicies(
    env_id: str,
    allo: ALLO | th.nn.Module,
    num_eigenvectors: int,
    total_timesteps: int = 100_000,
    save_dir: str | pathlib.Path = "subpolicies",
    algorithm: str = "auto",
    device: str | th.device = "auto",
    n_envs: int = 1,
) -> list[pathlib.Path]:
    """Train one low-level subpolicy per Laplacian eigenvector coordinate.

    Args:
        env_id: Gymnasium environment id used for subpolicy training.
        allo: Trained ALLO encoder or compatible feature model.
        num_eigenvectors: Number of option policies to train.
        total_timesteps: Timesteps per option policy.
        save_dir: Directory where option checkpoints are saved.
        algorithm: Algorithm selector in ``{"auto", "ppo", "sac"}``.
        device: Device passed to SB3 algorithms.
        n_envs: Number of parallel environments per subpolicy.

    Returns:
        Saved checkpoint paths for all trained options.
    """
    if num_eigenvectors <= 0:
        raise ValueError("num_eigenvectors must be positive.")
    if n_envs <= 0:
        raise ValueError("n_envs must be positive.")

    algo_name = algorithm.lower()
    if algo_name not in {"auto", "ppo", "sac"}:
        raise ValueError("algorithm must be one of {'auto', 'ppo', 'sac'}.")

    save_path = pathlib.Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    saved_models: list[pathlib.Path] = []

    for z in range(num_eigenvectors):
        if n_envs == 1:
            train_env: gym.Env[object, object] | env_util.VecEnv = (
                _make_wrapped_subpolicy_env(env_id, allo, z)
            )
        else:
            train_env = env_util.make_vec_env(
                functools.partial(_make_wrapped_subpolicy_env, env_id, allo, z),
                n_envs=n_envs,
            )

        try:
            use_sac = (
                isinstance(train_env.action_space, spaces.Box)
                if algo_name == "auto"
                else algo_name == "sac"
            )
            algo_cls = sb3.SAC if use_sac else sb3.PPO
            model = algo_cls("MlpPolicy", train_env, verbose=0, device=device)
            model.learn(total_timesteps=total_timesteps)
            model_path = save_path / f"subpolicy_{z}.zip"
            model.save(model_path)
            saved_models.append(model_path)
        finally:
            train_env.close()

    return saved_models


def _strip_frozen_training_state(model: base_class.BaseAlgorithm) -> None:
    """Release training-only buffers and optimizer state on a frozen policy."""
    model.policy.set_training_mode(False)
    if hasattr(model.policy, "optimizer"):
        model.policy.optimizer.state.clear()
    if isinstance(model, on_policy_algorithm.OnPolicyAlgorithm):
        model.__dict__["rollout_buffer"] = None


def _load_single_subpolicy(
    path: str | pathlib.Path,
    env: gym.Env[object, object] | None = None,
    device: str | th.device = "auto",
) -> base_class.BaseAlgorithm:
    """Load a frozen subpolicy checkpoint without full training buffers."""
    del env
    path_str = str(path)
    errors: list[str] = []
    for cls in _CANDIDATE_LOADERS:
        try:
            if issubclass(cls, off_policy_algorithm.OffPolicyAlgorithm):
                loaded = cls.load(path_str, device=device, buffer_size=1)
            else:
                loaded = cls.load(path_str, device=device)
        except (KeyError, RuntimeError, TypeError, ValueError, OSError) as exc:
            errors.append(f"{cls.__name__}: {exc}")
        else:
            _strip_frozen_training_state(loaded)
            return loaded
    details = " | ".join(errors)
    raise ValueError(
        f"Unable to load subpolicy '{path_str}'. Details: {details}"
    )


def _make_meta_env(
    env_id: str,
    subpolicy_paths: Sequence[str | pathlib.Path],
    option_horizon: int,
    device: str | th.device,
) -> HRLMetaEnv:
    """Construct one ``HRLMetaEnv`` instance with frozen loaded subpolicies."""
    base_env = gym.make(env_id)
    subpolicies = [
        _load_single_subpolicy(p, device=device) for p in subpolicy_paths
    ]
    return HRLMetaEnv(
        env=base_env,
        subpolicies=subpolicies,
        option_horizon=option_horizon,
    )


def train_meta_policy(
    env_id: str,
    subpolicy_paths: Sequence[str | pathlib.Path],
    option_horizon: int = 10,
    total_timesteps: int = 100_000,
    device: str | th.device = "auto",
    n_envs: int = 1,
) -> sb3.PPO:
    """Train high-level PPO policy on ``HRLMetaEnv``."""
    if len(subpolicy_paths) == 0:
        raise ValueError(
            "subpolicy_paths must contain at least one checkpoint path."
        )
    if n_envs <= 0:
        raise ValueError("n_envs must be positive.")

    if n_envs == 1:
        meta_env: HRLMetaEnv | env_util.VecEnv = _make_meta_env(
            env_id, subpolicy_paths, option_horizon, device
        )
    else:
        meta_env = env_util.make_vec_env(
            functools.partial(
                _make_meta_env, env_id, subpolicy_paths, option_horizon, device
            ),
            n_envs=n_envs,
        )

    meta_policy = sb3.PPO("MlpPolicy", meta_env, verbose=0, device=device)
    meta_policy.learn(total_timesteps=total_timesteps)
    return meta_policy


__all__ = ["train_meta_policy", "train_subpolicies"]
