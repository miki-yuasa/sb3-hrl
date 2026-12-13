"""Fast sync-free TD3 training and batched action-sampling helpers for HIRO."""

from __future__ import annotations

import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import DQN, TD3

from .policies import decode_multi_discrete_batch


def sample_box_space(space: spaces.Box, batch_size: int) -> np.ndarray:
    """Sample a batch of uniform random points from a ``Box`` space.

    Args:
        space: Target ``spaces.Box`` instance.
        batch_size: Number of independent samples to draw.

    Returns:
        ``float32`` array of shape ``(batch_size, *space.shape)``.
    """
    if np.all(np.isfinite(space.low)) and np.all(np.isfinite(space.high)):
        return np.random.uniform(
            space.low, space.high, size=(batch_size, *space.shape)
        ).astype(np.float32)
    return np.stack([space.sample() for _ in range(batch_size)]).astype(
        np.float32
    )


def sample_td3_actions(
    agent: TD3,
    obs_batch: np.ndarray,
    space: spaces.Box,
    *,
    deterministic: bool,
    exploration_noise: float,
    warmup: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample unscaled and ``[-1, 1]``-scaled actions from a ``TD3`` actor.

    Args:
        agent: ``TD3`` agent whose actor produces ``[-1, 1]`` actions.
        obs_batch: 2D ``float32`` observations ``(batch_size, obs_dim)``.
        space: Target unscaled ``Box`` space (subgoal or env action space).
        deterministic: Whether to omit Gaussian exploration noise.
        exploration_noise: Standard deviation of additive Gaussian noise.
        warmup: Whether to draw uniform random actions instead of actor.

    Returns:
        Tuple ``(unscaled_actions, scaled_actions)`` as ``float32`` arrays.
    """
    batch_size = int(obs_batch.shape[0])
    if batch_size == 0:
        empty = np.empty((0, *space.shape), dtype=np.float32)
        return empty, empty

    low = space.low.astype(np.float32, copy=False)
    high = space.high.astype(np.float32, copy=False)
    span = np.maximum(high - low, np.float32(1e-6))

    if warmup:
        unscaled = sample_box_space(space, batch_size)
        scaled = np.float32(2.0) * (unscaled - low) / span - np.float32(1.0)
        return unscaled, scaled.astype(np.float32, copy=False)

    if agent.policy.training:
        agent.policy.set_training_mode(False)
    with th.inference_mode():
        obs_t = th.as_tensor(obs_batch, dtype=th.float32, device=agent.device)
        scaled = agent.actor(obs_t).cpu().numpy()

    unscaled = (
        low + np.float32(0.5) * (scaled + np.float32(1.0)) * (high - low)
    ).astype(np.float32, copy=False)
    if not deterministic and exploration_noise > 0.0:
        noise = np.random.normal(
            0.0, exploration_noise, size=unscaled.shape
        ).astype(np.float32)
        clipped = np.clip(unscaled + noise, low, high).astype(
            np.float32, copy=False
        )
        rescaled = (
            np.float32(2.0) * (clipped - low) / span - np.float32(1.0)
        ).astype(np.float32, copy=False)
        return clipped, rescaled
    return unscaled, scaled.astype(np.float32, copy=False)


def sample_dqn_actions(
    agent: DQN,
    obs_batch: np.ndarray,
    n_actions: int,
    *,
    deterministic: bool,
    exploration_noise: float,
    warmup: bool,
    multi_discrete_nvec: np.ndarray | None = None,
    multi_discrete_strides: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample discrete or multi-discrete actions from ``DQN`` worker.

    Args:
        agent: Low-level ``DQN`` worker agent.
        obs_batch: 2D ``float32`` worker observations ``(batch_size, obs_dim)``.
        n_actions: Cardinality of the flattened discrete action space.
        deterministic: Whether to disable epsilon-greedy exploration.
        exploration_noise: Epsilon random-action probability.
        warmup: Whether to sample uniform random discrete actions.
        multi_discrete_nvec: Optional ``MultiDiscrete`` cardinalities.
        multi_discrete_strides: Optional ``MultiDiscrete`` radix multipliers.

    Returns:
        Tuple ``(env_actions, stored_flat_actions_float32)``.
    """
    batch_size = int(obs_batch.shape[0])
    if batch_size == 0:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0, 1), dtype=np.float32),
        )

    if warmup:
        flat_idx = np.random.randint(0, n_actions, size=batch_size).astype(
            np.int64, copy=False
        )
    else:
        if agent.policy.training:
            agent.policy.set_training_mode(False)
        with th.inference_mode():
            obs_t = th.as_tensor(
                obs_batch, dtype=th.float32, device=agent.device
            )
            flat_idx = agent.q_net(obs_t).argmax(dim=1).cpu().numpy()
        if not deterministic and exploration_noise > 0.0:
            explore_mask = np.random.rand(batch_size) < exploration_noise
            n_explore = int(np.sum(explore_mask))
            if n_explore > 0:
                flat_idx[explore_mask] = np.random.randint(
                    0, n_actions, size=n_explore
                )

    stored = flat_idx.reshape(batch_size, 1).astype(np.float32)
    if multi_discrete_nvec is not None and multi_discrete_strides is not None:
        decoded = decode_multi_discrete_batch(
            flat_idx, multi_discrete_nvec, multi_discrete_strides
        )
        return decoded, stored
    return flat_idx, stored


def sample_worker_actions(
    worker: TD3 | DQN,
    worker_obs: np.ndarray,
    *,
    discrete_worker: bool,
    env_action_space: spaces.Space,
    worker_discrete_space: spaces.Discrete | None,
    deterministic: bool,
    exploration_noise: float,
    warmup: bool,
    multi_discrete_nvec: np.ndarray | None,
    multi_discrete_strides: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch worker action sampling across continuous and discrete agents."""
    if discrete_worker:
        if not isinstance(worker, DQN) or worker_discrete_space is None:
            raise TypeError("Discrete worker requires DQN and Discrete space.")
        return sample_dqn_actions(
            worker,
            worker_obs,
            int(worker_discrete_space.n),
            deterministic=deterministic,
            exploration_noise=exploration_noise,
            warmup=warmup,
            multi_discrete_nvec=multi_discrete_nvec,
            multi_discrete_strides=multi_discrete_strides,
        )
    if not isinstance(worker, TD3) or not isinstance(
        env_action_space, spaces.Box
    ):
        raise TypeError("Continuous worker requires TD3 and Box space.")
    return sample_td3_actions(
        worker,
        worker_obs,
        env_action_space,
        deterministic=deterministic,
        exploration_noise=exploration_noise,
        warmup=warmup,
    )


def _compute_td3_target_q(
    agent: TD3,
    next_obs: th.Tensor,
    actions_template: th.Tensor,
    rewards: th.Tensor,
    dones: th.Tensor,
    discounts: float | th.Tensor,
) -> th.Tensor:
    """Compute clipped Double-Q Bellman targets without gradient tracking."""
    with th.no_grad():
        noise = th.empty_like(actions_template).normal_(
            0.0, agent.target_policy_noise
        )
        noise.clamp_(-agent.target_noise_clip, agent.target_noise_clip)
        next_actions = (agent.actor_target(next_obs) + noise).clamp_(-1.0, 1.0)
        q_targets = agent.critic_target(next_obs, next_actions)
        if len(q_targets) == 2:
            next_q = th.minimum(q_targets[0], q_targets[1])
        else:
            next_q, _ = th.min(th.cat(q_targets, dim=1), dim=1, keepdim=True)
        return rewards + (1.0 - dones) * discounts * next_q


def _polyak_update_td3(
    agent: TD3,
    critic_tp: tuple[th.Tensor, ...],
    critic_p: tuple[th.Tensor, ...],
    actor_tp: tuple[th.Tensor, ...],
    actor_p: tuple[th.Tensor, ...],
) -> None:
    """Apply fused multi-tensor Polyak averaging to TD3 target parameters."""
    with th.no_grad():
        th._foreach_lerp_(critic_tp, critic_p, agent.tau)
        th._foreach_lerp_(actor_tp, actor_p, agent.tau)
        if agent.critic_batch_norm_stats:
            th._foreach_copy_(
                agent.critic_batch_norm_stats_target,
                agent.critic_batch_norm_stats,
            )
        if agent.actor_batch_norm_stats:
            th._foreach_copy_(
                agent.actor_batch_norm_stats_target,
                agent.actor_batch_norm_stats,
            )


def train_td3_fast(agent: TD3, gradient_steps: int, batch_size: int) -> None:
    """Run ``TD3`` updates with fused Polyak averaging and deferred CPU sync.

    Args:
        agent: ``TD3`` instance to update.
        gradient_steps: Number of gradient steps to execute.
        batch_size: Minibatch size sampled from ``agent.replay_buffer``.
    """
    if gradient_steps <= 0 or agent.replay_buffer is None:
        return

    agent.policy.set_training_mode(True)
    agent._update_learning_rate([agent.actor.optimizer, agent.critic.optimizer])

    critic_p = tuple(p.data for p in agent.critic.parameters())
    critic_tp = tuple(p.data for p in agent.critic_target.parameters())
    actor_p = tuple(p.data for p in agent.actor.parameters())
    actor_tp = tuple(p.data for p in agent.actor_target.parameters())

    actor_losses: list[th.Tensor] = []
    critic_losses: list[th.Tensor] = []

    for _ in range(gradient_steps):
        agent._n_updates += 1
        replay_data = agent.replay_buffer.sample(
            batch_size, env=agent._vec_normalize_env
        )
        discounts = (
            replay_data.discounts
            if replay_data.discounts is not None
            else agent.gamma
        )
        target_q = _compute_td3_target_q(
            agent,
            replay_data.next_observations,
            replay_data.actions,
            replay_data.rewards,
            replay_data.dones,
            discounts,
        )

        current_qs = agent.critic(replay_data.observations, replay_data.actions)
        critic_loss = th.stack(
            [F.mse_loss(cur_q, target_q) for cur_q in current_qs]
        ).sum()
        critic_losses.append(critic_loss.detach())

        agent.critic.optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        agent.critic.optimizer.step()

        if agent._n_updates % agent.policy_delay == 0:
            actor_loss = -agent.critic.q1_forward(
                replay_data.observations, agent.actor(replay_data.observations)
            ).mean()
            actor_losses.append(actor_loss.detach())

            agent.actor.optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            agent.actor.optimizer.step()
            _polyak_update_td3(agent, critic_tp, critic_p, actor_tp, actor_p)

    agent.logger.record(
        "train/n_updates", agent._n_updates, exclude="tensorboard"
    )
    if actor_losses:
        agent.logger.record(
            "train/actor_loss", float(th.stack(actor_losses).mean().item())
        )
    if critic_losses:
        agent.logger.record(
            "train/critic_loss", float(th.stack(critic_losses).mean().item())
        )
    agent.policy.set_training_mode(False)
