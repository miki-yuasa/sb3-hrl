from __future__ import annotations

import copy
import pathlib
import tempfile
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch as th
from absl.testing import absltest, parameterized
from gymnasium import spaces
from gymnasium.spaces import utils as space_utils
from stable_baselines3.common import callbacks

from sb3_hrl.allo import (
    ALLO,
    ALLOCheckpointCallback,
    HRLMetaEnv,
    LaplacianRewardWrapper,
    LossEvalCallback,
)
from sb3_hrl.allo.training import _load_single_subpolicy


class _DummySpaceEnv(gym.Env[Any, int]):
    def __init__(
        self,
        obs_space: spaces.Space[Any],
        obs_fn: Callable[[int, int], Any] | None = None,
        done_period: int = 0,
    ) -> None:
        super().__init__()
        self.observation_space, self.action_space = (
            obs_space,
            spaces.Discrete(2),
        )
        self._obs_fn, self._done_period = obs_fn, done_period
        self._ep = self._t = 0

    def _sample(self) -> Any:
        return (
            self._obs_fn(self._ep, self._t)
            if self._obs_fn is not None
            else self.observation_space.sample()
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        del options
        self._ep, self._t = self._ep + 1, 0
        return self._sample(), {}

    def step(
        self, action: int
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        del action
        self._t += 1
        done = self._done_period > 0 and self._t >= self._done_period
        return self._sample(), 1.0, done, False, {}


def _box_env(dim: int = 4) -> _DummySpaceEnv:
    return _DummySpaceEnv(spaces.Box(-1.0, 1.0, shape=(dim,), dtype=np.float32))


def _dict_obs(_ep: int, t: int) -> dict[str, np.ndarray]:
    v = float(t) * 0.2
    return {
        "box": np.array([v, -v], dtype=np.float32),
        "disc": np.array(t % 3, dtype=np.int64),
        "multidisc": np.array([t % 2, 0, 1], dtype=np.int64),
    }


def _dict_env() -> _DummySpaceEnv:
    return _DummySpaceEnv(
        spaces.Dict(
            {
                "box": spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
                "disc": spaces.Discrete(3),
                "multidisc": spaces.MultiDiscrete([2, 2, 2]),
            }
        ),
        obs_fn=_dict_obs,
    )


def _reference_allo_update(
    allo: ALLO, all_states: th.Tensor
) -> dict[str, float]:
    b = float(allo.batch_size)
    allo.optimizer.zero_grad(set_to_none=True)
    p1, p2, u1, u2 = allo.feature_net(all_states).chunk(4, dim=0)
    g_loss = ((p1 - p2) ** 2).mean(dim=0).sum()
    eye = th.eye(allo.representation_dim, device=allo.device, dtype=th.float32)
    e1 = th.tril((u1.T @ u1.detach()) / b - eye)
    e2 = th.tril((u2.T @ u2.detach()) / b - eye)
    e, eq = 0.5 * (e1 + e2), e1 * e2
    b_val = float(allo.barrier_coeffs[0, 0].item())
    d_loss, b_loss = (
        (allo.dual_variables.detach() * e).sum(),
        (b_val * eq).sum(),
    )
    tot_loss = g_loss + d_loss + b_loss
    tot_loss.backward()
    th.nn.utils.clip_grad_norm_(
        allo.feature_net.parameters(), allo.grad_clip_norm
    )
    allo.optimizer.step()
    with th.no_grad():
        scale = 1.0 + float(allo.use_barrier_for_duals) * (b_val - 1.0)
        prop = th.clamp(
            allo.dual_variables + (allo.lr_duals * scale) * e,
            allo.dual_min,
            allo.dual_max,
        )
        allo.dual_velocities = allo.dual_momentum * allo.dual_velocities + (
            prop - allo.dual_variables
        )
        allo.dual_variables = th.tril(
            th.clamp(
                allo.dual_variables + allo.dual_velocities,
                allo.dual_min,
                allo.dual_max,
            )
        )
        inc = allo.lr_barrier_coeff * th.clamp(eq, min=0.0).mean()
        allo.barrier_coeffs = th.tril(
            th.clamp(
                allo.barrier_coeffs + inc, allo.barrier_min, allo.barrier_max
            )
        )
    return {
        "loss/total": float(tot_loss.item()),
        "loss/graph": float(g_loss.item()),
        "loss/dual": float(d_loss.item()),
        "loss/barrier": float(b_loss.item()),
        "diagnostics/barrier_coeff": b_val,
        "diagnostics/mean_constraint": float(e.abs().mean().item()),
    }


class ALLOTest(parameterized.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.output_path = pathlib.Path(
            self.enterContext(tempfile.TemporaryDirectory())
        )

    @parameterized.named_parameters(
        ("box", _box_env, [np.array([0.1, -0.2, 0.3, 0.4], np.float32)] * 2),
        (
            "discrete_start",
            lambda: _DummySpaceEnv(spaces.Discrete(4, start=1)),
            [1, 3, 4],
        ),
        ("complex_dict", _dict_env, [_dict_obs(1, 0), _dict_obs(1, 1)]),
    )
    def test_observation_flattening_and_encode(
        self,
        env_factory: Callable[[], gym.Env[Any, Any]],
        samples: Sequence[Any],
    ) -> None:
        env = env_factory()
        allo = ALLO(env=env, representation_dim=3, buffer_size=32, device="cpu")
        batched: Any = (
            {k: np.stack([s[k] for s in samples], axis=0) for k in samples[0]}
            if isinstance(samples[0], dict)
            else np.asarray(samples)
        )
        expected = np.stack(
            [
                np.asarray(
                    space_utils.flatten(env.observation_space, s), np.float32
                )
                for s in samples
            ]
        )
        np.testing.assert_allclose(
            allo._flatten_vec_observations(batched), expected
        )
        with th.no_grad():
            f_batch, f_one = allo.encode(batched), allo.encode(samples[0])
        np.testing.assert_allclose(
            f_batch[0].numpy(), f_one[0].numpy(), rtol=1e-5, atol=1e-6
        )

    def test_step_math_and_cudagraph_equivalence(self) -> None:
        dev = "cuda" if th.cuda.is_available() else "cpu"
        th.manual_seed(7)
        ref, cand = (
            ALLO(
                _box_env(6),
                4,
                3e-4,
                128,
                16,
                barrier_init=1.5,
                device=dev,
                use_cuda_graph=g,
            )
            for g in (False, True)
        )
        cand.feature_net.load_state_dict(
            copy.deepcopy(ref.feature_net.state_dict())
        )
        ref_by_key: dict[str, float] = {}
        cand_by_key: dict[str, float] = {}
        for rec in (False, False, True):
            batch = th.randn((64, 6), dtype=th.float32, device=ref.device)
            ref_by_key = _reference_allo_update(ref, batch)
            cand_by_key = cand._engine.step_on_states(
                batch, 16, allow_graph=True, record_metrics=rec
            )
            if not rec:
                self.assertEmpty(cand_by_key)
        np.testing.assert_allclose(
            [cand_by_key[k] for k in ref_by_key],
            list(ref_by_key.values()),
            rtol=1e-4,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            cand.dual_variables.cpu().numpy(),
            ref.dual_variables.cpu().numpy(),
            rtol=1e-5,
            atol=1e-6,
        )

    @parameterized.named_parameters(
        ("one_step", 1, True), ("multi_step", 10, False)
    )
    def test_episodic_pair_sampling_and_terminal_obs(
        self, horizon: int, exact_one: bool
    ) -> None:
        chain = _DummySpaceEnv(
            spaces.Box(0.0, 1e3, shape=(2,), dtype=np.float32),
            obs_fn=lambda ep, t: np.array([float(ep), float(t)], np.float32),
            done_period=3,
        )
        allo = ALLO(chain, 2, 3e-4, 12, 8, pair_horizon=horizon, device="cpu")
        allo.collect_random_transitions(num_steps=12)
        s1, s2 = allo._sample_discounted_pairs(256)
        ok = (
            s2[:, 1] == s1[:, 1] + 1.0
            if exact_one
            else s2[:, 1] >= s1[:, 1] + 1.0
        )
        self.assertTrue(np.all((s1[:, 0] == s2[:, 0]) & ok))

    def test_learn_callbacks_and_lazy_reload_lifecycle(self) -> None:
        dev = "cuda" if th.cuda.is_available() else "cpu"
        allo = ALLO(_box_env(4), 2, buffer_size=100, batch_size=16, device=dev)
        allo.collect_random_transitions(num_steps=100)
        best_d, eval_d, ckpt_d = (
            self.output_path / n for n in ("best", "eval", "ckpts")
        )
        cbs: list[callbacks.BaseCallback] = [
            LossEvalCallback(None, best_d, eval_d, eval_freq=5, verbose=0),
            ALLOCheckpointCallback(10, ckpt_d, name_prefix="ckpt"),
        ]
        allo.learn(total_timesteps=15, callback=cbs, log_interval=5)
        expected_files = (
            best_d / "best_model.zip",
            eval_d / "evaluations.npz",
            ckpt_d / "ckpt_10_steps.zip",
            ckpt_d / "ckpt_15_steps.zip",
        )
        self.assertTrue(all(p.is_file() for p in expected_files))
        loaded = ALLO.load(expected_files[0], env=_box_env(4), device="cpu")
        self.assertIsNone(loaded._replay_buffer)
        loaded.collect_random_transitions(num_steps=32)
        self.assertEqual(loaded.replay_buffer.size(), 32)

    def test_wrappers_and_frozen_subpolicy_loader(self) -> None:
        dev = "cuda" if th.cuda.is_available() else "cpu"
        allo = ALLO(
            env=_dict_env(), representation_dim=3, buffer_size=32, device=dev
        )
        wrapped = LaplacianRewardWrapper(
            env=_dict_env(), allo=allo, eigenvector_index=1, device="cpu"
        )
        obs0, _ = wrapped.reset()
        obs1, r1, _, _, _ = wrapped.step(0)
        obs2, r2, _, _, _ = wrapped.step(1)
        with th.no_grad():
            phis = [
                float(allo.encode(o)[0, 1].item()) for o in (obs0, obs1, obs2)
            ]
        np.testing.assert_allclose(
            [r1, r2],
            [phis[1] - phis[0], phis[2] - phis[1]],
            rtol=1e-5,
            atol=1e-6,
        )

        sac_env = gym.make("Pendulum-v1")
        sac = sb3.SAC("MlpPolicy", sac_env, buffer_size=5000, device="cpu")
        sac_path = self.output_path / "subpolicy_0.zip"
        sac.save(sac_path)
        sac_env.close()

        frozen = _load_single_subpolicy(sac_path, device="cpu")
        meta = HRLMetaEnv(
            env=gym.make("Pendulum-v1"), subpolicies=[frozen], option_horizon=3
        )
        meta.reset(seed=0)
        _, _, _, _, meta_by_key = meta.step(0)
        meta.close()
        buf_sz = cast(sb3.SAC, frozen).buffer_size
        self.assertEqual((buf_sz, meta_by_key["meta_option_steps"]), (1, 3))


if __name__ == "__main__":
    absltest.main()
