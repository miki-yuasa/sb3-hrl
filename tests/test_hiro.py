from __future__ import annotations

import io
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast
from unittest import mock

import gymnasium as gym
import numpy as np
from absl.testing import absltest, parameterized
from gymnasium import spaces
from gymnasium.spaces import utils as space_utils
from stable_baselines3.common.save_util import (
    load_from_zip_file,
    save_to_zip_file,
)
from stable_baselines3.common.vec_env import DummyVecEnv

from sb3_hrl.hiro import HIRO, SubgoalProjectionWrapper
from sb3_hrl.hiro.hiro import HIROReplayBuffer, _MacroTransitionAccumulator
from sb3_hrl.hiro.policies import (
    BatchObservationFlattener,
    compute_multi_discrete_strides,
    decode_multi_discrete_batch,
)
from sb3_hrl.hiro.setup import make_worker_fallback_fn


class _StubEnv(gym.Env):
    def __init__(
        self,
        action_space: spaces.Space,
        *,
        use_dict_obs: bool = False,
    ) -> None:
        super().__init__()
        self._use_dict_obs = use_dict_obs
        if use_dict_obs:
            self.observation_space = spaces.Dict(
                {
                    "agent_pos": spaces.Box(-5.0, 5.0, (2,), np.float32),
                    "sensor": spaces.Box(-1.0, 1.0, (3,), np.float32),
                }
            )
        else:
            self.observation_space = spaces.Box(-2.0, 2.0, (4,), np.float32)
        self.action_space = action_space
        self._step_count = 0

    def _obs(self, val: float) -> np.ndarray | dict[str, np.ndarray]:
        if self._use_dict_obs:
            return {
                "agent_pos": np.full(2, val, np.float32),
                "sensor": np.zeros(3, np.float32),
            }
        return np.full((4,), val, dtype=np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, object] | None = None,
    ) -> tuple[np.ndarray | dict[str, np.ndarray], dict[str, object]]:
        del options
        super().reset(seed=seed)
        self._step_count = 0
        return self._obs(0.0), {}

    def step(
        self, action: np.ndarray | int
    ) -> tuple[
        np.ndarray | dict[str, np.ndarray], float, bool, bool, dict[str, object]
    ]:
        del action
        self._step_count += 1
        return (
            self._obs(float(self._step_count) * 0.05),
            1.0,
            self._step_count >= 10,
            False,
            {},
        )


def _make_dict_env() -> _StubEnv:
    return _StubEnv(spaces.Box(-1.0, 1.0, (2,), np.float32), use_dict_obs=True)


def _project_agent_pos(obs_by_key: Mapping[str, np.ndarray]) -> np.ndarray:
    return obs_by_key["agent_pos"]


def _make_hiro(env: gym.Env | DummyVecEnv, **kw_by_name: Any) -> HIRO:
    base_by_name: dict[str, Any] = {
        "learning_starts": 8,
        "buffer_size": 128,
        "batch_size": 4,
        "subgoal_freq": 4,
        "seed": 7,
    }
    base_by_name.update(kw_by_name)
    return HIRO("MlpPolicy", env, **base_by_name)


class HIROTest(parameterized.TestCase):
    def test_legacy_macro_accumulator(self) -> None:
        acc = _MacroTransitionAccumulator(5, 3, 2, 2)
        for step in (1.0, 2.0):
            acc.append_micro(
                np.full(3, step, np.float32),
                np.full(3, step + 1.0, np.float32),
                np.zeros(2, np.float32),
                np.full(2, step, np.float32),
                np.full(2, step + 1.0, np.float32),
            )
        self.assertEqual((acc.length, acc.micro_obs.shape), (2, (2, 3)))
        acc.reset()
        self.assertEqual((acc.length, acc.micro_obs.shape), (0, (0, 3)))

    def test_dict_flattening_projection_and_radix_decode(self) -> None:
        dict_space = _make_dict_env().observation_space
        flattener = BatchObservationFlattener(dict_space)
        obs_by_key = {
            "agent_pos": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            "sensor": np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], np.float32),
        }
        expected = np.stack(
            [
                np.asarray(
                    space_utils.flatten(
                        dict_space, {k: v[i] for k, v in obs_by_key.items()}
                    )
                )
                for i in range(2)
            ]
        )
        np.testing.assert_allclose(
            flattener.flatten_batch(obs_by_key, 2), expected
        )

        proj = SubgoalProjectionWrapper(None, observation_space=dict_space)
        np.testing.assert_allclose(
            proj({k: v[0] for k, v in obs_by_key.items()}), expected[0]
        )

        nvec = np.array([2, 3, 4], dtype=np.int64)
        decoded = decode_multi_discrete_batch(
            np.array([0, 23]), nvec, compute_multi_discrete_strides(nvec)
        )
        np.testing.assert_array_equal(decoded, [[0, 0, 0], [1, 2, 3]])

    @parameterized.named_parameters(
        ("continuous_td3", spaces.Box(-1.0, 1.0, (2,), np.float32), 1),
        ("discrete_dqn", spaces.Discrete(3), 0),
    )
    def test_relabel_goals_parity_and_single_env_predict(
        self, act_space: spaces.Space, expected_pred_ndim: int
    ) -> None:
        env = _StubEnv(act_space)
        model = _make_hiro(env, learning_starts=4, correction_candidate_count=2)
        model.learn(total_timesteps=16)
        buf = model.manager.replay_buffer
        assert isinstance(buf, HIROReplayBuffer)

        # Exercise public single-macro add() with partial length < c.
        partial_idx = buf.pos
        act_dim = buf.worker_action_dim
        buf.add(
            obs=np.zeros((1, 4), np.float32),
            next_obs=np.ones((1, 4), np.float32),
            action=np.full((1, 4), 0.25, np.float32),
            reward=np.array([1.0], np.float32),
            done=np.array([1.0], np.float32),
            infos=[{}],
            micro_observations=np.full((2, 4), 0.2, np.float32),
            micro_actions=np.zeros((2, act_dim), np.float32),
            micro_projected_observations=np.array(
                [[0.0, 0.0, 0.0, 0.0], [0.2, 0.2, 0.2, 0.2]], np.float32
            ),
            micro_projected_next_observations=np.array(
                [[0.2, 0.2, 0.2, 0.2], [0.5, 0.5, 0.5, 0.5]], np.float32
            ),
        )

        batch_inds = np.array([0, 1, partial_idx])
        env_indices = np.zeros(3, dtype=np.int64)
        cur_actions = buf.actions[batch_inds, env_indices].copy()
        torch_out = buf._relabel_goals(batch_inds, env_indices, cur_actions)

        buf.set_low_level_action_fn(
            make_worker_fallback_fn(model.worker, model._discrete_worker)
        )
        numpy_out = buf._relabel_goals(batch_inds, env_indices, cur_actions)
        np.testing.assert_allclose(torch_out, numpy_out, atol=1e-5)

        pred, _ = model.predict(env.reset()[0], deterministic=True)
        self.assertEqual(
            (hasattr(buf, "micro_next_obs"), np.ndim(pred)),
            (False, expected_pred_ndim),
        )

    @parameterized.named_parameters(
        ("multi_discrete", False, (2,)),
        ("dict_vec_custom_proj", True, (2, 2)),
    )
    def test_hiro_multi_discrete_and_dict_vec_variants(
        self, use_dict_vec: bool, expected_shape: tuple[int, ...]
    ) -> None:
        if use_dict_vec:
            train_env: gym.Env | DummyVecEnv = DummyVecEnv(
                [_make_dict_env, _make_dict_env]
            )
            subgoal_space: spaces.Box | None = spaces.Box(
                -5.0, 5.0, (2,), np.float32
            )
            proj_fn = _project_agent_pos
            obs_sample = cast(
                np.ndarray | dict[str, np.ndarray], train_env.reset()
            )
        else:
            single_env = _StubEnv(spaces.MultiDiscrete([2, 3]))
            train_env = single_env
            subgoal_space, proj_fn = None, None
            obs_sample, _ = single_env.reset()

        model = _make_hiro(
            train_env,
            learning_starts=12,
            batch_size=8,
            train_freq=2,
            gradient_steps=2,
            subgoal_space=subgoal_space,
            state_to_goal_proj_fn=proj_fn,
        )
        model.learn(total_timesteps=28)
        pred, _ = model.predict(obs_sample, deterministic=True)
        self.assertEqual(
            (model.num_timesteps >= 28, np.asarray(pred).shape),
            (True, expected_shape),
        )

    @parameterized.named_parameters(
        ("paper_faithful_default", None, 4),
        ("explicit_override", 2, 20),
    )
    def test_manager_update_cadence_and_override(
        self, mgr_override: int | None, expected_mgr_updates: int
    ) -> None:
        env = _StubEnv(spaces.Box(-1.0, 1.0, (2,), np.float32))
        model = _make_hiro(
            env,
            learning_starts=10,
            subgoal_freq=5,
            train_freq=2,
            gradient_steps=2,
            manager_gradient_steps=mgr_override,
        )
        model.learn(total_timesteps=30)
        self.assertEqual(
            (model.worker._n_updates, model.manager._n_updates),
            (20, expected_mgr_updates),
        )

    def test_predict_subgoal_transition_and_episode_start_reset(self) -> None:
        model = HIRO(
            "MlpPolicy",
            _StubEnv(spaces.Box(-1.0, 1.0, (2,), np.float32)),
            subgoal_freq=4,
            seed=3,
        )
        s0 = np.zeros(4, dtype=np.float32)
        s1 = np.array([0.5, -0.5, 0.25, 0.0], dtype=np.float32)

        with mock.patch.object(
            model,
            "_sample_worker_actions_with_scaled",
            wraps=model._sample_worker_actions_with_scaled,
            autospec=True,
            spec_set=True,
        ) as spy:
            for obs_i, rst in ((s0, True), (s1, False), (s1, True)):
                model.predict(
                    obs_i, episode_start=np.array([rst]), deterministic=True
                )
            calls = spy.call_args_list

        g0 = calls[0].args[0][0, 4:].copy()
        g1 = calls[1].args[0][0, 4:].copy()
        g_reset = calls[2].args[0][0, 4:].copy()
        np.testing.assert_allclose(g1, g0 + (s0 - s1), atol=1e-6)
        expected_reset = model._sample_manager_goals(
            s1[None, :], deterministic=True
        )[0]
        np.testing.assert_allclose(g_reset, expected_reset, atol=1e-6)

    def test_save_and_legacy_checkpoint_load(self) -> None:
        env = _StubEnv(spaces.Box(-1.0, 1.0, (2,), np.float32))
        model = _make_hiro(env)
        model.learn(total_timesteps=16)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = str(Path(tmpdir) / "hiro_legacy.zip")
            buf = io.BytesIO()
            model.save(buf)
            buf.seek(0)
            data_by_key, params_by_key, torch_vars = load_from_zip_file(buf)
            assert data_by_key is not None and params_by_key is not None
            for key in (
                "manager_gradient_steps",
                "_manager_grad_credit",
                "_multi_discrete_strides",
                "_predict_has_goal",
                "_predict_goal_steps_arr",
                "_predict_start_goals",
                "_predict_start_proj",
            ):
                data_by_key.pop(key, None)
            save_to_zip_file(ckpt, data_by_key, params_by_key, torch_vars)
            loaded = HIRO.load(ckpt, env=env)
            loaded.learn(total_timesteps=8, reset_num_timesteps=False)
            act, _ = loaded.predict(env.reset()[0], deterministic=True)
            self.assertEqual((loaded.num_timesteps, act.shape), (24, (2,)))


if __name__ == "__main__":
    absltest.main()
