from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, override
from unittest import mock

import gymnasium as gym
import numpy as np
from absl.testing import absltest
from gymnasium import spaces
from stable_baselines3.common.base_class import BaseAlgorithm

from sb3_hrl.option.options import BaseOption
from sb3_hrl.option.vis import record_option_replay
from sb3_hrl.option.wrappers import MetaControllerEnvWrapper


class _MockRenderEnv(gym.Env[np.ndarray, int]):
    """A mock gymnasium environment with an rgb_array render mode."""

    metadata = {"render_modes": ["rgb_array"]}  # noqa: RUF012

    def __init__(self) -> None:
        super().__init__()
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        self.step_count = 0
        self.render_mode = "rgb_array"

    @override
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.step_count = 0
        return np.zeros(2, dtype=np.float32), {}

    @override
    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.step_count += 1
        obs = np.full(2, float(self.step_count), dtype=np.float32)
        done = self.step_count >= 10
        return obs, 1.0, done, False, {}

    @override
    def render(self) -> np.ndarray:
        # Return a deterministic 2x2 dummy RGB array based on step_count.
        return np.full((2, 2, 3), fill_value=self.step_count, dtype=np.uint8)


class _FixedDurationOption(BaseOption):
    """An option that terminates after a fixed number of primitive steps."""

    def __init__(self, duration: int) -> None:
        super().__init__()
        self.duration = duration
        self._current_step = 0

    @override
    def initiation_set(self, obs: Any) -> bool:
        return True

    @override
    def termination_condition(self, obs: Any) -> bool:
        return self._current_step >= self.duration

    @override
    def predict(self, obs: Any, deterministic: bool = True) -> int:
        del deterministic
        self._current_step += 1
        return 0

    @override
    def reset_execution_state(self) -> None:
        self._current_step = 0


class _StubPolicy:
    """A minimal policy stub returning a fixed discrete action."""

    def __init__(self, action: int = 0) -> None:
        self.action = action

    def predict(self, obs: Any, deterministic: bool = True) -> tuple[int, None]:
        del obs, deterministic
        return self.action, None


class _CountingPolicyLoader:
    """A policy loader stub counting lazy load invocations."""

    load_count: int = 0

    @classmethod
    def load(cls, action: int = 0) -> _StubPolicy:
        cls.load_count += 1
        return _StubPolicy(action=action)


class OptionVisTest(absltest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.base_env = _MockRenderEnv()

    def test_meta_controller_wrapper_populates_render_frames(self) -> None:
        option = _FixedDurationOption(duration=4)
        wrapped = MetaControllerEnvWrapper(
            env=self.base_env,
            options=[option],
            include_random_option=False,
        )
        wrapped.reset()
        wrapped.set_record_render_frames(True)

        _, _, _, _, info = wrapped.step(0)
        self.assertIn("render_frames", info)
        self.assertLen(info["render_frames"], 4)
        # Verify step_count values inside the rendered dummy frames.
        frame_values = [f[0, 0, 0] for f in info["render_frames"]]
        self.assertEqual(frame_values, [1, 2, 3, 4])

    def test_record_option_replay_creates_animation(self) -> None:
        option = _FixedDurationOption(duration=3)
        wrapped = MetaControllerEnvWrapper(
            env=self.base_env,
            options=[option],
            include_random_option=False,
        )
        mock_model = mock.create_autospec(
            BaseAlgorithm, instance=True, spec_set=True
        )
        mock_model.predict.return_value = (0, None)

        with tempfile.TemporaryDirectory() as tmp_dir:
            save_path = Path(tmp_dir) / "sub_dir" / "replay.gif"
            record_option_replay(
                demo_env=wrapped,
                model=mock_model,
                animation_save_path=str(save_path),
                verbose=False,
                close_env=False,
                fps=10,
            )
            self.assertTrue(save_path.exists())
            self.assertGreater(save_path.stat().st_size, 0)
            # Wrapper should have been reset to record_render_frames=False.
            self.assertFalse(wrapped.record_render_frames)

    def test_meta_controller_preserves_eager_policy_and_detaches_lazy_policy(
        self,
    ) -> None:
        _CountingPolicyLoader.load_count = 0
        eager_opt: BaseOption[Any, Any] = BaseOption(policy=_StubPolicy(0))
        lazy_opt: BaseOption[Any, Any] = BaseOption(
            policy_cls=_CountingPolicyLoader,
            policy_kwargs={"action": 1},
        )
        wrapped = MetaControllerEnvWrapper(
            env=self.base_env,
            options=[eager_opt, lazy_opt],
            max_option_steps=2,
            include_random_option=False,
        )
        wrapped.reset()
        wrapped.step(0)
        wrapped.step(0)
        wrapped.step(1)
        wrapped.step(1)

        self.assertEqual(
            (
                eager_opt.policy is not None,
                lazy_opt.policy is None,
                _CountingPolicyLoader.load_count,
            ),
            (True, True, 2),
        )


if __name__ == "__main__":
    absltest.main()
