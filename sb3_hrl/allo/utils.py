"""Utility callbacks and helpers for ALLO training."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common import callbacks, vec_env
from tqdm.rich import tqdm

_EVAL_PASSTHROUGH_KEYS = frozenset(
    {
        "callback_on_new_best",
        "callback_after_eval",
        "n_eval_episodes",
        "deterministic",
        "render",
        "warn",
    }
)


class _DummyLossEvalEnv(gym.Env[np.ndarray, int]):
    """Minimal dummy environment for LossEvalCallback."""

    def __init__(self) -> None:
        super().__init__()
        self.action_space = spaces.Discrete(1)
        self.observation_space = spaces.Box(
            -1.0, 1.0, shape=(1,), dtype=np.float32
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        del options
        return np.zeros((1,), dtype=np.float32), {}

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        del action
        return np.zeros((1,), dtype=np.float32), 0.0, True, False, {}


class ALLOProgressBarCallback(callbacks.BaseCallback):
    """Progress bar callback tracking offline ALLO optimization epochs."""

    pbar: tqdm

    def __init__(self) -> None:
        super().__init__()
        if tqdm is None:
            raise ImportError(
                "Install tqdm and rich to use ALLOProgressBarCallback: "
                "`pip install stable-baselines3[extra]`"
            )

    def _on_training_start(self) -> None:
        total_steps = int(self.locals["total_timesteps"])
        current_steps = int(self.model.num_timesteps)
        self.pbar = tqdm(
            total=max(total_steps - current_steps, 0), mininterval=0.25
        )

    def _on_step(self) -> bool:
        self.pbar.update(1)
        return True

    def _on_training_end(self) -> None:
        self.pbar.refresh()
        self.pbar.close()


class LossEvalCallback(callbacks.EvalCallback):
    """Evaluation callback tracking ALLO loss and saving best checkpoints."""

    def __init__(
        self,
        eval_env: Any = None,
        best_model_save_path: str | pathlib.Path | None = None,
        log_path: str | pathlib.Path | None = None,
        eval_freq: int = 10_000,
        metric: str = "loss/total",
        verbose: int = 1,
        **kwargs: Any,
    ) -> None:
        if eval_env is None:
            eval_env = vec_env.DummyVecEnv([_DummyLossEvalEnv])
        forwarded = {
            k: v for k, v in kwargs.items() if k in _EVAL_PASSTHROUGH_KEYS
        }
        super().__init__(
            eval_env=eval_env,
            best_model_save_path=(
                str(best_model_save_path)
                if best_model_save_path is not None
                else None
            ),
            log_path=str(log_path) if log_path is not None else None,
            eval_freq=eval_freq,
            verbose=verbose,
            **forwarded,
        )
        self.loss_best_model_save_path = (
            pathlib.Path(best_model_save_path)
            if best_model_save_path is not None
            else None
        )
        self.loss_log_path = (
            pathlib.Path(log_path) if log_path is not None else None
        )
        self.metric = str(metric)
        self.best_loss = float("inf")
        self.last_eval_timesteps = 0
        self.eval_idx = 0
        self._recent_losses: list[float] = []
        self._evaluations_timesteps: list[int] = []
        self._evaluations_losses: list[float] = []

    def _extract_metric(self) -> float | None:
        """Extract current loss scalar from loop locals or model logger."""
        stats = self.locals.get("stats")
        if isinstance(stats, dict) and self.metric in stats:
            try:
                return float(stats[self.metric])
            except (TypeError, ValueError):
                pass

        if "_logger" in self.model.__dict__:
            val_by_name = self.model.logger.name_to_value
            if self.metric in val_by_name:
                try:
                    return float(val_by_name[self.metric])
                except (TypeError, ValueError):
                    pass
        return None

    def _should_eval(self) -> bool:
        """Return whether an evaluation check should run on this step."""
        if self.eval_freq <= 0:
            return False
        timestep_triggered = (
            self.num_timesteps > 0
            and (self.num_timesteps - self.last_eval_timesteps)
            >= self.eval_freq
        )
        call_triggered = self.n_calls > 0 and self.n_calls % self.eval_freq == 0
        return timestep_triggered or call_triggered

    def _evaluate_and_save(self, loss_val: float) -> None:
        """Record evaluation loss, update best score, and persist artifacts."""
        self.last_eval_timesteps = self.num_timesteps
        self.eval_idx += 1
        self._evaluations_timesteps.append(self.num_timesteps)
        self._evaluations_losses.append(loss_val)

        if "_logger" in self.model.__dict__:
            self.logger.record("eval/loss", loss_val)
            self.logger.record("eval/best_loss", min(self.best_loss, loss_val))

        if loss_val < self.best_loss:
            if self.verbose >= 1:
                print(
                    f"[Eval Step {self.num_timesteps}] New best {self.metric}: "
                    f"{loss_val:.6f} (previous: {self.best_loss:.6f})"
                )
            self.best_loss = loss_val
            if self.loss_best_model_save_path is not None:
                self.loss_best_model_save_path.mkdir(
                    parents=True, exist_ok=True
                )
                save_dest = self.loss_best_model_save_path / "best_model"
                self.model.save(str(save_dest))
                if self.verbose >= 1:
                    print(f"Saved new best model to {save_dest}.zip")

        if self.loss_log_path is not None:
            self.loss_log_path.mkdir(parents=True, exist_ok=True)
            np.savez(
                self.loss_log_path / "evaluations.npz",
                timesteps=np.asarray(
                    self._evaluations_timesteps, dtype=np.int64
                ),
                losses=np.asarray(self._evaluations_losses, dtype=np.float32),
            )

    def _on_step(self) -> bool:
        should_record = self.locals.get("should_record")
        if should_record is None or bool(should_record):
            loss_val = self._extract_metric()
            if loss_val is not None and not math.isnan(loss_val):
                self._recent_losses.append(loss_val)

        if self._should_eval():
            if self._recent_losses:
                current_loss = float(np.mean(self._recent_losses))
                self._recent_losses.clear()
            else:
                loss_now = self._extract_metric()
                current_loss = (
                    loss_now if loss_now is not None else float("inf")
                )
            self._evaluate_and_save(current_loss)
        return True

    def _on_training_end(self) -> None:
        if self._recent_losses:
            final_loss = float(np.mean(self._recent_losses))
            self._recent_losses.clear()
            self._evaluate_and_save(final_loss)


class ALLOCheckpointCallback(callbacks.CheckpointCallback):
    """Checkpoint callback guaranteeing end-of-training preservation."""

    def __init__(
        self,
        save_freq: int,
        save_path: str | pathlib.Path,
        name_prefix: str = "ckpt",
        save_replay_buffer: bool = False,
        save_vecnormalize: bool = False,
        save_on_training_end: bool = True,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            save_freq=save_freq,
            save_path=str(save_path),
            name_prefix=name_prefix,
            save_replay_buffer=save_replay_buffer,
            save_vecnormalize=save_vecnormalize,
            verbose=verbose,
        )
        self.save_on_training_end = bool(save_on_training_end)

    def _on_training_end(self) -> None:
        if not self.save_on_training_end or self.save_path is None:
            return
        checkpoint_file = self._checkpoint_path(extension="zip")
        try:
            with pathlib.Path(checkpoint_file).open("rb"):
                return
        except FileNotFoundError:
            self.model.save(checkpoint_file)
            if self.verbose >= 1:
                print(f"Saved end-of-training checkpoint to {checkpoint_file}")


__all__ = [
    "ALLOCheckpointCallback",
    "ALLOProgressBarCallback",
    "LossEvalCallback",
]
