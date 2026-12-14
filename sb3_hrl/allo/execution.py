"""Offline learning orchestration and callback wiring for ALLO."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from stable_baselines3.common import base_class, type_aliases

from .utils import ALLOProgressBarCallback

if TYPE_CHECKING:
    from .allo import ALLO


def init_allo_callback(
    model: ALLO,
    callback: type_aliases.MaybeCallback,
    progress_bar: bool = False,
) -> base_class.BaseCallback:
    """Normalize callbacks and optionally attach progress bar tracking."""
    if isinstance(callback, list):
        callback = base_class.CallbackList(callback)
    if not isinstance(callback, base_class.BaseCallback):
        callback = base_class.ConvertCallback(callback)
    if progress_bar:
        callback = base_class.CallbackList(
            [callback, ALLOProgressBarCallback()]
        )
    callback.init_callback(model)
    return callback


def _run_epoch_gradient_steps(
    model: ALLO,
    *,
    should_record: bool,
    should_log: bool,
    prev_by_key: Mapping[str, float],
) -> dict[str, float]:
    """Run ``model.gradient_steps`` updates and record logger values."""
    stat_by_key = dict(prev_by_key)
    for _ in range(model.gradient_steps):
        step_by_key = model.train_step(record_metrics=should_record)
        if not step_by_key:
            continue
        stat_by_key = step_by_key
        if should_log:
            for key, val in stat_by_key.items():
                model.logger.record(key, val)
    return stat_by_key


def execute_allo_learn(
    model: ALLO,
    *,
    total_timesteps: int,
    callback: type_aliases.MaybeCallback,
    log_interval: int,
    tb_log_name: str,
    reset_num_timesteps: bool,
    progress_bar: bool,
) -> ALLO:
    """Validate buffer readiness and execute the offline ALLO epoch loop."""
    if total_timesteps <= 0:
        raise ValueError("total_timesteps must be a positive integer.")

    if not model.replay_buffer.full:
        if not model.auto_collect_if_needed:
            raise RuntimeError(
                "Replay buffer must be pre-filled before offline training. "
                "Call `collect_random_transitions()` first or set "
                "`auto_collect_if_needed=True`."
            )
        missing = (
            int(model.replay_buffer.buffer_size) - model.replay_buffer.size()
        )
        if missing > 0:
            model.collect_random_transitions(
                num_steps=missing, progress_bar=progress_bar
            )

    if (
        model._sampler.gpu_transitions is None
        and model.replay_buffer.size() > 0
    ):
        model._setup_gpu_buffer()

    total_epochs = int(total_timesteps)
    total_timesteps, cb = model._setup_learn(
        total_timesteps=total_epochs,
        callback=callback,
        reset_num_timesteps=reset_num_timesteps,
        tb_log_name=tb_log_name,
        progress_bar=progress_bar,
    )
    min_slots = max(model.batch_size, model.pair_horizon + 1)
    if model.replay_buffer.size() < min_slots:
        raise RuntimeError(
            f"Not enough replay data ({model.replay_buffer.size()}); "
            f"need at least {min_slots} slots."
        )

    record_every = min(max(log_interval, 1), 100)
    stat_by_key: dict[str, float] = {}
    locals_by_name: dict[str, Any] = {
        "self": model,
        "total_timesteps": total_timesteps,
        "total_epochs": total_epochs,
        "log_interval": log_interval,
        "iteration": 0,
        "should_record": False,
        "stats": stat_by_key,
    }
    cb.on_training_start(locals_by_name, globals())

    for iteration in range(1, total_epochs + 1):
        should_log = log_interval > 0 and iteration % log_interval == 0
        should_record = (
            (record_every > 0 and iteration % record_every == 0)
            or iteration == 1
            or iteration == total_epochs
        )
        stat_by_key = _run_epoch_gradient_steps(
            model,
            should_record=should_record,
            should_log=should_log,
            prev_by_key=stat_by_key,
        )

        model.num_timesteps += 1
        model._update_current_progress_remaining(
            model.num_timesteps, total_timesteps
        )
        if should_log:
            model.logger.record(
                "time/iterations", iteration, exclude="tensorboard"
            )
            model.logger.dump(step=model.num_timesteps)

        locals_by_name["iteration"] = iteration
        locals_by_name["should_record"] = should_record
        locals_by_name["stats"] = stat_by_key
        cb.update_locals(locals_by_name)
        if not cb.on_step():
            break

    cb.on_training_end()
    return model
