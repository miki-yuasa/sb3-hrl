"""Fused and CUDA-Graph-accelerated primal-dual optimization engine for ALLO."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch as th
from stable_baselines3.common import buffers

from .sampling import TransitionSampler

_METRIC_KEYS = (
    "loss/total",
    "loss/graph",
    "loss/dual",
    "loss/barrier",
    "diagnostics/barrier_coeff",
    "diagnostics/mean_constraint",
)


def create_allo_optimizer(
    feature_net: th.nn.Module,
    lr: float,
    device: th.device,
) -> th.optim.Optimizer:
    """Create a device-optimized Adam optimizer for the ALLO feature network."""
    is_cuda = th.cuda.is_available() and device.type == "cuda"
    try:
        if is_cuda:
            return th.optim.Adam(
                feature_net.parameters(), lr=lr, fused=True, capturable=True
            )
        return th.optim.Adam(feature_net.parameters(), lr=lr, foreach=True)
    except (RuntimeError, ValueError):
        return th.optim.Adam(feature_net.parameters(), lr=lr)


def _restore_param_opt_state(
    p_state: Mapping[str, object],
    prev_by_key: Mapping[str, th.Tensor] | None,
) -> None:
    """Restore one parameter's optimizer state tensors in-place."""
    for key, val in p_state.items():
        if not isinstance(val, th.Tensor):
            continue
        if prev_by_key is not None and key in prev_by_key:
            val.copy_(prev_by_key[key])
        else:
            val.zero_()


class AlloStepEngine:
    """Zero-sync ALLO step executor with optional CUDA Graph replay."""

    def __init__(
        self,
        *,
        feature_net: th.nn.Module,
        optimizer: th.optim.Optimizer,
        dual_variables: th.Tensor,
        dual_velocities: th.Tensor,
        barrier_coeffs: th.Tensor,
        representation_dim: int,
        grad_clip_norm: float,
        lr_duals: float,
        dual_momentum: float,
        dual_min: float,
        dual_max: float,
        lr_barrier_coeff: float,
        barrier_min: float,
        barrier_max: float,
        use_barrier_for_duals: bool,
        device: th.device,
        use_cuda_graph: bool = True,
    ) -> None:
        self._feature_net = feature_net
        self._optimizer = optimizer
        self._params = list(feature_net.parameters())
        self._dual_variables = dual_variables
        self._dual_velocities = dual_velocities
        self._barrier_coeffs = barrier_coeffs
        self._grad_clip_norm = float(grad_clip_norm)
        self._lr_duals = float(lr_duals)
        self._dual_momentum = float(dual_momentum)
        self._dual_min = float(dual_min)
        self._dual_max = float(dual_max)
        self._lr_barrier_coeff = float(lr_barrier_coeff)
        self._barrier_min = float(barrier_min)
        self._barrier_max = float(barrier_max)
        self._barrier_dual_scale = float(use_barrier_for_duals)
        self._device = device
        self._use_cuda_graph = bool(use_cuda_graph)

        self._identity = th.eye(
            representation_dim, dtype=th.float32, device=device
        )
        self._metrics_buf = th.zeros((6,), dtype=th.float32, device=device)
        self._cuda_graph: th.cuda.CUDAGraph | None = None
        self._static_states: th.Tensor | None = None
        self._captured_batch_size: int = 0
        self._graph_failed: bool = False

    def invalidate_graph(self) -> None:
        """Drop any captured CUDA Graph so future steps recapture cleanly."""
        self._cuda_graph = None
        self._static_states = None
        self._captured_batch_size = 0

    def _run_core_update(
        self,
        all_states: th.Tensor,
        batch_size: int,
        *,
        set_grad_to_none: bool,
        write_metrics: bool,
    ) -> None:
        """Execute one primal-dual-barrier update in-place on device."""
        self._optimizer.zero_grad(set_to_none=set_grad_to_none)
        phi_1, phi_2, phi_unc_1, phi_unc_2 = self._feature_net(
            all_states
        ).chunk(4, dim=0)

        inv_b = 1.0 / float(batch_size)
        diff = phi_1 - phi_2
        graph_loss = (diff * diff).sum() * inv_b

        m1 = th.mm(phi_unc_1.T, phi_unc_1.detach()) * inv_b
        m2 = th.mm(phi_unc_2.T, phi_unc_2.detach()) * inv_b
        e1 = th.tril(m1 - self._identity)
        e2 = th.tril(m2 - self._identity)
        e = 0.5 * (e1 + e2)
        e_quad = e1 * e2

        b_before = self._barrier_coeffs[0, 0].detach().clone()
        dual_loss = (self._dual_variables.detach() * e).sum()
        barrier_loss = b_before * e_quad.sum()
        total_loss = graph_loss + dual_loss + barrier_loss

        total_loss.backward()
        th.nn.utils.clip_grad_norm_(
            self._params, self._grad_clip_norm, foreach=True
        )
        self._optimizer.step()

        with th.no_grad():
            e_det = e.detach()
            eq_det = e_quad.detach()
            eff_lr = self._lr_duals * (
                1.0 + self._barrier_dual_scale * (b_before - 1.0)
            )
            proposed = th.clamp(
                self._dual_variables + eff_lr * e_det,
                min=self._dual_min,
                max=self._dual_max,
            )
            delta = proposed - self._dual_variables
            self._dual_velocities.mul_(self._dual_momentum).add_(delta)
            self._dual_variables.add_(self._dual_velocities).clamp_(
                min=self._dual_min, max=self._dual_max
            ).tril_()

            b_inc = self._lr_barrier_coeff * th.clamp_min(eq_det, 0.0).mean()
            self._barrier_coeffs.add_(b_inc).clamp_(
                min=self._barrier_min, max=self._barrier_max
            ).tril_()

            if write_metrics:
                self._metrics_buf[0] = total_loss.detach()
                self._metrics_buf[1] = graph_loss.detach()
                self._metrics_buf[2] = dual_loss.detach()
                self._metrics_buf[3] = barrier_loss.detach()
                self._metrics_buf[4] = b_before
                self._metrics_buf[5] = e_det.abs().mean()

    def _try_capture_graph(
        self, sample_states: th.Tensor, batch_size: int
    ) -> bool:
        """Capture ``_run_core_update`` into a CUDA Graph cleanly."""
        for group in self._optimizer.param_groups:
            group["capturable"] = True

        saved_params = [p.detach().clone() for p in self._params]
        saved_opt_by_param: dict[th.Tensor, dict[str, th.Tensor]] = {
            p: {
                k: v.detach().clone()
                for k, v in p_state.items()
                if isinstance(v, th.Tensor)
            }
            for p in self._params
            if (p_state := self._optimizer.state.get(p))
        }
        saved_state = (
            self._dual_variables.clone(),
            self._dual_velocities.clone(),
            self._barrier_coeffs.clone(),
        )
        static_states = sample_states.clone()

        try:
            side = th.cuda.Stream(device=self._device)
            cur = th.cuda.current_stream(device=self._device)
            side.wait_stream(cur)
            with th.cuda.stream(side):
                for _ in range(3):
                    self._run_core_update(
                        static_states,
                        batch_size,
                        set_grad_to_none=False,
                        write_metrics=True,
                    )
            cur.wait_stream(side)
            graph = th.cuda.CUDAGraph()
            with th.cuda.graph(graph, stream=side):
                self._run_core_update(
                    static_states,
                    batch_size,
                    set_grad_to_none=False,
                    write_metrics=True,
                )
            th.cuda.synchronize(self._device)
        except (RuntimeError, ValueError):
            self._restore_snapshot(
                saved_params, saved_opt_by_param, saved_state
            )
            self._graph_failed = True
            self.invalidate_graph()
            return False

        self._restore_snapshot(saved_params, saved_opt_by_param, saved_state)
        self._cuda_graph = graph
        self._static_states = static_states
        self._captured_batch_size = batch_size
        return True

    def _restore_snapshot(
        self,
        saved_params: Sequence[th.Tensor],
        saved_opt_by_param: Mapping[th.Tensor, Mapping[str, th.Tensor]],
        saved_state: tuple[th.Tensor, th.Tensor, th.Tensor],
    ) -> None:
        """Restore parameter, optimizer, dual, and barrier values in-place."""
        with th.no_grad():
            for p, saved_p in zip(self._params, saved_params, strict=True):
                p.copy_(saved_p)
                if p.grad is not None:
                    p.grad.zero_()
                p_state = self._optimizer.state.get(p)
                if p_state:
                    _restore_param_opt_state(p_state, saved_opt_by_param.get(p))
            self._dual_variables.copy_(saved_state[0])
            self._dual_velocities.copy_(saved_state[1])
            self._barrier_coeffs.copy_(saved_state[2])

    def step_on_states(
        self,
        all_states: th.Tensor,
        batch_size: int,
        *,
        allow_graph: bool,
        record_metrics: bool,
    ) -> dict[str, float]:
        """Run one ALLO update on an already-assembled ``(4B, D)`` tensor."""
        can_graph = (
            allow_graph
            and self._use_cuda_graph
            and not self._graph_failed
            and self._device.type == "cuda"
            and th.cuda.is_available()
        )
        if can_graph:
            if (
                self._cuda_graph is None
                or self._captured_batch_size != batch_size
            ):
                self._try_capture_graph(all_states, batch_size)
            if self._cuda_graph is not None and self._static_states is not None:
                if self._static_states.data_ptr() != all_states.data_ptr():
                    self._static_states.copy_(all_states)
                self._cuda_graph.replay()
                return self._read_metrics() if record_metrics else {}

        self._run_core_update(
            all_states,
            batch_size,
            set_grad_to_none=True,
            write_metrics=record_metrics,
        )
        return self._read_metrics() if record_metrics else {}

    def step(
        self,
        sampler: TransitionSampler,
        replay_buffer: buffers.ReplayBuffer,
        batch_size: int,
        *,
        record_metrics: bool,
    ) -> dict[str, float]:
        """Sample one 4-branch batch and run one ALLO optimization step."""
        gpu_ready = sampler.gpu_transitions is not None
        if (
            gpu_ready
            and self._cuda_graph is not None
            and self._static_states is not None
            and self._captured_batch_size == batch_size
        ):
            sampler.sample_concat_states(
                replay_buffer, batch_size, out=self._static_states
            )
            self._cuda_graph.replay()
            return self._read_metrics() if record_metrics else {}

        all_states = sampler.sample_concat_states(replay_buffer, batch_size)
        return self.step_on_states(
            all_states,
            batch_size,
            allow_graph=gpu_ready,
            record_metrics=record_metrics,
        )

    def _read_metrics(self) -> dict[str, float]:
        """Transfer all 6 diagnostic scalars in one 24-byte host sync."""
        vals = self._metrics_buf.tolist()
        return {
            key: float(val) for key, val in zip(_METRIC_KEYS, vals, strict=True)
        }
