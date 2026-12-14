
from __future__ import annotations

import math
import time
import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Hashable

import numpy as np
import torch

import data_handling as data
from model import ARCHITECTURE_VERSION, FILM_PARAMETERIZATION, build_model


@dataclass(frozen=True)
class InferenceProfile:
    input_rows: int
    active_rows: int
    scheduled_rows: int
    evaluated_rows: int
    state_transfer_ms: float
    selection_ms: float
    feature_construction_ms: float
    model_forward_ms: float
    mask_scatter_ms: float
    total_ms: float


def add_result_arguments(parser):
    """Add optional production-result flags to a tracer ArgumentParser."""
    group = parser.add_argument_group("optional inference results")
    group.add_argument("--save-results", action="store_true",
                       help="write an aggregate inference summary after tracing")
    group.add_argument("--profile-inference", action="store_true",
                       help="synchronize and collect per-stage inference timings")
    group.add_argument("--profile-flops", action="store_true",
                       help="count executed model FLOPs and nonlinear operations")
    group.add_argument("--save-probabilities", action="store_true",
                       help="copy and save evaluated probabilities (slow and memory intensive)")
    group.add_argument("--generate-plots", action="store_true",
                       help="generate timing/probability plots after tracing")
    group.add_argument("--results-path", default=None,
                       help="result directory (default: inference_results when output is enabled)")
    return parser


def result_options_from_args(args) -> dict:
    """Translate parsed tracer arguments into ``TerminationInference`` options."""
    return {
        "save_results": bool(getattr(args, "save_results", False)),
        "profile_inference": bool(getattr(args, "profile_inference", False)),
        "profile_flops": bool(getattr(args, "profile_flops", False)),
        "save_probabilities": bool(getattr(args, "save_probabilities", False)),
        "generate_plots": bool(getattr(args, "generate_plots", False)),
        "results_path": getattr(args, "results_path", None),
    }


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _checkpoint_arguments(saved: dict) -> SimpleNamespace:
    defaults = {
        "width": 32,
        "blocks": 1,
        "block_type": "mlp",
        "set_width": 16,
        "context_width": 0,
        "pooled_width": 0,
        "conditioning": "film",
        "max_obstacle_objects": 8,
        "max_receiver_objects": 8,
        "fourier_bands": 5,
        "fourier_scale": 2.0,
    }
    defaults.update({key: saved[key] for key in defaults if key in saved})
    return SimpleNamespace(**defaults)


def load_checkpoint_model(checkpoint_path, device="cuda", compile_model=False):
    """Load the checkpoint without importing the training/evaluation program."""
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA inference was requested but CUDA is unavailable")
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    if checkpoint.get("model_family") != "fast_object_resmlp":
        raise ValueError("checkpoint model_family is not fast_object_resmlp")
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError(
            f"checkpoint architecture {checkpoint.get('architecture_version')!r} does not match "
            f"Main Architecture {ARCHITECTURE_VERSION!r}; retrain the Main Architecture and select a new threshold"
        )
    if checkpoint.get("feature_version") != data.OBJECT_FEATURE_VERSION:
        raise ValueError(
            f"feature version {checkpoint.get('feature_version')!r} does not match "
            f"{data.OBJECT_FEATURE_VERSION!r}"
        )
    saved_config = checkpoint.get("config", {})
    args = _checkpoint_arguments(saved_config)
    expected_film = FILM_PARAMETERIZATION if args.conditioning == "film" else None
    if checkpoint.get("film_parameterization") != expected_film:
        raise ValueError("checkpoint conditioning/FiLM metadata is incompatible")

    model = build_model(
        checkpoint["statistics"],
        width=args.width,
        blocks=args.blocks,
        block_type=args.block_type,
        set_width=args.set_width,
        context_width=(args.context_width or None),
        pooled_width=(args.pooled_width or None),
        conditioning=args.conditioning,
        object_feature_width=len(data.OBJECT_FEATURE_NAMES),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    model.requires_grad_(False)
    if compile_model:
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is unavailable in this PyTorch build")
        model = torch.compile(model, mode="reduce-overhead", fullgraph=True)
    return model, args, checkpoint


class TerminationInference:
    """Reusable GPU-resident photon termination engine.

    ``state`` is ``[N,6]`` with xyz position followed by xyz direction.
    ``state_index`` may be one shared integer or one integer per ray. The
    returned Boolean mask remains on ``device`` and no result file is written.

    The historical policy is reproduced with ``first_decision_state=1`` and
    ``decision_stride=1``. Larger values reduce model calls but must be measured
    end to end because they also reduce termination opportunities.
    """

    def __init__(
        self,
        checkpoint_path,
        threshold: float,
        *,
        device="cuda",
        first_decision_state: int = 4,
        decision_stride: int = 8,
        max_batch_size: int = 131072,
        compile_model: bool = False,
        amp: bool = False,
        save_results: bool = False,
        profile_inference: bool = False,
        profile_flops: bool = False,
        save_probabilities: bool = False,
        generate_plots: bool = False,
        results_path=None,
    ) -> None:
        if not 0.0 < float(threshold) < 1.0:
            raise ValueError("threshold must be strictly between zero and one")
        if first_decision_state < 0 or decision_stride < 1 or max_batch_size < 1:
            raise ValueError("invalid decision schedule or batch size")
        if profile_flops and compile_model:
            raise ValueError("--profile-flops cannot be combined with --compile-model")
        self.device = torch.device(device)
        self.model, self.args, self.checkpoint = load_checkpoint_model(
            checkpoint_path, self.device, compile_model
        )
        self.threshold = float(threshold)
        self.threshold_logit = math.log(self.threshold / (1.0 - self.threshold))
        self.first_decision_state = int(first_decision_state)
        self.decision_stride = int(decision_stride)
        self.max_batch_size = int(max_batch_size)
        self.amp = bool(amp)
        self._scenes: dict[Hashable, data.SceneGeometry] = {}
        self.save_results = bool(save_results)
        self.profile_inference = bool(profile_inference or generate_plots)
        self.profile_flops = bool(profile_flops)
        self.save_probabilities = bool(save_probabilities)
        self.generate_plots = bool(generate_plots)
        self.results_path = Path(results_path or "inference_results")
        self._collect_results = (
            self.save_results or self.profile_inference
            or self.profile_flops or self.save_probabilities or self.generate_plots
        )
        self._calls: list[dict] = []
        self._probability_chunks: list[dict] = []
        self._flop_handles = []
        self._operation_counts = {
            "model_forward_calls": 0,
            "dense_linear_flops": 0,
            "silu_evaluations": 0,
            "layernorm_elements": 0,
            "layernorm_rows": 0,
            "normalization_and_mask_ops": 0,
            "film_ops": 0,
            "residual_ops": 0,
            "pooling_arithmetic_ops": 0,
            "pooling_max_comparisons": 0,
        }
        if self.profile_flops:
            self._install_operation_counter()

    def _install_operation_counter(self) -> None:
        """Count operations executed by the uncompiled inference model.

        Dense layers use the standard convention that a multiply-add is two
        FLOPs. Nonlinear and reduction operations are retained separately
        because exp, sqrt, division, and comparisons are not equivalent to an
        add or multiply on real hardware.
        """
        model = self.model
        counts = self._operation_counts

        def count_linear(layer, inputs, output):
            # Each output value contains ``in_features`` multiplies and adds.
            counts["dense_linear_flops"] += (
                2 * int(output.numel()) * int(layer.in_features)
            )

        for layer in model.modules():
            if isinstance(layer, torch.nn.Linear):
                self._flop_handles.append(layer.register_forward_hook(count_linear))

        def count_auxiliary_operations(module, inputs):
            batch = inputs[0]
            rows = int(batch["ray"].shape[0])
            receiver_objects = int(batch["receiver"].shape[1])
            obstacle_objects = int(batch["obstacle"].shape[1])
            width = int(module.fusion.out_features)
            context_width = int(module.context_encoder.input.out_features)
            set_width = int(module.receiver_set.shared[0].out_features)
            block_count = len(module.blocks)

            # Object encoders have two nn.SiLU operations per object. Branch
            # encoders have two functional SiLUs, fusion has one, and every
            # residual block has either one MLP or one SwiGLU gate activation.
            silu = 2 * rows * set_width * (receiver_objects + obstacle_objects)
            silu += 2 * rows * (width + context_width)
            silu += rows * width
            for block in module.blocks:
                projected_width = int(block.input.out_features)
                silu += rows * (projected_width // 2 if block.gated else projected_width)
            counts["silu_evaluations"] += silu

            # One LayerNorm in each branch encoder and one in each block.
            counts["layernorm_elements"] += rows * (
                width + context_width + block_count * width
            )
            counts["layernorm_rows"] += rows * (2 + block_count)

            # (x - mean) / std costs two arithmetic operations per element;
            # receiver and obstacle normalization are followed by mask multiplies.
            normalized_elements = sum(int(batch[key].numel()) for key in (
                "ray", "context", "receiver", "obstacle"
            ))
            object_elements = int(batch["receiver"].numel()) + int(batch["obstacle"].numel())
            counts["normalization_and_mask_ops"] += 2 * normalized_elements + object_elements

            # gamma * normalized + beta, followed by each block residual add.
            if getattr(module, "conditioning", "film") == "film":
                counts["film_ops"] += 2 * rows * width * block_count
            counts["residual_ops"] += 2 * rows * (width + context_width)
            counts["residual_ops"] += rows * width * block_count

            # Masked mean pooling: mask multiplication, reduction and division.
            for objects in (receiver_objects, obstacle_objects):
                reduction = max(objects - 1, 0)
                counts["pooling_arithmetic_ops"] += rows * (
                    objects * set_width
                    + reduction * set_width
                    + set_width
                    + reduction
                )
                counts["pooling_max_comparisons"] += rows * reduction * set_width

            counts["model_forward_calls"] += 1

        self._flop_handles.append(
            model.register_forward_pre_hook(count_auxiliary_operations)
        )

    def register_scene(self, scene_id: Hashable, record: dict) -> None:
        """Precompute and retain the scene-static tensors once."""
        self._scenes[scene_id] = data.build_inference_geometry(record, self.args, self.device)

    def remove_scene(self, scene_id: Hashable) -> None:
        self._scenes.pop(scene_id, None)

    @staticmethod
    def _state_index_label(state_index):
        return int(state_index) if isinstance(state_index, (int, np.integer)) else "per_ray"

    def _record_call(self, scene_id, state_index, details, terminated, probabilities=None, rows=None):
        if not self._collect_results:
            return
        call_index = len(self._calls)
        row = {
            "call_index": call_index,
            "scene_id": str(scene_id),
            "state_index": self._state_index_label(state_index),
            "terminated_rows": int(terminated),
        }
        if details is not None:
            row.update(asdict(details))
        self._calls.append(row)
        if probabilities is not None:
            self._probability_chunks.append({
                "call_index": np.full(len(probabilities), call_index, dtype=np.int32),
                "row_index": np.asarray(rows, dtype=np.int64),
                "probability": np.asarray(probabilities, dtype=np.float32),
            })

    def _eligible_mask(self, count, state_index, active_mask=None):
        if active_mask is None:
            eligible = torch.ones(count, dtype=torch.bool, device=self.device)
        else:
            eligible = torch.as_tensor(active_mask, dtype=torch.bool, device=self.device)
            if eligible.ndim != 1 or eligible.numel() != count:
                raise ValueError("active_mask must contain one value per state row")

        if isinstance(state_index, (int, np.integer)):
            state_index = int(state_index)
            scheduled = (
                state_index >= self.first_decision_state
                and (state_index - self.first_decision_state) % self.decision_stride == 0
            )
            return eligible if scheduled else torch.zeros_like(eligible)

        indices = torch.as_tensor(state_index, dtype=torch.int64, device=self.device)
        if indices.ndim != 1 or indices.numel() != count:
            raise ValueError("state_index must be scalar or contain one value per state row")
        scheduled = indices >= self.first_decision_state
        scheduled &= (indices - self.first_decision_state).remainder(self.decision_stride) == 0
        return eligible & scheduled

    def _scheduled_scalar(self, state_index) -> bool | None:
        if not isinstance(state_index, (int, np.integer)):
            return None
        state_index = int(state_index)
        return (
            state_index >= self.first_decision_state
            and (state_index - self.first_decision_state) % self.decision_stride == 0
        )

    def _production_prediction(
        self, state, geometry, state_index, active_mask, scalar_schedule
    ) -> torch.Tensor:
        """Minimal production path with no timing or result bookkeeping.

        A live tracer should pass an already compacted GPU tensor and a shared
        scheduled state index. That common case avoids index construction,
        CPU/GPU synchronization, probability copies, timers, and dataclasses.
        The more general masked path remains available for callers that cannot
        compact active rays before invoking the policy.
        """
        if torch.is_tensor(state):
            state_tensor = state.to(
                self.device, dtype=torch.float32, non_blocking=True
            )
        else:
            state_tensor = torch.as_tensor(
                np.ascontiguousarray(state), dtype=torch.float32, device=self.device
            )
        if state_tensor.ndim != 2 or state_tensor.shape[1] != 6:
            raise ValueError(f"state must have shape [N,6], got {tuple(state_tensor.shape)}")

        contiguous = scalar_schedule is True and active_mask is None
        if contiguous:
            # Return model decisions directly. For the usual single large
            # batch this avoids allocating and scattering into another mask.
            chunks = []
            with torch.inference_mode():
                for start in range(0, len(state_tensor), self.max_batch_size):
                    selected_state = state_tensor[start:start + self.max_batch_size]
                    batch = data.batch_from_state_tensor(selected_state, geometry, self.args)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16,
                        enabled=self.amp and self.device.type == "cuda",
                    ):
                        logits = self.model(batch)
                    chunks.append(logits.float() < self.threshold_logit)
            if not chunks:
                return torch.empty(0, dtype=torch.bool, device=self.device)
            return chunks[0] if len(chunks) == 1 else torch.cat(chunks)

        # Per-row schedules and un-compacted active masks require an index and
        # scatter. They are supported, but the compact contiguous API above is
        # the intended high-throughput tracer integration.
        output = torch.zeros(len(state_tensor), dtype=torch.bool, device=self.device)
        eligible = self._eligible_mask(len(state_tensor), state_index, active_mask)
        selected = torch.nonzero(eligible, as_tuple=False).squeeze(1)
        evaluated_rows = selected.numel()
        with torch.inference_mode():
            for start in range(0, evaluated_rows, self.max_batch_size):
                rows = selected[start:start + self.max_batch_size]
                selected_state = state_tensor.index_select(0, rows)
                batch = data.batch_from_state_tensor(selected_state, geometry, self.args)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.amp and self.device.type == "cuda",
                ):
                    logits = self.model(batch)
                output[rows] = logits.float() < self.threshold_logit
        return output

    def predict_termination_mask(
        self,
        state,
        scene_id: Hashable,
        state_index,
        active_mask=None,
        *,
        profile: bool = False,
    ):
        """Return a same-device Boolean termination mask.

        When ``profile`` is false (the production default), the function does
        not synchronize the GPU. With profiling enabled it returns
        ``(mask, InferenceProfile)`` and synchronizes around timing sections.
        """
        if scene_id not in self._scenes:
            raise KeyError(f"scene {scene_id!r} has not been registered")
        geometry = self._scenes[scene_id]
        requested_profile = bool(profile)
        measure_profile = requested_profile or self.profile_inference
        scalar_schedule = self._scheduled_scalar(state_index)
        input_count = len(state)
        # Fastest bypass: a shared unscheduled state never touches model input
        # memory and never launches feature/model kernels.
        if scalar_schedule is False:
            output = torch.zeros(input_count, dtype=torch.bool, device=self.device)
            if not self._collect_results and not requested_profile:
                return output
            details = InferenceProfile(
                input_rows=input_count,
                active_rows=input_count if active_mask is None else int(torch.as_tensor(active_mask,dtype=torch.bool).sum()),
                scheduled_rows=0,
                evaluated_rows=0,
                state_transfer_ms=0.0,
                selection_ms=0.0,
                feature_construction_ms=0.0,
                model_forward_ms=0.0,
                mask_scatter_ms=0.0,
                total_ms=0.0,
            )
            self._record_call(scene_id, state_index, details if measure_profile else None, 0)
            if not requested_profile:
                return output
            return output, details

        # Production inference uses a separate lean path. Diagnostic features
        # are opt-in and never add timers, synchronizations, file output, FLOP
        # hooks, or probability copies to the default tracer call.
        if not self._collect_results and not requested_profile:
            return self._production_prediction(
                state, geometry, state_index, active_mask, scalar_schedule
            )

        started = time.perf_counter()
        if measure_profile:
            _synchronize(self.device)
            started = time.perf_counter()

        transfer_started = time.perf_counter()
        if torch.is_tensor(state):
            state_tensor = state.to(self.device, dtype=torch.float32, non_blocking=True)
        else:
            state_tensor = torch.as_tensor(
                np.ascontiguousarray(state), dtype=torch.float32, device=self.device
            )
        if state_tensor.ndim != 2 or state_tensor.shape[1] != 6:
            raise ValueError(f"state must have shape [N,6], got {tuple(state_tensor.shape)}")
        if measure_profile:
            _synchronize(self.device)
        transfer_done = time.perf_counter()

        selection_started = transfer_done
        output = torch.zeros(len(state_tensor), dtype=torch.bool, device=self.device)
        contiguous = scalar_schedule is True and active_mask is None
        if contiguous:
            # The tracer should normally pass its already compacted active-ray
            # buffer this way. Avoiding nonzero/boolean compaction also avoids
            # a CUDA host synchronization caused by a dynamic output shape.
            eligible = None
            selected = None
            evaluated_rows = len(state_tensor)
        else:
            eligible = self._eligible_mask(len(state_tensor), state_index, active_mask)
            selected = torch.nonzero(eligible, as_tuple=False).squeeze(1)
            evaluated_rows = selected.numel()
        if measure_profile:
            _synchronize(self.device)
        selection_done = time.perf_counter()

        feature_seconds = 0.0
        forward_seconds = 0.0
        scatter_seconds = 0.0
        saved_probabilities=[]
        saved_rows=[]
        with torch.inference_mode():
            for start in range(0, evaluated_rows, self.max_batch_size):
                stop = min(start + self.max_batch_size, evaluated_rows)
                rows = None if contiguous else selected[start:stop]
                feature_started = time.perf_counter()
                selected_state = state_tensor[start:stop] if contiguous else state_tensor.index_select(0, rows)
                batch = data.batch_from_state_tensor(selected_state, geometry, self.args)
                if measure_profile:
                    _synchronize(self.device)
                feature_done = time.perf_counter()

                forward_started = feature_done
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.amp and self.device.type == "cuda",
                ):
                    logits = self.model(batch)
                if measure_profile:
                    _synchronize(self.device)
                forward_done = time.perf_counter()

                scatter_started = forward_done
                killed = logits.float() < self.threshold_logit
                if self.save_probabilities and self._collect_results:
                    saved_probabilities.append(torch.sigmoid(logits.float()).cpu().numpy())
                    if contiguous:
                        saved_rows.append(np.arange(start, stop, dtype=np.int64))
                    else:
                        saved_rows.append(rows.cpu().numpy())
                if contiguous:
                    output[start:stop] = killed
                else:
                    output[rows] = killed
                if measure_profile:
                    _synchronize(self.device)
                scatter_done = time.perf_counter()
                feature_seconds += feature_done - feature_started
                forward_seconds += forward_done - forward_started
                scatter_seconds += scatter_done - scatter_started

        finished = time.perf_counter()
        active_rows = int(torch.as_tensor(active_mask, dtype=torch.bool).sum()) if active_mask is not None else len(state_tensor)
        details = InferenceProfile(
            input_rows=len(state_tensor),
            active_rows=active_rows,
            scheduled_rows=evaluated_rows if eligible is None else int(eligible.sum().item()),
            evaluated_rows=evaluated_rows,
            state_transfer_ms=1000.0 * (transfer_done - transfer_started),
            selection_ms=1000.0 * (selection_done - selection_started),
            feature_construction_ms=1000.0 * feature_seconds,
            model_forward_ms=1000.0 * forward_seconds,
            mask_scatter_ms=1000.0 * scatter_seconds,
            total_ms=1000.0 * (finished - started),
        )
        probabilities=np.concatenate(saved_probabilities) if saved_probabilities else None
        probability_rows=np.concatenate(saved_rows) if saved_rows else None
        terminated=int(output.sum().item()) if self._collect_results else 0
        record_details = details if measure_profile else InferenceProfile(
            input_rows=len(state_tensor),
            active_rows=active_rows,
            scheduled_rows=evaluated_rows if eligible is None else int(eligible.sum().item()),
            evaluated_rows=evaluated_rows,
            state_transfer_ms=0.0,
            selection_ms=0.0,
            feature_construction_ms=0.0,
            model_forward_ms=0.0,
            mask_scatter_ms=0.0,
            total_ms=0.0,
        )
        self._record_call(
            scene_id, state_index, record_details if self._collect_results else None, terminated,
            probabilities, probability_rows,
        )
        return (output, details) if requested_profile else output

    def warmup(self, scene_id: Hashable, state, state_index=None, repeats=3) -> None:
        """Warm kernels/optional compilation without writing or copying results."""
        if state_index is None:
            state_index = self.first_decision_state
        collect = self._collect_results
        profile_inference = self.profile_inference
        self._collect_results = False
        self.profile_inference = False
        try:
            for _ in range(max(1, int(repeats))):
                self.predict_termination_mask(state, scene_id, state_index)
        finally:
            self._collect_results = collect
            self.profile_inference = profile_inference
        _synchronize(self.device)

    def finalize_results(self):
        """Write explicitly requested results after tracing has finished.

        This method is a no-op when no result option was enabled. It never runs
        automatically, so file I/O and plotting cannot enter the hot path.
        """
        if not self._collect_results:
            return []
        import json

        self.results_path.mkdir(parents=True, exist_ok=True)
        written=[]
        summary = {
            "checkpoint_model_family": self.checkpoint.get("model_family"),
            "threshold": self.threshold,
            "first_decision_state": self.first_decision_state,
            "decision_stride": self.decision_stride,
            "max_batch_size": self.max_batch_size,
            "amp": self.amp,
            "calls": self._calls,
            "totals": {
                "calls": len(self._calls),
                "input_rows": int(sum(row.get("input_rows",0) for row in self._calls)),
                "evaluated_rows": int(sum(row.get("evaluated_rows",0) for row in self._calls)),
                "terminated_rows": int(sum(row.get("terminated_rows",0) for row in self._calls)),
                "total_profiled_ms": float(sum(row.get("total_ms",0.0) for row in self._calls)),
            },
        }
        if self.save_results or self.generate_plots:
            path=self.results_path/"inference_summary.json"
            path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
            written.append(path)

        probability_values=None
        if self.save_probabilities:
            probability_values=(
                np.concatenate([chunk["probability"] for chunk in self._probability_chunks])
                if self._probability_chunks else np.empty(0,np.float32)
            )
            path=self.results_path/"inference_probabilities.npz"
            np.savez_compressed(
                path,
                call_index=np.concatenate([chunk["call_index"] for chunk in self._probability_chunks]) if self._probability_chunks else np.empty(0,np.int32),
                row_index=np.concatenate([chunk["row_index"] for chunk in self._probability_chunks]) if self._probability_chunks else np.empty(0,np.int64),
                probability=probability_values,
            )
            written.append(path)

        if self.generate_plots:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
            except ImportError as error:
                raise RuntimeError("--generate-plots requires matplotlib") from error
            profiled=[row for row in self._calls if "model_forward_ms" in row]
            if profiled:
                labels=[str(row["call_index"]) for row in profiled]
                feature=np.asarray([row["feature_construction_ms"] for row in profiled])
                forward=np.asarray([row["model_forward_ms"] for row in profiled])
                scatter=np.asarray([row["mask_scatter_ms"] for row in profiled])
                figure,axis=plt.subplots(figsize=(8,4.5))
                axis.bar(labels,feature,label="Features")
                axis.bar(labels,forward,bottom=feature,label="Model forward")
                axis.bar(labels,scatter,bottom=feature+forward,label="Mask")
                axis.set(xlabel="Inference call",ylabel="Time (ms)",title="Inference timing")
                axis.legend(); figure.tight_layout()
                path=self.results_path/"inference_timing.png"
                figure.savefig(path,dpi=180); plt.close(figure); written.append(path)
            if probability_values is not None and len(probability_values):
                figure,axis=plt.subplots(figsize=(7,4.5))
                axis.hist(probability_values,bins=100)
                axis.axvline(self.threshold,color="red",linestyle="--",label="Threshold")
                axis.set(xlabel="Predicted receiver-hit probability",ylabel="Evaluated rays",title="Inference probabilities")
                axis.legend(); figure.tight_layout()
                path=self.results_path/"inference_probability_histogram.png"
                figure.savefig(path,dpi=180); plt.close(figure); written.append(path)
        return written


def _choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device=torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA inference was requested but CUDA is unavailable")
    return device


def dataset_arguments(argv=None):
    """Arguments for selective replay of an OceanPhoton dataset."""
    parser=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--root",required=True,help="OceanPhoton dataset root")
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--threshold",type=float,required=True)
    parser.add_argument("--threshold-budget",type=float,default=.01,
                        help="validation power-loss budget associated with the fixed threshold")
    parser.add_argument("--out",default="runs/selective_inference")
    parser.add_argument("--cache-dir",default=None)
    parser.add_argument("--phase",default="all")
    parser.add_argument("--include-groups",default="")
    parser.add_argument("--max-domains",type=int,default=0)
    parser.add_argument("--max-rays-per-scene",type=int,default=0)
    parser.add_argument("--rebuild-cache",action="store_true")
    parser.add_argument("--first-decision-state",type=int,default=4)
    parser.add_argument("--decision-stride",type=int,default=8)
    parser.add_argument("--batch-size",type=int,default=131072)
    parser.add_argument("--compile-model",action="store_true")
    parser.add_argument("--amp",action="store_true",
                        help="use fp16 autocast; revalidate the threshold before production use")
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    add_result_arguments(parser)
    args=parser.parse_args(argv)
    if not 0.0 < args.threshold < 1.0:
        parser.error("--threshold must be strictly between zero and one")
    if args.first_decision_state < 0 or args.decision_stride < 1 or args.batch_size < 1:
        parser.error("invalid selective inference schedule or batch size")
    return args


def _scene_selective_replay(engine, record):
    """Replay one saved scene while skipping unscheduled and terminated states."""
    segments,starts=data.ray_offsets(record)
    segments=np.asarray(segments,np.int64)
    starts=np.asarray(starts,np.int64)
    ray_count=len(segments)
    active=np.ones(ray_count,dtype=bool)
    killed_at=np.full(ray_count,-1,dtype=np.int64)
    evaluated_states=0
    maximum=int(segments.max()) if ray_count else 0

    for state_index in range(engine.first_decision_state,maximum,engine.decision_stride):
        ray_indices=np.flatnonzero(active & (segments > state_index))
        if not len(ray_indices):
            break
        rows=starts[ray_indices]+state_index
        state=np.asarray(record["x"][rows],dtype=np.float32)
        terminate=engine.predict_termination_mask(
            state,record["domain"],state_index
        ).detach().cpu().numpy()
        evaluated_states+=len(ray_indices)
        if np.any(terminate):
            killed_rays=ray_indices[terminate]
            active[killed_rays]=False
            killed_at[killed_rays]=state_index

    killed=killed_at>=0
    saved=np.where(killed,np.maximum(segments-killed_at,0),0)
    labels=np.asarray(data.record_labels(record),dtype=bool)
    weights=np.asarray(data.selected_ray_array(record,"ray_weight"),dtype=np.float64)
    hit_weight=float(weights[labels].sum())
    miss_weight=float(weights[~labels].sum())
    return {
        "domain":str(record["domain"]),
        "rays":int(ray_count),
        "total_trace_states":int(segments.sum()),
        "model_evaluated_states":int(evaluated_states),
        "terminated_rays":int(killed.sum()),
        "terminated_fraction":float(killed.mean()) if ray_count else 0.0,
        "saved_segments":int(saved.sum()),
        "power_lost":float(weights[killed & labels].sum()),
        "received_power":hit_weight,
        "miss_weight_killed":float(weights[killed & ~labels].sum()),
        "miss_weight":miss_weight,
    }


def run_dataset_inference(args):
    """Run true selective replay and optionally save post-run results."""
    device=_choose_device(args.device)
    output=Path(args.results_path or args.out).expanduser().resolve()
    cache=Path(args.cache_dir).expanduser().resolve() if args.cache_dir else output/"cache"
    specifications=data.discover(args.root,args.phase,args.include_groups,args.max_domains)
    if not specifications:
        raise ValueError(f"no OceanPhoton jobs were found under {args.root!r}")
    records=[data.prepare_scene(specification,cache,args) for specification in specifications]
    options=result_options_from_args(args)
    options["results_path"]=output
    engine=TerminationInference(
        args.checkpoint,args.threshold,device=device,
        first_decision_state=args.first_decision_state,
        decision_stride=args.decision_stride,
        max_batch_size=args.batch_size,
        compile_model=args.compile_model,
        amp=args.amp,
        **options,
    )
    for record in records:
        engine.register_scene(record["domain"],record)

    started=time.perf_counter()
    scenes=[]
    for index,record in enumerate(records,1):
        result=_scene_selective_replay(engine,record)
        scenes.append(result)
        print(
            f"scene {index}/{len(records)} evaluated={result['model_evaluated_states']} "
            f"terminated={result['terminated_rays']} saved_segments={result['saved_segments']}",
            flush=True,
        )
    elapsed=time.perf_counter()-started

    totals={key:sum(scene[key] for scene in scenes) for key in (
        "rays","total_trace_states","model_evaluated_states","terminated_rays",
        "saved_segments","power_lost","received_power","miss_weight_killed","miss_weight",
    )}
    results={
        "mode":"selective_dataset_inference",
        "checkpoint":str(Path(args.checkpoint).expanduser().resolve()),
        "dataset_root":str(Path(args.root).expanduser().resolve()),
        "device":str(device),
        "threshold":float(args.threshold),
        "source_validation_power_loss_budget":float(args.threshold_budget),
        "first_decision_state":int(args.first_decision_state),
        "decision_stride":int(args.decision_stride),
        "elapsed_seconds":float(elapsed),
        "rays":int(totals["rays"]),
        "total_trace_states":int(totals["total_trace_states"]),
        "model_evaluated_states":int(totals["model_evaluated_states"]),
        "model_evaluation_fraction":float(totals["model_evaluated_states"]/max(totals["total_trace_states"],1)),
        "bypassed_state_fraction":float(1.0-totals["model_evaluated_states"]/max(totals["total_trace_states"],1)),
        "model_evaluations_per_ray":float(totals["model_evaluated_states"]/max(totals["rays"],1)),
        "terminated_rays":int(totals["terminated_rays"]),
        "terminated_fraction":float(totals["terminated_rays"]/max(totals["rays"],1)),
        "saved_segments":int(totals["saved_segments"]),
        "segment_savings":float(totals["saved_segments"]/max(totals["total_trace_states"],1)),
        "power_loss":float(totals["power_lost"]/totals["received_power"]) if totals["received_power"] else 0.0,
        "miss_weight_killed":float(totals["miss_weight_killed"]/totals["miss_weight"]) if totals["miss_weight"] else 0.0,
        "scenes":scenes,
    }
    if engine.profile_inference:
        results["profile"]={
            "calls":len(engine._calls),
            "total_ms":float(sum(row.get("total_ms",0.0) for row in engine._calls)),
            "feature_construction_ms":float(sum(row.get("feature_construction_ms",0.0) for row in engine._calls)),
            "model_forward_ms":float(sum(row.get("model_forward_ms",0.0) for row in engine._calls)),
            "state_transfer_ms":float(sum(row.get("state_transfer_ms",0.0) for row in engine._calls)),
            "selection_ms":float(sum(row.get("selection_ms",0.0) for row in engine._calls)),
            "mask_scatter_ms":float(sum(row.get("mask_scatter_ms",0.0) for row in engine._calls)),
        }
    if engine.profile_flops:
        counts=dict(engine._operation_counts)
        evaluated=max(int(totals["model_evaluated_states"]),1)
        # This optional equivalent count treats exp, sqrt, and division as one
        # operation each. Keep the individual counters for hardware-aware work.
        layernorm_equivalent=8*counts["layernorm_elements"]+3*counts["layernorm_rows"]
        silu_equivalent=5*counts["silu_evaluations"]
        estimated_equivalent=(
            counts["dense_linear_flops"]
            + silu_equivalent
            + layernorm_equivalent
            + counts["normalization_and_mask_ops"]
            + counts["film_ops"]
            + counts["residual_ops"]
            + counts["pooling_arithmetic_ops"]
        )
        results["flops"]={
            "convention":"multiply-add = 2 FLOPs; bias adds are excluded",
            "dense_linear_flops":int(counts["dense_linear_flops"]),
            "dense_linear_gflops":float(counts["dense_linear_flops"]/1e9),
            "dense_linear_flops_per_prediction":float(counts["dense_linear_flops"]/evaluated),
            "silu_evaluations":int(counts["silu_evaluations"]),
            "silu_evaluations_per_prediction":float(counts["silu_evaluations"]/evaluated),
            "layernorm_elements":int(counts["layernorm_elements"]),
            "layernorm_rows_sqrt_evaluations":int(counts["layernorm_rows"]),
            "normalization_and_mask_ops":int(counts["normalization_and_mask_ops"]),
            "film_ops":int(counts["film_ops"]),
            "residual_ops":int(counts["residual_ops"]),
            "pooling_arithmetic_ops":int(counts["pooling_arithmetic_ops"]),
            "pooling_max_comparisons":int(counts["pooling_max_comparisons"]),
            "estimated_equivalent_ops":int(estimated_equivalent),
            "estimated_equivalent_gops":float(estimated_equivalent/1e9),
            "estimated_equivalent_ops_per_prediction":float(estimated_equivalent/evaluated),
            "equivalent_ops_note":(
                "exp, sqrt, and division are counted as one operation only for the "
                "estimate; use the separate counters and measured latency for performance"
            ),
        }
        forward_ms=float(sum(row.get("model_forward_ms",0.0) for row in engine._calls))
        if forward_ms > 0.0:
            results["flops"]["achieved_dense_gflops_per_second"]=float(
                counts["dense_linear_flops"]/(forward_ms*1e6)
            )
        print(
            f"network dense={counts['dense_linear_flops']/1e9:.3f} GFLOPs "
            f"({counts['dense_linear_flops']/evaluated:,.0f}/prediction), "
            f"SiLU={counts['silu_evaluations']/evaluated:,.0f}/prediction, "
            f"estimated total={estimated_equivalent/evaluated:,.0f} ops/prediction",
            flush=True,
        )

    written=engine.finalize_results()
    if args.save_results:
        import json
        output.mkdir(parents=True,exist_ok=True)
        result_path=output/"dataset_inference_results.json"
        temporary=result_path.with_suffix(result_path.suffix+".tmp")
        temporary.write_text(json.dumps(results,indent=2),encoding="utf-8")
        temporary.replace(result_path)
        written.append(result_path)
    import json
    print(json.dumps({key:value for key,value in results.items() if key != "scenes"},indent=2),flush=True)
    if written:
        print("written:",*[str(path) for path in written],sep="\n",flush=True)
    return results


def main(argv=None):
    return run_dataset_inference(dataset_arguments(argv))


if __name__ == "__main__":
    main()

