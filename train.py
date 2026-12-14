"""Train, evaluate and select safe neural photon-termination policies.

All visual output is delegated to :mod:`plots`; model definitions live only in
:mod:`model`; data, features, splits and channel metrics live in
:mod:`data_handling`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import torch
from torch import nn

import data_handling as data
from model import ARCHITECTURE_VERSION, FILM_PARAMETERIZATION, build_model


DEFAULT_FIRST_DECISION_STATE = 4
DEFAULT_DECISION_STRIDE = 8
POLICY_VERSION = "selective_tail_v1"
INFERENCE_PROFILER = None
plots = None


def load_plots():
    """Import Matplotlib-backed plotting code only when figures are requested."""
    global plots
    if plots is None:
        import plots as plots_module
        plots=plots_module
    return plots


def arguments(argv=None):
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mode", choices=("train", "evaluate", "inference", "plots", "audit"), default="train")
    parser.add_argument("--root", required=True, help="OceanPhoton data root")
    parser.add_argument("--out", default="runs/resmlp")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--threshold", type=float, default=None,
                        help="fixed termination threshold required by inference mode")
    parser.add_argument("--threshold-budget", type=float, default=.01,
                        help="original validation power-loss budget used only to label the fixed threshold")
    parser.add_argument("--first-decision-state", type=int, default=DEFAULT_FIRST_DECISION_STATE,
                        help="zero-based state index of the first inference decision")
    parser.add_argument("--decision-stride", type=int, default=DEFAULT_DECISION_STRIDE,
                        help="evaluate surviving rays every N states after the first decision")
    parser.add_argument("--phase", default="all")
    parser.add_argument("--include-groups", default="")
    parser.add_argument("--max-domains", type=int, default=0)
    parser.add_argument("--split-mode", choices=("mixed", "holdout"), default="mixed")
    parser.add_argument("--train-fraction", type=float, default=.70)
    parser.add_argument("--validation-fraction", type=float, default=.15)
    parser.add_argument("--max-rays-per-scene", type=int, default=0)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--block-type", choices=("mlp", "swiglu"), default="mlp")
    parser.add_argument("--set-width", type=int, default=16)
    parser.add_argument("--context-width", type=int, default=0,
                        help="context encoder width; 0 uses width//2")
    parser.add_argument("--pooled-width", type=int, default=0,
                        help="pooled receiver/obstacle width; 0 uses set_width//2")
    parser.add_argument("--conditioning", choices=("film", "none"), default="film",
                        help="residual-block conditioning: affine FiLM or no modulation")
    parser.add_argument("--max-obstacle-objects", type=int, default=8,
                        help="maximum active obstacles; scenes exceeding this value fail explicitly")
    parser.add_argument("--max-receiver-objects", type=int, default=8,
                        help="maximum active receivers; scenes exceeding this value fail explicitly")
    parser.add_argument("--fourier-bands", type=int, default=5)
    parser.add_argument("--fourier-scale", type=float, default=2.0)
    parser.add_argument("--normalization-points", type=int, default=500000)
    parser.add_argument("--feature-chunk", type=int, default=100000)
    parser.add_argument("--train-monitor-points", type=int, default=600000)
    parser.add_argument("--validation-points", type=int, default=600000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr-factor", type=float, default=.5)
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--limits", default=".001,.005,.01", help="validation received-power-loss budgets")
    parser.add_argument("--divergence", choices=("js", "kl"), default="js",
                        help="normalized-CIR divergence used as a hard validation constraint")
    parser.add_argument("--divergence-limit", type=float, default=.001,
                        help="maximum worst-case validation CIR divergence")
    parser.add_argument("--bootstrap-replicates", type=int, default=1000,
                        help="within-job ray bootstrap replicates for test uncertainty")
    parser.add_argument("--rms-error-limit", type=float, default=.10)
    parser.add_argument("--cir-bin-ns", type=float, default=.05)
    parser.add_argument("--water-refractive-index", type=float, default=1.33)
    parser.add_argument("--threshold-grid-size", type=int, default=512)
    parser.add_argument("--max-delay-ns", type=float, default=1.0)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--probability-fields", action="store_true",
                        help="write publication-style spatial p(hit receiver) maps")
    parser.add_argument("--geometry-diagnostics", action="store_true",
                        help="write obstacle-effect and real-ray diagnostic figures")
    parser.add_argument("--generate-plots", action="store_true",
                        help="render standard figures during train/evaluate/inference; otherwise save plot-ready data only")
    parser.add_argument("--probability-grid-resolution", type=int, default=160)
    parser.add_argument("--probability-grid-z", type=float, default=1.0)
    parser.add_argument("--probability-grid-min", type=float, default=-2.0)
    parser.add_argument("--probability-grid-max", type=float, default=2.0)
    parser.add_argument("--film-diagnostic-points", type=int, default=20000,
                        help="maximum states summarized in FiLM gamma/beta diagnostics")
    parser.add_argument("--profile-inference", action="store_true",
                        help="profile representative prediction batches and write inference_profile_seed<N>.json")
    parser.add_argument("--profile-batches", type=int, default=20,
                        help="timed batches retained by --profile-inference")
    parser.add_argument("--profile-warmup-batches", type=int, default=2,
                        help="untimed warm-up batches before inference profiling")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=None,
                        help="seed for the train/validation/test split (default: --seed); seeds in --seeds vary initialisation only")
    parser.add_argument("--resplit-per-seed", action="store_true",
                        help="draw a different split for every seed in --seeds (overrides --split-seed)")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.cir_bin_ns <= 0 or args.fourier_scale <= 0:
        parser.error("--cir-bin-ns and --fourier-scale must be positive")
    if args.first_decision_state < 1 or args.decision_stride < 1:
        parser.error("--first-decision-state and --decision-stride must be positive")
    if args.width < 1 or args.set_width < 1 or args.blocks < 0:
        parser.error("--width and --set-width must be positive; --blocks must be non-negative")
    if args.context_width < 0 or args.pooled_width < 0:
        parser.error("--context-width and --pooled-width must be non-negative (0 means automatic)")
    if args.max_obstacle_objects < 1 or args.max_receiver_objects < 1:
        parser.error("--max-obstacle-objects and --max-receiver-objects must be positive")
    if args.divergence_limit < 0:
        parser.error("--divergence-limit must be non-negative")
    if args.bootstrap_replicates < 0:
        parser.error("--bootstrap-replicates must be non-negative")
    if args.probability_grid_resolution < 2:
        parser.error("--probability-grid-resolution must be at least 2")
    if args.probability_grid_max <= args.probability_grid_min:
        parser.error("--probability-grid-max must be greater than --probability-grid-min")
    if args.film_diagnostic_points < 1:
        parser.error("--film-diagnostic-points must be positive")
    if args.profile_batches < 1 or args.profile_warmup_batches < 0:
        parser.error("--profile-batches must be positive and --profile-warmup-batches non-negative")
    if args.mode == "plots" and (args.probability_fields or args.geometry_diagnostics):
        parser.error("probability fields and geometry diagnostics require --mode train, evaluate, or inference")
    if args.mode == "inference":
        if not args.checkpoint or args.threshold is None:
            parser.error("inference mode requires --checkpoint and --threshold")
        if not 0 <= args.threshold <= 1:
            parser.error("--threshold must lie between zero and one")
        if args.threshold_budget < 0:
            parser.error("--threshold-budget must be non-negative")
    if args.train_fraction <= 0 or args.validation_fraction <= 0 or args.train_fraction + args.validation_fraction >= 1:
        parser.error("train and validation fractions must be positive and sum to less than one")
    return args


def choose_device(name):
    if name == "cpu": return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    if name == "mps":
        if not torch.backends.mps.is_available(): raise RuntimeError("MPS requested but unavailable")
        return torch.device("mps")
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


def make_model(statistics, args, device):
    return build_model(
        statistics, width=args.width, blocks=args.blocks,
        block_type=args.block_type, set_width=args.set_width,
        context_width=(args.context_width or None),
        pooled_width=(args.pooled_width or None),
        conditioning=args.conditioning,
        object_feature_width=len(data.OBJECT_FEATURE_NAMES),
    ).to(device)


def active_film_parameterization(args):
    return FILM_PARAMETERIZATION if args.conditioning == "film" else None


def resolved_architecture(model, args):
    summary = model.architecture_summary()
    return {
        "type": "two_encoder_fusion_resmlp",
        "width": summary["width"],
        "context_width": summary["context_width"],
        "set_encoder_width": summary["set_width"],
        "pooled_width": summary["pooled_width"],
        "blocks": summary["blocks"],
        "block_type": args.block_type,
        "conditioning": summary["conditioning"],
        "film_parameterization": active_film_parameterization(args),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "final_block_output_norms": model.block_output_norms(),
    }


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -60, 60)))


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class InferenceProfiler:
    STAGES=("row_extraction","cpu_to_gpu","object_features","ray_context","model_forward","gpu_to_cpu")

    def __init__(self, timed_batches, warmup_batches):
        self.timed_batches=int(timed_batches); self.warmup_batches=int(warmup_batches)
        self.seen=0; self.batches=0; self.states=0
        self.seconds={stage:0.0 for stage in self.STAGES}
        self.transfer_events=0

    def should_inspect(self):
        return self.seen < self.warmup_batches+self.timed_batches

    def record_batch(self, states, durations):
        keep=self.seen >= self.warmup_batches
        self.seen+=1
        if keep:
            self.batches+=1; self.states+=int(states)
            for stage,value in durations.items(): self.seconds[stage]+=float(value)
            self.transfer_events+=1

    def summary(self):
        total=sum(self.seconds.values())
        return {
            "timed_batches":self.batches,"timed_states":self.states,
            "warmup_batches":min(self.seen,self.warmup_batches),
            "gpu_to_cpu_transfer_events":self.transfer_events,
            "seconds":self.seconds,"total_seconds":total,
            "microseconds_per_state":{
                key:(1e6*value/self.states if self.states else None)
                for key,value in self.seconds.items()
            },
            "note":"GPU stages include synchronization for accurate attribution; normal inference does not synchronize per stage.",
        }


@torch.no_grad()
def predict_logits(model, record, rows, batch_size, device, geometries, args):
    global INFERENCE_PROFILER
    model.eval(); rows=np.asarray(rows,np.int64); output=[]; geometry=geometries[record["domain"]]
    for start in range(0,len(rows),batch_size):
        selected=rows[start:start+batch_size]
        profiler=INFERENCE_PROFILER
        if profiler is not None and profiler.should_inspect():
            synchronize(device); t0=time.perf_counter()
            state=np.asarray(record["x"][selected],np.float32)
            t1=time.perf_counter()
            state_tensor=torch.as_tensor(np.ascontiguousarray(state),dtype=torch.float32,device=device)
            synchronize(device); t2=time.perf_counter()
            position,direction=state_tensor[:,:3],state_tensor[:,3:6]
            normalized=data.normalize_direction(direction)
            receiver=data.object_features(position,normalized,geometry.receiver)
            obstacle=data.object_features(position,normalized,geometry.obstacle)
            synchronize(device); t3=time.perf_counter()
            count=len(position)
            batch={
                "ray":data.ray_encoding(position,direction,args.fourier_bands,args.fourier_scale),
                "receiver":receiver,
                "receiver_mask":geometry.receiver["mask"][None].expand(count,-1),
                "obstacle":obstacle,
                "obstacle_mask":geometry.obstacle["mask"][None].expand(count,-1),
                "context":geometry.context_vector[None].expand(count,-1),
            }
            synchronize(device); t4=time.perf_counter()
            logits=model(batch).float()
            synchronize(device); t5=time.perf_counter()
            # A profiling-only copy measures transfer cost for this exact batch.
            # Normal output remains deferred and is copied once per record below.
            _profile_copy=logits.cpu()
            synchronize(device); t6=time.perf_counter()
            profiler.record_batch(len(selected),{
                "row_extraction":t1-t0,"cpu_to_gpu":t2-t1,
                "object_features":t3-t2,"ray_context":t4-t3,
                "model_forward":t5-t4,"gpu_to_cpu":t6-t5,
            })
        else:
            batch=data.batch_from_rows(record,selected,geometry,args,device)
            logits=model(batch).float()
        output.append(logits)
    if not output:
        return np.empty(0,np.float32)
    synchronize(device)
    result=torch.cat(output).cpu().numpy()
    return result


@torch.no_grad()
def predict_termination_mask_gpu(model, state, geometry, args, threshold):
    """Online inference helper that keeps states, logits and decisions on GPU."""
    if not torch.is_tensor(state) or state.device != geometry.device:
        raise ValueError("state must already be a tensor on the geometry/model device")
    batch=data.build_batch_from_tensors(state[:,:3],state[:,3:6],geometry,args)
    return torch.sigmoid(model(batch)) < float(threshold)


@torch.no_grad()
def predict_scheduled_termination_mask_gpu(
    model, state, state_index, geometry, args, threshold
):
    """Evaluate only eligible tail states and return a full-size GPU kill mask.

    ``state`` and ``state_index`` contain the currently active rays. State zero
    is the launch state. Rays before ``first_decision_state`` and rays between
    scheduled evaluations bypass the model entirely.
    """
    if not torch.is_tensor(state) or state.device != geometry.device:
        raise ValueError("state must already be a tensor on the geometry/model device")
    state_index=torch.as_tensor(state_index,device=state.device,dtype=torch.long)
    if state_index.ndim != 1 or len(state_index) != len(state):
        raise ValueError("state_index must contain one value per active ray")
    first=int(args.first_decision_state); stride=int(args.decision_stride)
    eligible=(state_index >= first) & ((state_index-first).remainder(stride) == 0)
    killed=torch.zeros(len(state),dtype=torch.bool,device=state.device)
    if bool(eligible.any()):
        selected=state[eligible]
        batch=data.build_batch_from_tensors(selected[:,:3],selected[:,3:6],geometry,args)
        killed[eligible]=torch.sigmoid(model(batch)) < float(threshold)
    return killed,eligible


@torch.no_grad()
def query_probability_grid(model, record, args, device, geometries, geometry_override=None):
    """Evaluate p(eventual receiver hit) on a horizontal spatial grid."""
    model.eval()
    coordinates=np.linspace(
        args.probability_grid_min,args.probability_grid_max,
        args.probability_grid_resolution,dtype=np.float32,
    )
    xx,yy=np.meshgrid(coordinates,coordinates,indexing="xy")
    positions=np.column_stack((
        xx.ravel(),yy.ravel(),
        np.full(xx.size,args.probability_grid_z,dtype=np.float32),
    )).astype(np.float32,copy=False)
    directions=np.zeros_like(positions); directions[:,2]=-1.0
    geometry=geometry_override if geometry_override is not None else geometries[record["domain"]]
    values=[]
    for start in range(0,len(positions),args.batch_size):
        stop=start+args.batch_size
        batch=data.build_batch(
            positions[start:stop],directions[start:stop],geometry,args,device
        )
        values.append(sigmoid(model(batch).float().cpu().numpy()))
    return xx,yy,np.concatenate(values).reshape(xx.shape)


@torch.no_grad()
def query_probability_points(model, positions, directions, args, device, geometry):
    """Evaluate arbitrary states for diagnostic trajectory visualizations."""
    model.eval()
    positions=np.asarray(positions,np.float32).reshape(-1,3)
    directions=np.asarray(directions,np.float32).reshape(-1,3)
    if len(positions) != len(directions):
        raise ValueError("positions and directions must have equal length")
    values=[]
    for start in range(0,len(positions),args.batch_size):
        stop=start+args.batch_size
        batch=data.build_batch(
            positions[start:stop],directions[start:stop],geometry,args,device
        )
        values.append(sigmoid(model(batch).float().cpu().numpy()))
    return np.concatenate(values) if values else np.empty(0,np.float32)


def geometry_diagnostic_plots(model, records, args, device, geometries, output_directory, seed, split_mode):
    """Generate obstacle-effect diagnostics for one representative context."""
    usable=[]
    for record in records:
        kind=plots._probability_scene_kind(record)
        if kind is not None:
            usable.append((record,kind))
    if not usable:
        return {"note":"no supported scene geometry was available","files":[]}

    contexts=defaultdict(list)
    for record,kind in usable:
        key=(str(record["phase"]),float(record["a"]),float(record["b"]),float(record["c"]))
        contexts[key].append((record,kind))

    def context_score(item):
        key,rows=item; phase,a,b,c=key; kinds={kind for _,kind in rows}
        return (
            phase != "hg_g0.92",
            abs(a-.2)+abs(b-.8)+abs(c-1.0),
            "empty" not in kinds,
            "torus" not in kinds,
            -len(kinds),
            key,
        )

    context_key,context_rows=min(contexts.items(),key=context_score)
    phase,a,b,c=context_key
    by_kind=defaultdict(list)
    for record,kind in context_rows:
        by_kind[kind].append(record)
    representatives={
        kind:min(rows,key=plots._probability_transform_sort_key)
        for kind,rows in by_kind.items()
    }
    obstacle_kinds=[kind for kind in ("torus","plate","sphere","cube") if kind in representatives]
    output_directory=Path(output_directory)
    suffix=plots.safe_name(f"{phase}_a{a:g}_b{b:g}_c{c:g}")
    written=[]; difference_rows=[]; grid_cache={}

    def grid(record, geometry_override=None):
        if geometry_override is None and record["domain"] in grid_cache:
            return grid_cache[record["domain"]]
        value=query_probability_grid(model,record,args,device,geometries,geometry_override)
        if geometry_override is None:
            grid_cache[record["domain"]]=value
        return value

    empty_record=representatives.get("empty")
    empty_grid=grid(empty_record) if empty_record is not None else None
    for kind in obstacle_kinds:
        record=representatives[kind]
        xx,yy,probability=grid(record)
        if empty_grid is not None:
            empty_x,empty_y,empty_probability=empty_grid
            same_grid=np.array_equal(xx,empty_x) and np.array_equal(yy,empty_y)
            same_receiver=(np.asarray(record["receiver"]).shape==np.asarray(empty_record["receiver"]).shape
                           and np.allclose(record["receiver"],empty_record["receiver"],rtol=1e-6,atol=1e-7))
            if same_grid and same_receiver:
                difference_rows.append({
                    "record":record,"xx":xx,"yy":yy,
                    "difference":probability-empty_probability,"title":kind.title(),
                })

    for page_index,start in enumerate(range(0,len(difference_rows),3),start=1):
        group=difference_rows[start:start+3]
        path=output_directory/f"geometry_obstacle_minus_empty_{suffix}_page{page_index:02d}_seed{seed}.png"
        written.append(plots.plot_probability_difference_maps(
            group,path,(f"Obstacle effect on predicted eventual-hit probability — "
                        f"phase={phase}, a={a:g}, b={b:g}, c={c:g}")
        ))

    single_ray_path=single_receiver_probability_ray_plot(
        model,records,args,device,geometries,output_directory,seed
    )
    if single_ray_path is not None:
        written.append(single_ray_path)

    return {
        "context":{"phase":phase,"a":a,"b":b,"c":c,"split":split_mode},
        "probability_definition":"eventual receiver hit",
        "single_receiver_hit_ray":str(single_ray_path) if single_ray_path is not None else None,
        "files":[str(path) for path in written],
    }


def _dense_ray_diagnostic_states(positions, directions, target, maximum_points=160):
    """Sample states continuously along every straight section of a saved ray."""
    positions=np.asarray(positions,np.float32).reshape(-1,3)
    directions=np.asarray(directions,np.float32).reshape(-1,3)
    endpoint=plots._nearest_mesh_hit(positions[-1],directions[-1],target)
    if endpoint is None:
        endpoint=positions[-1]+0.20*directions[-1]
    vertices=np.vstack((positions,np.asarray(endpoint,np.float32)))
    lengths=np.linalg.norm(np.diff(vertices,axis=0),axis=1)
    total=float(lengths.sum())
    target_count=max(40,min(int(maximum_points),24*len(lengths)))
    dense_positions=[]; dense_directions=[]; dense_distance=[]
    travelled=0.0
    for index,length in enumerate(lengths):
        fraction_of_path=float(length/total) if total>0 else 1.0/len(lengths)
        count=max(3,int(np.ceil(target_count*fraction_of_path)))
        fractions=np.linspace(0.0,1.0,count,endpoint=index==len(lengths)-1,dtype=np.float32)
        dense_positions.append(vertices[index]+fractions[:,None]*(vertices[index+1]-vertices[index]))
        dense_directions.append(np.repeat(directions[index:index+1],len(fractions),axis=0))
        dense_distance.append(travelled+fractions*float(length))
        travelled+=float(length)
    saved_distance=np.concatenate(([0.0],np.cumsum(lengths[:-1],dtype=np.float64)))
    return (
        np.concatenate(dense_positions).astype(np.float32,copy=False),
        np.concatenate(dense_directions).astype(np.float32,copy=False),
        np.concatenate(dense_distance).astype(np.float32,copy=False),
        saved_distance.astype(np.float32,copy=False),
    )


def sampled_obstacle_ray_plot(model, records, args, device, geometries, output_directory, seed):
    """Select two real rays from one obstacle scene and plot model outputs."""
    rng = np.random.default_rng(seed + 7319)
    selected_record = None
    selected_indices = None
    for record in records:
        if not np.asarray(record.get("obstacle", [])).size:
            continue
        segments, _ = data.ray_offsets(record)
        labels = data.record_labels(record)
        outcomes = data.selected_ray_array(record, "outcome").astype(str)
        usable = np.flatnonzero(segments > 0)
        hit_receiver = usable[labels[usable]]
        hit_obstacle = usable[np.char.equal(outcomes[usable], "hit_obstacle")]
        if len(hit_receiver) and len(hit_obstacle):
            selected_record = record
            selected_indices = [int(rng.choice(hit_receiver)), int(rng.choice(hit_obstacle))]
            break
        if selected_record is None and len(usable) >= 2:
            selected_record = record
            selected_indices = list(rng.choice(usable, size=2, replace=False).astype(int))
    if selected_record is None:
        return None

    record = selected_record
    segments, starts = data.ray_offsets(record)
    labels = data.record_labels(record)
    outcomes = data.selected_ray_array(record, "outcome")
    ray_ids = data.selected_ray_array(record, "ray_id")
    receiver_ids = data.selected_ray_array(record, "receiver_id")
    samples = []
    for index in selected_indices:
        rows = np.arange(starts[index], starts[index] + segments[index], dtype=np.int64)
        states = np.asarray(record["x"][rows], dtype=np.float32)
        hit_receiver=bool(labels[index])
        target=np.asarray(record["receiver"] if hit_receiver else record["obstacle"],np.float32)
        dense_positions,dense_directions,dense_distance,saved_distance=_dense_ray_diagnostic_states(
            states[:,:3],states[:,3:6],target
        )
        samples.append({
            "ray_id": int(ray_ids[index]),
            "outcome": str(outcomes[index]),
            "label": hit_receiver,
            "receiver_id": int(receiver_ids[index]),
            "positions": states[:, :3],
            "directions": states[:, 3:6],
            "probability": sigmoid(
                predict_logits(model, record, rows, args.batch_size, device, geometries, args)
            ),
            "dense_positions":dense_positions,
            "dense_distance":dense_distance,
            "saved_distance":saved_distance,
            "dense_probability":query_probability_points(
                model,dense_positions,dense_directions,args,device,geometries[record["domain"]]
            ),
        })
    path = output_directory / f"sampled_obstacle_rays_seed{seed}.png"
    return plots.plot_sampled_obstacle_rays(record, samples, path)


def single_receiver_probability_ray_plot(model, records, args, device, geometries, output_directory, seed):
    """Select one real receiver-hit ray in an obstacle scene for a 3D plot."""
    chosen_record=None; chosen_index=None
    for record in records:
        if not np.asarray(record.get("obstacle", [])).size:
            continue
        segments,_=data.ray_offsets(record)
        labels=data.record_labels(record)
        candidates=np.flatnonzero(labels & (segments >= 2))
        if not len(candidates):
            continue
        # Prefer a representative median-length trajectory over an extreme.
        lengths=segments[candidates]
        chosen_index=int(candidates[np.argmin(np.abs(lengths-np.median(lengths)))])
        chosen_record=record
        break
    if chosen_record is None:
        return None

    record=chosen_record
    segments,starts=data.ray_offsets(record)
    index=chosen_index
    rows=np.arange(starts[index],starts[index]+segments[index],dtype=np.int64)
    states=np.asarray(record["x"][rows],dtype=np.float32)
    receiver_ids=data.selected_ray_array(record,"receiver_id")
    outcomes=data.selected_ray_array(record,"outcome")
    ray_ids=data.selected_ray_array(record,"ray_id")
    sample={
        "ray_id":int(ray_ids[index]),
        "outcome":str(outcomes[index]),
        "label":True,
        "receiver_id":int(receiver_ids[index]),
        "positions":states[:,:3],
        "directions":states[:,3:6],
        "probability":sigmoid(
            predict_logits(model,record,rows,args.batch_size,device,geometries,args)
        ),
    }
    path=output_directory/f"single_receiver_hit_ray_probabilities_seed{seed}.png"
    return plots.plot_single_receiver_probability_ray(record,sample,path)


def sampled_epoch_rows(record, rng):
    segments,starts=data.ray_offsets(record); keep=segments>0; segments,starts=segments[keep],starts[keep]
    rows=starts+(rng.random(len(segments))*segments).astype(np.int64)
    labels=data.record_labels(record)[keep].astype(np.float32)
    order=rng.permutation(len(rows)); return rows[order],labels[order]


def training_batches(records, rng, args, geometries, device):
    sampled=[sampled_epoch_rows(record,rng) for record in records]
    per_domain=max(1,args.batch_size//len(records))
    longest=max(len(rows) for rows,_ in sampled)
    for start in range(0,longest,per_domain):
        batches,labels=[],[]
        for record,(rows,values) in zip(records,sampled):
            selected=rows[start:start+per_domain]
            if len(selected):
                batches.append(data.batch_from_rows(record,selected,geometries[record["domain"]],args,device))
                labels.append(values[start:start+per_domain])
        if batches:
            yield data.concatenate_batches(batches),np.concatenate(labels)


def monitor_loss(model, records, seed, maximum, args, device, geometries):
    per=max(1,maximum//len(records)); losses=[]
    for index,record in enumerate(records):
        rows=data.fixed_rows(record,seed+index,per)
        logits=predict_logits(model,record,rows,args.batch_size,device,geometries,args)
        labels=np.asarray(record["point_label"][rows],np.uint8)
        losses.append(log_loss(labels,sigmoid(logits),labels=[0,1]))
    return float(np.mean(losses))


@torch.no_grad()
def collect_film_diagnostics(model, records, args, device, geometries, seed):
    """Summarize applied affine FiLM parameters by context and block."""
    model.eval()
    if not records:
        return []
    per_record=max(1,int(args.film_diagnostic_points)//len(records))
    block_count=len(model.blocks)
    summaries={}
    for record_index,record in enumerate(records):
        rows=data.fixed_rows(record,seed+9000+record_index,per_record)
        key=(str(record["phase"]),float(record["a"]),float(record["b"]),float(record["c"]))
        if key not in summaries:
            summaries[key]={
                "states":0,"elements":0,
                "gamma_sum":np.zeros(block_count,np.float64),
                "gamma_square_sum":np.zeros(block_count,np.float64),
                "beta_sum":np.zeros(block_count,np.float64),
                "beta_square_sum":np.zeros(block_count,np.float64),
            }
        summary=summaries[key]
        geometry=geometries[record["domain"]]
        for start in range(0,len(rows),args.batch_size):
            selected=rows[start:start+args.batch_size]
            if not len(selected):
                continue
            batch=data.batch_from_rows(record,selected,geometry,args,device)
            gamma,beta=model.film_parameters(batch)
            gamma=gamma.double(); beta=beta.double()
            summary["states"]+=int(gamma.shape[0])
            summary["elements"]+=int(gamma.shape[0]*gamma.shape[2])
            summary["gamma_sum"]+=gamma.sum(dim=(0,2)).cpu().numpy()
            summary["gamma_square_sum"]+=(gamma*gamma).sum(dim=(0,2)).cpu().numpy()
            summary["beta_sum"]+=beta.sum(dim=(0,2)).cpu().numpy()
            summary["beta_square_sum"]+=(beta*beta).sum(dim=(0,2)).cpu().numpy()

    rows=[]
    for (phase,a,b,c),summary in sorted(summaries.items()):
        count=max(int(summary["elements"]),1)
        rows.append({
            "phase":phase,"a":a,"b":b,"c":c,
            "medium":data.optical_medium_label({"a":a,"b":b,"c":c}),
            "states":int(summary["states"]),
            "gamma_mean":(summary["gamma_sum"]/count).tolist(),
            "gamma_rms":np.sqrt(summary["gamma_square_sum"]/count).tolist(),
            "beta_mean":(summary["beta_sum"]/count).tolist(),
            "beta_rms":np.sqrt(summary["beta_square_sum"]/count).tolist(),
        })
    return rows


def export_film_diagnostics(model, records, args, device, geometries, output_directory, seed):
    if args.conditioning != "film":
        return {"note":"FiLM disabled for this run","rows":[],"figure":None}
    rows=collect_film_diagnostics(model,records,args,device,geometries,seed)
    if not rows:
        return {"note":"no records were available","rows":[],"figure":None}
    overview_path=plots.plot_film_modulation(
        rows,Path(output_directory)/f"film_gamma_beta_by_context_seed{seed}.png"
    )
    hg_paths=plots.plot_hg_film_heatmaps(rows,output_directory,seed)
    return {
        "parameterization":FILM_PARAMETERIZATION,
        "gamma_definition":"applied multiplicative scale in gamma * LayerNorm(hidden) + beta",
        "beta_definition":"applied additive shift in gamma * LayerNorm(hidden) + beta",
        "aggregation":"RMS and signed mean across sampled states and feature channels, separately for each context and block",
        "sample_split":"validation when available; supplied records for external inference",
        "maximum_sampled_states":int(args.film_diagnostic_points),
        "rows":rows,
        "figure":str(overview_path),
        "hg_heatmaps":{key:str(value) for key,value in hg_paths.items()},
    }


def train_model(groups, args, device, output_directory, geometries, seed):
    cpu_geometries=data.build_geometries(groups["train"],args,torch.device("cpu"))
    statistics=data.calculate_normalization(groups["train"],cpu_geometries,args)
    del cpu_geometries
    torch.manual_seed(seed); model=make_model(statistics,args,device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",factor=args.lr_factor,patience=args.lr_patience,min_lr=args.min_lr)
    rng=np.random.default_rng(seed); best_loss=math.inf; best_state=None; bad_epochs=0; history=[]
    for epoch in range(1,args.epochs+1):
        started=time.time(); model.train(); total=count=0
        for batch,label_array in training_batches(groups["train"],rng,args,geometries,device):
            labels=torch.from_numpy(label_array).to(device); optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(model(batch),labels); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.0); optimizer.step()
            total+=float(loss.detach())*len(labels); count+=len(labels)
        train_loss=monitor_loss(model,groups["train"],seed+100,args.train_monitor_points,args,device,geometries)
        validation_loss=monitor_loss(model,groups["validation"],seed+500,args.validation_points,args,device,geometries)
        scheduler.step(validation_loss); improved=validation_loss<best_loss-1e-5
        if improved:
            best_loss=validation_loss; bad_epochs=0
            best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        else: bad_epochs+=1
        history.append({"epoch":epoch,"training_objective":total/max(count,1),"train_loss":train_loss,
                        "validation_loss":validation_loss,"learning_rate":optimizer.param_groups[0]["lr"],
                        "seconds":time.time()-started})
        print(f"epoch={epoch:03d} train={train_loss:.6f} validation={validation_loss:.6f}{' *' if improved else ''}",flush=True)
        if bad_epochs>=args.patience: break
    if best_state is None: raise RuntimeError("Training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    checkpoint={"state_dict":best_state,"statistics":statistics,"config":json_safe_config(args),
                "model_family":"fast_object_resmlp","feature_version":data.OBJECT_FEATURE_VERSION,
                "architecture_version":ARCHITECTURE_VERSION,
                "policy_version":POLICY_VERSION,
                "film_parameterization":active_film_parameterization(args),
                "object_feature_names":data.OBJECT_FEATURE_NAMES,
                "phase_feature_names":data.PHASE_FEATURE_NAMES,"optical_feature_names":data.OPTICAL_FEATURE_NAMES,
                "data_format":"OceanPhoton split outcome paths + arrivals CSV"}
    torch.save(checkpoint,output_directory/f"fast_object_resmlp_seed{seed}.pt")
    if args.generate_plots:
        plots.plot_training(history,output_directory/f"training_validation_loss_seed{seed}.png")
    return model,statistics,history


def probability_matrix(probabilities, segments):
    segments=np.asarray(segments,np.int64)
    matrix=np.full((len(segments),max(int(np.max(segments)),1)),np.inf,np.float32); offset=0
    for row,length in enumerate(segments): matrix[row,:length]=probabilities[offset:offset+length]; offset+=length
    return matrix


def combine_probability_matrices(matrices):
    width=max(matrix.shape[1] for matrix in matrices); padded=[]
    for matrix in matrices:
        padded.append(matrix if matrix.shape[1]==width else np.pad(matrix,((0,0),(0,width-matrix.shape[1])),constant_values=np.inf))
    return np.concatenate(padded)


def decision_window(matrix, args):
    matrix=np.asarray(matrix)
    first=int(args.first_decision_state); stride=int(args.decision_stride)
    return matrix[:,first::stride] if matrix.shape[1]>first else np.full((len(matrix),1),np.inf,np.float32)


def below_threshold(window, threshold):
    """Strict ``window < threshold`` always evaluated in float64.

    Probabilities are stored as float32. Comparing a float32 array with a Python
    float (NumPy 2) or with any scalar (NumPy 1) silently rounds the threshold to
    float32, which erases the ``nextafter`` breakpoints used in threshold selection
    and makes validation and test policies differ. The explicit signature forces the
    same float64 comparison everywhere without copying the matrix.
    """
    return np.less(window,np.float64(threshold),signature="dd->?")


def kill_mask(matrix, threshold, args):
    return below_threshold(decision_window(matrix,args),threshold).any(axis=1)


def policy_metrics(matrix, labels, segments, threshold, weights, args):
    labels=np.asarray(labels,bool); segments=np.asarray(segments,np.int64); weights=np.asarray(weights,np.float64)
    below=below_threshold(decision_window(matrix,args),threshold); killed=below.any(1)
    decision=below.argmax(1)*int(args.decision_stride)+int(args.first_decision_state)
    saved=np.where(killed,np.maximum(segments-decision,0),0); hit_weight=float(weights[labels].sum()); miss_weight=float(weights[~labels].sum())
    return {"threshold":float(threshold),"power_loss":float(weights[killed&labels].sum()/hit_weight) if hit_weight else 0.0,
            "miss_killed":float(weights[killed&~labels].sum()/miss_weight) if miss_weight else 0.0,
            "segment_savings":float(saved.sum()/max(int(segments.sum()),1)),
            "first_decision_state":int(args.first_decision_state),"decision_stride":int(args.decision_stride)}


def scheduled_state_rows(record, args):
    """Return packed dataset rows and matrix coordinates for scheduled states."""
    segments,starts=data.ray_offsets(record)
    first=int(args.first_decision_state); stride=int(args.decision_stride)
    counts=np.maximum(0,(segments-first+stride-1)//stride).astype(np.int64)
    total=int(counts.sum())
    if not total:
        empty=np.empty(0,dtype=np.int64)
        return empty,empty,empty,segments
    ray_indices=np.repeat(np.arange(len(segments),dtype=np.int64),counts)
    group_starts=np.repeat(np.cumsum(counts)-counts,counts)
    within_group=np.arange(total,dtype=np.int64)-group_starts
    state_indices=first+stride*within_group
    rows=starts[ray_indices]+state_indices
    return rows,ray_indices,state_indices,segments


def collect_replay(model, subset, args, device, geometries):
    matrices=[]; labels=[]; segments=[]; weights=[]; times=[]; receiver_ids=[]; domains=[]; reflections=[]
    evaluated_states=0; total_states=0
    for record in subset:
        rows,ray_indices,state_indices,record_segments=scheduled_state_rows(record,args)
        evaluated_states+=len(rows); total_states+=int(record_segments.sum())
        matrix=np.full((len(record_segments),max(int(np.max(record_segments)),1)),np.inf,np.float32)
        if len(rows):
            probabilities=sigmoid(predict_logits(model,record,rows,args.batch_size,device,geometries,args))
            matrix[ray_indices,state_indices]=probabilities
        matrices.append(matrix); labels.append(data.record_labels(record)); segments.append(record_segments)
        weights.append(data.selected_ray_array(record,"ray_weight").astype(np.float64)); times.append(data.arrival_times_ns(record,args.water_refractive_index))
        receiver_ids.append(data.selected_ray_array(record,"receiver_id").astype(np.int32)); domains.extend([record["domain"]]*len(record_segments))
        reflections.append(data.selected_ray_array(record,"reflections").astype(np.int32))
    return {"matrix":combine_probability_matrices(matrices),"labels":np.concatenate(labels).astype(bool),"segments":np.concatenate(segments).astype(np.int64),
            "weights":np.concatenate(weights),"times_ns":np.concatenate(times),"receiver_ids":np.concatenate(receiver_ids),"domains":np.asarray(domains),
            "reflections":np.concatenate(reflections),"evaluated_states":int(evaluated_states),"total_states":int(total_states),
            "model_evaluation_fraction":float(evaluated_states/max(total_states,1))}


def channel_groups(bundle, args):
    positive=bundle["labels"]&(bundle["receiver_ids"]>=0)&np.isfinite(bundle["times_ns"])&np.isfinite(bundle["weights"]); groups=[]
    for domain in sorted(set(bundle["domains"])):
        domain_indices=np.flatnonzero(positive&(bundle["domains"]==domain))
        for receiver_id in sorted(np.unique(bundle["receiver_ids"][domain_indices]).astype(int)):
            indices=domain_indices[bundle["receiver_ids"][domain_indices]==receiver_id]
            centers,baseline,edges=data.histogram_cir(bundle["times_ns"][indices],bundle["weights"][indices],args.cir_bin_ns,2)
            groups.append({"domain":str(domain),"receiver_id":int(receiver_id),"indices":indices,"centers":centers,"edges":edges,"baseline":baseline,
                           "statistics":data.cir_delay_statistics(centers,baseline)})
    return groups


def normalized_cir_divergence(baseline, accelerated, metric, epsilon=1e-12):
    """Return divergence between normalized baseline and accelerated CIRs.

    Jensen--Shannon uses the natural-log convention and therefore lies in
    ``[0, ln(2)]``.  Forward KL is ``KL(baseline || accelerated)`` and uses a
    small additive smoothing term because sparse accelerated CIRs can contain
    zero bins.  An empty CIR is treated as infinite distortion.
    """
    baseline=np.asarray(baseline,dtype=np.float64); accelerated=np.asarray(accelerated,dtype=np.float64)
    if baseline.shape != accelerated.shape:
        raise ValueError("baseline and accelerated CIRs must have the same shape")
    if baseline.size == 0 or baseline.sum() <= 0 or accelerated.sum() <= 0:
        return math.inf
    if metric == "kl":
        p=baseline/baseline.sum(); q=accelerated/accelerated.sum()
        p=np.maximum(p,epsilon); q=np.maximum(q,epsilon)
        p=p/p.sum(); q=q/q.sum()
        return float(np.sum(p*np.log(p/q)))
    p=baseline/baseline.sum(); q=accelerated/accelerated.sum(); midpoint=.5*(p+q)
    p_positive=p>0; q_positive=q>0
    return float(.5*np.sum(p[p_positive]*np.log(p[p_positive]/midpoint[p_positive]))
                 +.5*np.sum(q[q_positive]*np.log(q[q_positive]/midpoint[q_positive])))


def distortion_metrics(bundle, groups, killed, args, include_rows=False):
    cir_errors=[]; divergences=[]; rms_errors=[]; rows=[]
    for group in groups:
        indices=group["indices"]; kept=indices[~killed[indices]]
        accelerated,_=np.histogram(bundle["times_ns"][kept],bins=group["edges"],weights=bundle["weights"][kept])
        baseline=group["baseline"]; denominator=float(baseline.sum())
        cir_error=float(np.abs(accelerated-baseline).sum()/denominator) if denominator else 0.0
        divergence=normalized_cir_divergence(baseline,accelerated,args.divergence)
        acc_stats=data.cir_delay_statistics(group["centers"],accelerated); base_stats=group["statistics"]
        base_rms,acc_rms=base_stats["rms_delay_spread_ns"],acc_stats["rms_delay_spread_ns"]
        rms_error=abs(acc_rms-base_rms)/base_rms if base_rms and acc_rms is not None else (0.0 if base_rms is None else math.inf)
        cir_errors.append(cir_error); divergences.append(divergence); rms_errors.append(rms_error)
        if include_rows: rows.append({"domain":group["domain"],"receiver_id":group["receiver_id"],"cir_l1_relative_error":cir_error,
            "divergence_metric":args.divergence,"cir_divergence":divergence,
            "baseline_rms_delay_spread_ns":base_rms,"accelerated_rms_delay_spread_ns":acc_rms,"rms_delay_spread_relative_error":rms_error})
    return {"cir_l1_relative_error_max":float(max(cir_errors,default=0)),
            "cir_divergence_max":float(max(divergences,default=0)),"cir_divergence_mean":float(np.mean(divergences)) if divergences else 0.0,
            "rms_delay_spread_relative_error_max":float(max(rms_errors,default=0)),"per_cir":rows if include_rows else None}


def empirical_distribution_summary(values):
    values=np.asarray(values,dtype=np.float64)
    finite=values[np.isfinite(values)]
    if not len(finite):
        return {"replicates":int(len(values)),"finite_replicates":0,"mean":None,"variance":None,"se":None,"ci95":[None,None]}
    variance=float(np.var(finite,ddof=1)) if len(finite)>1 else 0.0
    return {"replicates":int(len(values)),"finite_replicates":int(len(finite)),"mean":float(np.mean(finite)),
            "variance":variance,"se":float(np.sqrt(variance)),
            "ci95":[float(value) for value in np.percentile(finite,[2.5,97.5])]}


def bootstrap_contributor_indices(total_rays, contributor_rays, rng):
    """Exact ordinary-ray bootstrap represented using only nonzero contributors.

    In a resample of ``total_rays`` rays, the number drawn from the
    ``contributor_rays`` nonzero receiver rays is binomial. Conditional on that
    count, their indices are uniform. Rays with zero receiver contribution need
    not be materialized because they affect neither numerator nor denominator.
    """
    count=int(rng.binomial(int(total_rays),float(contributor_rays)/max(int(total_rays),1)))
    return rng.integers(0,int(contributor_rays),size=count) if count else np.empty(0,dtype=np.int64)


def ray_level_uncertainty(bundle, groups, killed, args, random_seed):
    replicates=int(args.bootstrap_replicates); rng=np.random.default_rng(int(random_seed))
    per_job_power=[]; per_cir_divergence=[]
    for domain in sorted(set(bundle["domains"])):
        domain_mask=bundle["domains"]==domain; total_rays=int(domain_mask.sum())
        contributors=np.flatnonzero(domain_mask&bundle["labels"]&(bundle["receiver_ids"]>=0)&np.isfinite(bundle["weights"]))
        contributions=bundle["weights"][contributors].astype(np.float64); terminated=killed[contributors].astype(bool)
        lost=contributions*terminated; denominator=float(contributions.sum())
        point=float(lost.sum()/denominator) if denominator>0 else 0.0
        mean_absolute=float(lost.sum()/max(total_rays,1))
        if total_rays>1:
            sum_squares=float(np.dot(lost,lost)); sample_variance=max(0.0,(sum_squares-total_rays*mean_absolute**2)/(total_rays-1))
        else: sample_variance=0.0
        bootstrap=[]; bootstrap_absolute=[]
        if replicates and len(contributions):
            for _ in range(replicates):
                sampled=bootstrap_contributor_indices(total_rays,len(contributions),rng)
                sampled_denominator=float(contributions[sampled].sum())
                bootstrap.append(float(lost[sampled].sum()/sampled_denominator) if sampled_denominator>0 else math.nan)
                bootstrap_absolute.append(float(lost[sampled].sum()/max(total_rays,1)))
        per_job_power.append({"domain":str(domain),"test_rays":total_rays,"contributing_receiver_rays":int(len(contributions)),
                              "point_estimate":point,"absolute_lost_power_estimate":mean_absolute,
                              "analytic_absolute_lost_power_variance":float(sample_variance/max(total_rays,1)),
                              "bootstrap":empirical_distribution_summary(bootstrap),
                              "absolute_lost_power_bootstrap":empirical_distribution_summary(bootstrap_absolute)})
    for group in groups:
        indices=group["indices"]; total_rays=int(np.sum(bundle["domains"]==group["domain"])); count=len(indices)
        weights=bundle["weights"][indices].astype(np.float64); terminated=killed[indices].astype(bool)
        bin_indices=np.searchsorted(group["edges"],bundle["times_ns"][indices],side="right")-1
        bin_indices=np.clip(bin_indices,0,len(group["baseline"])-1); divergences=[]
        if replicates and count:
            for _ in range(replicates):
                sampled=bootstrap_contributor_indices(total_rays,count,rng)
                baseline=np.bincount(bin_indices[sampled],weights=weights[sampled],minlength=len(group["baseline"]))
                kept=sampled[~terminated[sampled]]
                accelerated=np.bincount(bin_indices[kept],weights=weights[kept],minlength=len(group["baseline"]))
                divergences.append(normalized_cir_divergence(baseline,accelerated,args.divergence))
        kept_indices=indices[~killed[indices]]
        accelerated,_=np.histogram(bundle["times_ns"][kept_indices],bins=group["edges"],weights=bundle["weights"][kept_indices])
        per_cir_divergence.append({"domain":group["domain"],"receiver_id":group["receiver_id"],"receiver_rays":int(count),
                                   "point_estimate":normalized_cir_divergence(group["baseline"],accelerated,args.divergence),
                                   "metric":args.divergence,"bootstrap":empirical_distribution_summary(divergences)})
    power_points=np.asarray([row["point_estimate"] for row in per_job_power],dtype=float)
    divergence_points=np.asarray([row["point_estimate"] for row in per_cir_divergence],dtype=float)
    spread=lambda values:{"median":float(np.median(values)),"iqr":[float(v) for v in np.percentile(values,[25,75])],
                          "range":[float(np.min(values)),float(np.max(values))]} if len(values) else {"median":None,"iqr":[None,None],"range":[None,None]}
    return {"method":"ordinary nonparametric ray bootstrap within each fixed physical job; zero-contribution rays represented exactly by a binomial contributor count",
            "replicates":replicates,"random_seed":int(random_seed),"per_job_power_loss":per_job_power,
            "per_job_receiver_divergence":per_cir_divergence,
            "across_job_robustness_not_monte_carlo_variance":{"power_loss":spread(power_points),"cir_divergence":spread(divergence_points)}}


def worst_job_power_loss(bundle, killed):
    losses=[]
    for domain in sorted(set(bundle["domains"])):
        chosen=(bundle["domains"]==domain)&bundle["labels"]
        total=float(bundle["weights"][chosen].sum())
        if total>0: losses.append(float(bundle["weights"][chosen&killed].sum()/total))
    return float(max(losses,default=0.0))


def threshold_candidates(bundle, maximum, args):
    """
    Candidate thresholds for validation-time policy selection.

    The policy terminates a ray if any eligible state has p(hit) below the cutoff.
    Only minima from true receiver-hit rays are needed as distortion
    breakpoints: at a cutoff equal to the next positive-ray minimum, all miss-ray
    breakpoints below it are already activated while that hit ray is still
    preserved because the policy uses a strict below-cutoff comparison.

    To avoid losing resolution near zero, preserve a dense low-probability
    tail exactly and sample the remaining positive-ray minima approximately
    logarithmically. For every retained breakpoint p, also evaluate the
    immediately larger floating-point value nextafter(p, +inf), which tests
    the policy just after that hit-ray breakpoint is crossed.
    """
    minima = np.min(decision_window(bundle["matrix"],args), axis=1)
    labels = np.asarray(bundle["labels"], dtype=bool)

    values = np.unique(
        minima[labels & np.isfinite(minima)].astype(np.float64)
    )
    values = values[values > 0.0]

    if len(values) == 0:
        return np.asarray([0.0], dtype=np.float64)

    # Each retained breakpoint contributes p and nextafter(p, +inf).
    value_budget = max(2, int(maximum) // 2)

    if len(values) > value_budget:
        # Keep a substantial fraction of the smallest breakpoints exactly.
        low_count = min(
            len(values),
            max(32, value_budget // 2),
        )

        keep = set(range(low_count))
        remaining = value_budget - len(keep)

        if remaining > 0 and low_count < len(values):
            lo = max(float(values[low_count - 1]), np.finfo(np.float64).tiny)
            hi = float(values[-1])

            if hi > lo:
                targets = np.geomspace(lo, hi, remaining + 2)[1:-1]
                right = np.searchsorted(values, targets, side="left")
                right = np.clip(right, low_count, len(values) - 1)
                left = np.maximum(right - 1, low_count)

                choose_left = (
                    np.abs(values[left] - targets)
                    <= np.abs(values[right] - targets)
                )
                chosen = np.where(choose_left, left, right)
                keep.update(chosen.tolist())

        # If duplicate log targets left spare capacity, fill it with
        # evenly ranked values from the remaining range.
        if len(keep) < value_budget and low_count < len(values):
            need = value_budget - len(keep)
            extra = np.unique(
                np.rint(
                    np.linspace(low_count, len(values) - 1, need + 2)
                ).astype(np.int64)
            )[1:-1]
            keep.update(extra.tolist())

        keep = np.asarray(sorted(keep), dtype=np.int64)
        values = values[keep[:value_budget]]

    activated = np.nextafter(values, np.inf)

    return np.unique(np.r_[0.0, values, activated])


def select_operating_points(validation, test, args, output_directory, seed):
    val_groups=channel_groups(validation,args); test_groups=channel_groups(test,args); curve=[]
    for threshold in threshold_candidates(validation,args.threshold_grid_size,args):
        killed=kill_mask(validation["matrix"],threshold,args); basic=policy_metrics(validation["matrix"],validation["labels"],validation["segments"],threshold,validation["weights"],args)
        basic["power_loss_max_job"]=worst_job_power_loss(validation,killed); basic.update(distortion_metrics(validation,val_groups,killed,args)); curve.append(basic)
    operating=[]
    for operating_index,limit in enumerate([float(value) for value in args.limits.split(",") if value.strip()]):
        feasible=[row for row in curve if row["power_loss_max_job"]<=limit+1e-12
                  and row["cir_divergence_max"]<=args.divergence_limit+1e-12]
        if not feasible: raise RuntimeError(f"No validation threshold satisfies all constraints for budget {100*limit:g}%")
        selected=max(feasible,key=lambda row:(row["segment_savings"],-row["power_loss_max_job"],-row["threshold"]))
        threshold=selected["threshold"]; killed=kill_mask(test["matrix"],threshold,args)
        result=policy_metrics(test["matrix"],test["labels"],test["segments"],threshold,test["weights"],args); result.update(distortion_metrics(test,test_groups,killed,args,True))
        uncertainty=ray_level_uncertainty(test,test_groups,killed,args,seed+10007*(operating_index+1))
        result["ray_level_uncertainty"]=uncertainty
        job_losses=[row["point_estimate"] for row in uncertainty["per_job_power_loss"]]
        result["power_loss_max_job"]=worst_job_power_loss(test,killed)
        result["test_jobs"]=len(job_losses)
        result["test_jobs_over_budget"]=int(sum(value>limit+1e-12 for value in job_losses))
        result.update({"validation_limit":limit,"validation_power_loss":selected["power_loss_max_job"],"validation_segment_savings":selected["segment_savings"],
                       "validation_divergence_metric":args.divergence,"validation_cir_divergence_max":selected["cir_divergence_max"],
                       "validation_cir_divergence_mean":selected["cir_divergence_mean"],
                       "validation_cir_l1_relative_error_max":selected["cir_l1_relative_error_max"],
                       "validation_rms_delay_spread_relative_error_max":selected["rms_delay_spread_relative_error_max"]}); operating.append(result)
    csv_path=output_directory/f"validation_threshold_policy_seed{seed}.csv"
    fields=["threshold","power_loss_max_job","cir_divergence_max","cir_divergence_mean","cir_l1_relative_error_max","rms_delay_spread_relative_error_max","segment_savings"]
    with csv_path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows({key:row[key] for key in fields} for row in curve)
    uncertainty_path=output_directory/f"test_ray_bootstrap_uncertainty_seed{seed}.csv"
    uncertainty_fields=["validation_limit","threshold","quantity","domain","receiver_id","point_estimate","bootstrap_mean","bootstrap_variance","bootstrap_se","ci95_low","ci95_high","analytic_absolute_lost_power_variance","bootstrap_absolute_lost_power_variance"]
    with uncertainty_path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=uncertainty_fields); writer.writeheader()
        for point in operating:
            uncertainty=point["ray_level_uncertainty"]
            for row in uncertainty["per_job_power_loss"]:
                bootstrap=row["bootstrap"]
                writer.writerow({"validation_limit":point["validation_limit"],"threshold":point["threshold"],"quantity":"relative_power_loss",
                                 "domain":row["domain"],"receiver_id":"","point_estimate":row["point_estimate"],"bootstrap_mean":bootstrap["mean"],
                                 "bootstrap_variance":bootstrap["variance"],"bootstrap_se":bootstrap["se"],"ci95_low":bootstrap["ci95"][0],"ci95_high":bootstrap["ci95"][1],
                                 "analytic_absolute_lost_power_variance":row["analytic_absolute_lost_power_variance"],
                                 "bootstrap_absolute_lost_power_variance":row["absolute_lost_power_bootstrap"]["variance"]})
            for row in uncertainty["per_job_receiver_divergence"]:
                bootstrap=row["bootstrap"]
                writer.writerow({"validation_limit":point["validation_limit"],"threshold":point["threshold"],"quantity":f"{args.divergence}_divergence",
                                 "domain":row["domain"],"receiver_id":row["receiver_id"],"point_estimate":row["point_estimate"],"bootstrap_mean":bootstrap["mean"],
                                 "bootstrap_variance":bootstrap["variance"],"bootstrap_se":bootstrap["se"],"ci95_low":bootstrap["ci95"][0],"ci95_high":bootstrap["ci95"][1],
                                 "analytic_absolute_lost_power_variance":""})
    if args.generate_plots:
        plots.plot_tradeoff(curve,operating,output_directory/f"validation_constrained_threshold_selection_seed{seed}.png",args.divergence)
        plots.plot_bootstrap_uncertainty(operating,output_directory/f"test_ray_bootstrap_uncertainty_seed{seed}.png",args.divergence)
    policy={"selection_split":"validation","objective":"maximize recorded segment savings","aggregation":"worst case across validation jobs/receivers",
            "constraints":{"received_power_loss_limits":[float(v) for v in args.limits.split(",")],
                           "cir_divergence_metric":args.divergence,"cir_divergence_limit":args.divergence_limit,
                           "cir_normalization":"each baseline and accelerated CIR is normalized independently before divergence"},
            "inference_schedule":{"first_decision_state":int(args.first_decision_state),
                                  "decision_stride":int(args.decision_stride),
                                  "unscheduled_states":"model is not evaluated"},
            "reported_not_constrained":["cir_l1_relative_error_max","rms_delay_spread_relative_error_max"],
            "test_is_not_used_for_selection":True,"curve_csv":str(csv_path),"ray_bootstrap_csv":str(uncertainty_path),
            "uncertainty_note":"within-job ray bootstrap is estimator uncertainty; across-job spread is scenario heterogeneity"}
    return operating,policy


def export_cir(test, records, operating_points, args, output_directory, seed):
    root=output_directory/"cir_by_job"
    # Remove only this seed's stale files so other seeds' CIR sources survive.
    for stale in root.glob(f"*/receiver_*_cir_seed{seed}.csv"): stale.unlink()
    root.mkdir(parents=True,exist_ok=True); record_by_domain={record["domain"]:record for record in records}; per_job={}
    positive=test["labels"]&(test["receiver_ids"]>=0)&np.isfinite(test["times_ns"])&np.isfinite(test["weights"])
    killed_masks=[kill_mask(test["matrix"],point["threshold"],args) for point in operating_points]
    for domain in sorted(set(test["domains"])):
        record=record_by_domain[domain]; domain_mask=test["domains"]==domain; launched=int(domain_mask.sum()); receivers={}; directory=root/domain; directory.mkdir(exist_ok=True)
        for receiver_id in sorted(np.unique(test["receiver_ids"][positive&domain_mask]).astype(int)):
            # NumPy scalar integers are not JSON serializable; convert once here.
            receiver_id=int(receiver_id)
            mask=positive&domain_mask&(test["receiver_ids"]==receiver_id); indices=np.flatnonzero(mask)
            exact_times=test["times_ns"][indices]; exact_weights=test["weights"][indices]/max(launched,1)
            times,baseline=data.weighted_impulses(exact_times,exact_weights)
            columns=[times,baseline]; rows=[]
            for point,killed in zip(operating_points,killed_masks):
                # Accelerated rays are a subset of baseline rays, so preserve the
                # exact baseline timestamp grid and set removed contributions to zero.
                kept_times,accelerated_values=data.weighted_impulses(exact_times,exact_weights,~killed[indices])
                lookup=dict(zip(kept_times.tolist(),accelerated_values.tolist()))
                aligned=np.asarray([lookup.get(value,0.0) for value in times]); columns.append(aligned)
                rows.append({"validation_limit":point["validation_limit"],"threshold":point["threshold"],"baseline_power":float(baseline.sum()),
                             "accelerated_power":float(aligned.sum()),"relative_power_loss":float((baseline.sum()-aligned.sum())/baseline.sum()) if baseline.sum() else 0.0,
                             "receiver_rays_baseline":int(mask.sum()),"receiver_rays_removed":int((mask&killed).sum())})
            path=directory/f"receiver_{receiver_id}_cir_seed{seed}.csv"; headers=["delay_ns","baseline"]+[f"accelerated_limit_{point['validation_limit']:g}" for point in operating_points]
            np.savetxt(path,np.column_stack(columns),delimiter=",",header=",".join(headers),comments="")
            if "reflections" in test:
                counts = test["reflections"][indices]
                component_columns = [times]
                for selected in (counts == 0, counts > 0, counts < 0):
                    ct, cw = data.weighted_impulses(exact_times, exact_weights, selected)
                    lookup = dict(zip(ct.tolist(), cw.tolist()))
                    component_columns.append(np.asarray([lookup.get(value, 0.0) for value in times]))
                np.savetxt(directory/f"receiver_{receiver_id}_reflection_cir_seed{seed}.csv",
                           np.column_stack(component_columns), delimiter=",",
                           header="delay_ns,non_reflected,reflected,unknown", comments="")
            receivers[str(receiver_id)]={"receiver_id":receiver_id,"display_name":f"Receiver {receiver_id+1} (ID {receiver_id})","receiver_rays":int(mask.sum()),"operating_points":rows}
        per_job[domain]={"phase":record["phase"],"scene_family":record["scene_family"],"scene":record["scene"],"geometry_hash":record["geometry_hash"],
                         "a":float(record["a"]),"b":float(record["b"]),"c":float(record["c"]),"albedo":float(record["albedo"]),"test_rays":launched,
                         "obstacle_descriptors": record.get("obstacle_descriptors", []),
                         "receiver_rays":int((positive&domain_mask).sum()),"receivers":receivers}
    return {"definition":"exact irregular receiver arrival timestamps and weighted impulses per test job/receiver; accelerated curves remove rays killed by the active fixed or validation-selected policy",
            "metric_bin_width_ns":args.cir_bin_ns,"water_refractive_index":args.water_refractive_index,
            "normalization":"CSV powers are arrival weight divided by launched test rays; publication CIR uses one baseline irregular-time integral",
            "pooling":"disabled: CIR is computed independently for every job and receiver","per_job":per_job}


def predictive_metrics(probabilities, labels):
    probabilities=np.clip(np.asarray(probabilities),1e-7,1-1e-7); labels=np.asarray(labels)
    if not len(probabilities):
        return {"count":0,"auc":None,"logloss":None,"brier":None}
    return {"count":int(len(probabilities)),
            "auc":float(roc_auc_score(labels,probabilities)) if np.unique(labels).size==2 else None,
            "logloss":float(log_loss(labels,probabilities,labels=[0,1])),"brier":float(brier_score_loss(labels,probabilities))}


def export_probability_cdf_data(bundle, operating_points, output_directory, seed, args):
    """Persist test-set probabilities used by the two empirical CDF figures.

    ``decision_window`` removes state k=0 in exactly the same way as the
    termination policy. Rays without an eligible finite state are omitted from
    the ray-minimum CDF rather than being represented by an artificial value.
    """
    eligible=decision_window(bundle["matrix"],args)
    finite=np.isfinite(eligible); labels=np.asarray(bundle["labels"],dtype=bool)
    state_hit=eligible[finite&labels[:,None]]
    state_miss=eligible[finite&~labels[:,None]]
    valid_rays=finite.any(axis=1)
    ray_minimum=np.min(eligible,axis=1)
    ray_min_hit=ray_minimum[valid_rays&labels]
    ray_min_miss=ray_minimum[valid_rays&~labels]

    data_path=output_directory/f"test_probability_cdf_data_seed{seed}.npz"
    np.savez_compressed(
        data_path,
        state_hit=np.asarray(state_hit,dtype=np.float32),
        state_miss=np.asarray(state_miss,dtype=np.float32),
        ray_min_hit=np.asarray(ray_min_hit,dtype=np.float32),
        ray_min_miss=np.asarray(ray_min_miss,dtype=np.float32),
    )
    thresholds=[{"validation_limit":float(point["validation_limit"]),
                 "threshold":float(point["threshold"])} for point in operating_points]
    return {
        "data_file":data_path.name,
        "launch_state_excluded":True,
        "first_eligible_state":int(args.first_decision_state),
        "decision_stride":int(args.decision_stride),
        "state_level_definition":f"finite predicted hit probabilities at scheduled states k={args.first_decision_state}+n*{args.decision_stride}",
        "ray_level_definition":"minimum finite predicted hit probability over scheduled states for each ray",
        "counts":{"state_hit":int(len(state_hit)),"state_miss":int(len(state_miss)),
                  "ray_min_hit":int(len(ray_min_hit)),"ray_min_miss":int(len(ray_min_miss)),
                  "rays_without_eligible_state":int((~valid_rays).sum())},
        "thresholds":thresholds,
        "figures":[f"test_state_probability_cdf_seed{seed}.png",
                   f"test_ray_minimum_probability_cdf_seed{seed}.png"],
    }


def inference_workload(bundle, args):
    rays=int(len(bundle["segments"])); evaluated=int(bundle["evaluated_states"])
    return {
        "first_decision_state":int(args.first_decision_state),
        "decision_stride":int(args.decision_stride),
        "total_trace_states":int(bundle["total_states"]),
        "trace_rays":rays,
        "model_evaluated_states":evaluated,
        "model_evaluations_per_ray":float(evaluated/max(rays,1)),
        "model_evaluation_fraction":float(bundle["model_evaluation_fraction"]),
        "bypassed_state_fraction":float(1.0-bundle["model_evaluation_fraction"]),
    }


def evaluate_fixed_threshold(model, records, statistics, args, device, geometries, output_directory, seed):
    """Run an unchanged checkpoint and threshold on one external dataset."""
    test=collect_replay(model,records,args,device,geometries)
    groups=channel_groups(test,args); threshold=float(args.threshold)
    killed=kill_mask(test["matrix"],threshold,args)
    result=policy_metrics(test["matrix"],test["labels"],test["segments"],threshold,test["weights"],args)
    result.update(distortion_metrics(test,groups,killed,args,True))
    uncertainty=ray_level_uncertainty(test,groups,killed,args,seed+10007)
    result["ray_level_uncertainty"]=uncertainty
    result["power_loss_max_job"]=worst_job_power_loss(test,killed)
    result["validation_limit"]=float(args.threshold_budget)
    operating=[result]

    policy={
        "mode":"external_fixed_threshold_inference",
        "threshold":threshold,
        "source_validation_power_loss_budget":float(args.threshold_budget),
        "selection_on_external_data":False,
        "external_dataset_usage":"metrics only; every discovered ray is evaluated",
        "termination_rule":f"evaluate states {args.first_decision_state}, {args.first_decision_state+args.decision_stride}, ... and terminate when p_hit < threshold",
    }
    policy_path=output_directory/f"external_fixed_threshold_policy_seed{seed}.csv"
    with policy_path.open("w",newline="",encoding="utf-8") as stream:
        fields=["threshold","source_validation_power_loss_budget","power_loss","segment_savings","cir_divergence_max","cir_divergence_mean","cir_l1_relative_error_max","rms_delay_spread_relative_error_max"]
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        writer.writerow({"threshold":threshold,"source_validation_power_loss_budget":args.threshold_budget,
                         **{key:result[key] for key in fields[2:]}})

    uncertainty_path=output_directory/f"external_test_ray_bootstrap_uncertainty_seed{seed}.csv"
    fields=["quantity","domain","receiver_id","point_estimate","bootstrap_mean","bootstrap_variance","bootstrap_se","ci95_low","ci95_high","analytic_absolute_lost_power_variance","bootstrap_absolute_lost_power_variance"]
    with uncertainty_path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for row in uncertainty["per_job_power_loss"]:
            bootstrap=row["bootstrap"]
            writer.writerow({"quantity":"relative_power_loss","domain":row["domain"],"receiver_id":"",
                             "point_estimate":row["point_estimate"],"bootstrap_mean":bootstrap["mean"],
                             "bootstrap_variance":bootstrap["variance"],"bootstrap_se":bootstrap["se"],
                             "ci95_low":bootstrap["ci95"][0],"ci95_high":bootstrap["ci95"][1],
                             "analytic_absolute_lost_power_variance":row["analytic_absolute_lost_power_variance"],
                             "bootstrap_absolute_lost_power_variance":row["absolute_lost_power_bootstrap"]["variance"]})
        for row in uncertainty["per_job_receiver_divergence"]:
            bootstrap=row["bootstrap"]
            writer.writerow({"quantity":f"{args.divergence}_divergence","domain":row["domain"],"receiver_id":row["receiver_id"],
                             "point_estimate":row["point_estimate"],"bootstrap_mean":bootstrap["mean"],
                             "bootstrap_variance":bootstrap["variance"],"bootstrap_se":bootstrap["se"],
                             "ci95_low":bootstrap["ci95"][0],"ci95_high":bootstrap["ci95"][1]})
    if args.generate_plots:
        plots.plot_bootstrap_uncertainty(operating,output_directory/f"external_test_ray_bootstrap_uncertainty_seed{seed}.png",args.divergence)

    finite=np.isfinite(test["matrix"]); probabilities=test["matrix"][finite]
    point_labels=np.broadcast_to(test["labels"][:,None],test["matrix"].shape)[finite]
    cdf_diagnostics=export_probability_cdf_data(test,operating,output_directory,seed,args)
    results={"seed":seed,"phase":args.phase,
             "architecture":resolved_architecture(model,args),
             "split":{"mode":"external_test","note":"no split, fitting, or threshold selection on this dataset"},
             "config":json_safe_config(args),"threshold_policy":policy,"test_operating_points":operating,
             "test_metrics_scheduled_states":predictive_metrics(probabilities,point_labels),
             "probability_cdf":cdf_diagnostics,"inference_workload":inference_workload(test,args),"history":[],
             "plotting":{"figures_generated":bool(args.generate_plots),"plot_data_persisted":True,
                         "regenerate_command":f"python3 train.py --mode plots --root /unused --out {output_directory} --seeds {seed}"}}
    results["cir"]=export_cir(test,records,operating,args,output_directory,seed)
    if args.generate_plots:
        results["film_diagnostics"]=export_film_diagnostics(
            model,records,args,device,geometries,output_directory,seed
        )
    path=output_directory/f"results_seed{seed}.json"; write_json_atomic(path,results)
    if args.probability_fields:
        written=plots.plot_probability_fields(records,lambda record:query_probability_grid(model,record,args,device,geometries),
                                               output_directory,seed,split_mode="external_test",grid_z=args.probability_grid_z,
                                               grid_resolution=args.probability_grid_resolution)
        results["probability_fields"]=[str(item) for item in written]
        sampled_path=sampled_obstacle_ray_plot(
            model,records,args,device,geometries,output_directory,seed
        )
        results["sampled_obstacle_rays"]=str(sampled_path) if sampled_path else None
        write_json_atomic(path,results)
    if args.geometry_diagnostics:
        results["geometry_diagnostics"]=geometry_diagnostic_plots(
            model,records,args,device,geometries,output_directory,seed,"external_test"
        )
        write_json_atomic(path,results)
    return results


def evaluate(model, records, groups, statistics, history, args, device, geometries, output_directory, seed):
    validation=collect_replay(model,groups["validation"],args,device,geometries); test=collect_replay(model,groups["test"],args,device,geometries)
    operating,policy=select_operating_points(validation,test,args,output_directory,seed)
    finite=np.isfinite(test["matrix"]); probabilities=test["matrix"][finite]; point_labels=np.broadcast_to(test["labels"][:,None],test["matrix"].shape)[finite]
    cdf_diagnostics=export_probability_cdf_data(test,operating,output_directory,seed,args)
    results={"seed":seed,"phase":args.phase,"architecture":resolved_architecture(model,args),
             "split":{"mode":args.split_mode,"note":"thresholds use validation only; test is evaluation only"},"config":json_safe_config(args),
             "threshold_policy":policy,"test_operating_points":operating,"test_metrics_scheduled_states":predictive_metrics(probabilities,point_labels),
             "probability_cdf":cdf_diagnostics,"inference_workload":inference_workload(test,args),"history":history,
             "plotting":{"figures_generated":bool(args.generate_plots),"plot_data_persisted":True,
                         "regenerate_command":f"python3 train.py --mode plots --root /unused --out {output_directory} --seeds {seed}"}}
    results["cir"]=export_cir(test,groups["test"],operating,args,output_directory,seed)
    if args.generate_plots:
        results["film_diagnostics"]=export_film_diagnostics(
            model,groups["validation"],args,device,geometries,output_directory,seed
        )
    path=output_directory/f"results_seed{seed}.json"
    write_json_atomic(path,results)
    if args.probability_fields:
        written=plots.plot_probability_fields(
            records,
            lambda record: query_probability_grid(model,record,args,device,geometries),
            output_directory,
            seed,
            split_mode=args.split_mode,
            grid_z=args.probability_grid_z,
            grid_resolution=args.probability_grid_resolution,
        )
        results["probability_fields"]=[str(path) for path in written]
        sampled_path=sampled_obstacle_ray_plot(
            model,groups["test"],args,device,geometries,output_directory,seed
        )
        results["sampled_obstacle_rays"]=str(sampled_path) if sampled_path else None
        write_json_atomic(path,results)
    if args.geometry_diagnostics:
        results["geometry_diagnostics"]=geometry_diagnostic_plots(
            model,records,args,device,geometries,output_directory,seed,args.split_mode
        )
        write_json_atomic(path,results)
    return results


def load_checkpoint(path, args, device):
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    if checkpoint.get("model_family") != "fast_object_resmlp":
        raise ValueError(
            "This is not a Fast Model checkpoint. Legacy triangle-set checkpoints are "
            "intentionally incompatible because their inputs and learned weights have different shapes; "
            "retrain this branch from scratch."
        )
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError(
            f"Checkpoint architecture {checkpoint.get('architecture_version')!r} is not "
            f"Main Architecture {ARCHITECTURE_VERSION!r}. Train the Main Architecture from scratch and select "
            "a new validation threshold."
        )
    if checkpoint.get("feature_version") != data.OBJECT_FEATURE_VERSION:
        raise ValueError(
            f"Unsupported fast feature version {checkpoint.get('feature_version')!r}; "
            f"expected {data.OBJECT_FEATURE_VERSION!r}."
        )
    saved=checkpoint.get("config",{})
    saved_conditioning=saved.get("conditioning","film")
    expected_film=FILM_PARAMETERIZATION if saved_conditioning == "film" else None
    if checkpoint.get("film_parameterization") != expected_film:
        raise ValueError("Checkpoint conditioning/FiLM metadata is incompatible")
    if getattr(args,"mode",None)=="inference" and not all(
        key in saved for key in ("first_decision_state","decision_stride")
    ):
        raise ValueError(
            "Fixed-threshold inference requires a checkpoint that records its selective-tail "
            "schedule. Re-evaluate/retrain this older checkpoint and select a new threshold."
        )
    for key in (
        "width","blocks","block_type","set_width","context_width","pooled_width","conditioning",
        "max_obstacle_objects","max_receiver_objects","fourier_bands","fourier_scale",
        "first_decision_state","decision_stride",
    ):
        if key in saved: setattr(args,key,saved[key])
    model=make_model(checkpoint["statistics"],args,device); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    return model,checkpoint["statistics"]


def json_default(obj):
    """Convert NumPy/Path objects that the standard JSON encoder cannot serialize."""
    if isinstance(obj,np.integer):
        return int(obj)
    if isinstance(obj,np.floating):
        return float(obj)
    if isinstance(obj,np.bool_):
        return bool(obj)
    if isinstance(obj,np.ndarray):
        return obj.tolist()
    if isinstance(obj,Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_json_atomic(path, payload):
    """Write JSON without exposing a truncated final file on interruption."""
    path=Path(path); temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(payload,indent=2,default=json_default),encoding="utf-8")
    temporary.replace(path)


def json_safe_config(args):
    return {key:(str(value) if isinstance(value,Path) else value) for key,value in vars(args).items()}


def main(argv=None):
    global INFERENCE_PROFILER
    args=arguments(argv); output=Path(args.out).expanduser().resolve()
    if args.mode=="plots" or args.generate_plots or args.probability_fields or args.geometry_diagnostics:
        load_plots()
    if args.clean and args.mode!="train": raise ValueError("--clean is only valid with --mode train")
    if args.clean and output.exists(): shutil.rmtree(output)
    output.mkdir(parents=True,exist_ok=True)
    if args.mode=="plots":
        seeds=[int(value) for value in args.seeds.split(",") if value.strip()]
        for seed in seeds:
            results=json.loads((output/f"results_seed{seed}.json").read_text())
            plot_divergence=results.get("config",{}).get("divergence",args.divergence)
            history=results.get("history",[])
            if history:
                print(plots.plot_training(history,output/f"training_validation_loss_seed{seed}.png"))
            operating=results.get("test_operating_points",[])
            if operating:
                suffix="external_test" if results.get("split",{}).get("mode")=="external_test" else "test"
                print(plots.plot_bootstrap_uncertainty(
                    operating,output/f"{suffix}_ray_bootstrap_uncertainty_seed{seed}.png",plot_divergence
                ))
            curve_path=output/f"validation_threshold_policy_seed{seed}.csv"
            if curve_path.exists() and operating:
                with curve_path.open(newline="",encoding="utf-8") as stream:
                    curve=[{key:float(value) for key,value in row.items()} for row in csv.DictReader(stream)]
                print(plots.plot_tradeoff(
                    curve,operating,output/f"validation_constrained_threshold_selection_seed{seed}.png",plot_divergence
                ))
            film=results.get("film_diagnostics",{})
            if film.get("rows"):
                print(plots.plot_film_modulation(
                    film["rows"],output/f"film_gamma_beta_by_context_seed{seed}.png"
                ))
                for path in plots.plot_hg_film_heatmaps(film["rows"],output,seed).values(): print(path)
            for path in plots.generate_publication_figures(output,results,seed,args.max_delay_ns,args.dpi): print(path)
        return
    specifications=data.discover(args.root,args.phase,args.include_groups,args.max_domains)
    inventory={"jobs":len(specifications),"phases":sorted({item["phase"] for item in specifications}),"scene_families":sorted({item["scene_family"] for item in specifications})}
    write_json_atomic(output/"data_inventory.json",inventory); print(json.dumps(inventory,indent=2))
    if args.mode=="audit": return
    cache=Path(args.cache_dir).expanduser().resolve() if args.cache_dir else output/"cache"
    records=[data.prepare_scene(specification,cache,args) for specification in specifications]
    if args.mode=="inference": print(f"external inference on all rays from {len(records)} jobs; no data split")
    device=choose_device(args.device)
    seeds=[int(value) for value in args.seeds.split(",") if value.strip()] or [args.seed]
    summaries=[]; geometries=None; groups=None; described=False
    for seed in seeds:
        np.random.seed(seed)
        if args.mode!="inference":
            if args.resplit_per_seed: args.split_seed=seed
            groups,description=data.split_groups(records,args)
            if not described or args.resplit_per_seed: print(description); described=True
        checkpoint=Path(args.checkpoint).expanduser().resolve() if args.checkpoint else output/f"fast_object_resmlp_seed{seed}.pt"
        if args.mode=="train":
            if geometries is None: geometries=data.build_geometries(records,args,device)
            model,statistics,history=train_model(groups,args,device,output,geometries,seed)
        else:
            # Apply the checkpoint config BEFORE building scene geometry, which caches some of it.
            model,statistics=load_checkpoint(checkpoint,args,device); history=[]
            geometries=data.build_geometries(records,args,device)
        if args.profile_inference:
            INFERENCE_PROFILER=InferenceProfiler(args.profile_batches,args.profile_warmup_batches)
        if args.mode=="inference":
            results=evaluate_fixed_threshold(model,records,statistics,args,device,geometries,output,seed)
        else:
            results=evaluate(model,records,groups,statistics,history,args,device,geometries,output,seed)
        if INFERENCE_PROFILER is not None:
            profile=INFERENCE_PROFILER.summary()
            write_json_atomic(output/f"inference_profile_seed{seed}.json",profile)
            print("inference profile:",json.dumps(profile,indent=2))
            results["inference_profile"]=profile
            INFERENCE_PROFILER=None
        summaries.append(results)
        if args.generate_plots:
            for path in plots.generate_publication_figures(output,results,seed,args.max_delay_ns,args.dpi): print(path)
    summary={"seeds":seeds,"operating_points":[]}
    for index,point in enumerate(summaries[0]["test_operating_points"]):
        saving=[item["test_operating_points"][index]["segment_savings"] for item in summaries]
        loss=[item["test_operating_points"][index]["power_loss"] for item in summaries]
        worst=[item["test_operating_points"][index].get("power_loss_max_job",math.nan) for item in summaries]
        have_worst=not np.all(np.isnan(worst))
        summary["operating_points"].append({"validation_limit":point["validation_limit"],"segment_savings_median":float(np.median(saving)),"segment_savings_range":[float(np.min(saving)),float(np.max(saving))],
                                             "power_loss_pooled_median":float(np.median(loss)),"power_loss_pooled_range":[float(np.min(loss)),float(np.max(loss))],
                                             "power_loss_max_job_median":float(np.nanmedian(worst)) if have_worst else None,
                                             "power_loss_max_job_range":[float(np.nanmin(worst)),float(np.nanmax(worst))] if have_worst else None})
    write_json_atomic(output/"summary.json",summary); print(json.dumps(summary,indent=2,default=json_default))


if __name__ == "__main__":
    main()
