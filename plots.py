"""Create publication-style CIR figures from per-job CSV outputs.

This version keeps the visual design of the supplied plot_publication_cir.py,
but also:
  * shows one accelerated operating point instead of overlapping target curves;
  * bins exact arrival impulses using the run's metric CIR bin width before
    applying a common baseline normalization;
  * breaks lines across non-finite values and repeated/backward timestamps;
  * creates linear normalized-CIR figures.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import warnings
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/resmlp-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection as Line3DCollection3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection as Poly3DCollection3D
import numpy as np


WATER_NAMES = {
    (0.053, 0.003, 0.056): "Pure water",
    (0.114, 0.037, 0.151): "Clear ocean",
    (0.179, 0.219, 0.398): "Coastal ocean",
    (0.200, 0.800, 1.000): "Reference medium",
    (0.366, 1.824, 2.190): "Turbid water",
}

PHASE_GROUPS = {
    "hg": ["hg_g0.5", "hg_g0.8", "hg_g0.92"],
    "ff": ["ff_n1.04_mu3.201", "ff_n1.175_mu4.065"],
    "other": ["cos", "iso", "ray"],
}

PHASE_LABELS = {
    "hg_g0.5": r"HG, $g=0.5$",
    "hg_g0.8": r"HG, $g=0.8$",
    "hg_g0.92": r"HG, $g=0.92$",
    "ff_n1.04_mu3.201": r"FF, $n=1.04$, $\mu=3.201$",
    "ff_n1.175_mu4.065": r"FF, $n=1.175$, $\mu=4.065$",
    "cos": "Cosine",
    "iso": "Isotropic",
    "ray": "Rayleigh",
}

CURVE_COLORS = ["#d62728", "#1747ff", "#20b94b"]
CDF_COLORS = {"hit": "#0072B2", "miss": "#D55E00"}
THRESHOLD_COLORS = ["#6A3D9A", "#009E73", "#CC79A7", "#7F7F7F"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-delay-ns", type=float, default=1.0)
    parser.add_argument(
        "--bin-width-ns",
        type=float,
        default=None,
        help="Display bin width; defaults to cir.bin_width_ns from results JSON",
    )
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def _reflection_surface_summary(job):
    """Return a compact reflectance/finish label for reflection CIR figures.

    A single obstacle is shown as ``rho=...`` plus its finish.  If several
    obstacles share the same material, the common material is shown once.  If
    they differ, all unique reflectances/finishes are listed.  Legacy results
    without obstacle descriptors return an empty label rather than inventing a
    surface property.
    """
    descriptors = job.get("obstacle_descriptors") or []
    if not descriptors:
        return "", None

    materials = []
    for descriptor in descriptors:
        rho = descriptor.get("reflectance")
        finish = descriptor.get("finish")
        try:
            rho = float(rho) if rho is not None else None
        except (TypeError, ValueError):
            rho = None
        if rho is not None and not np.isfinite(rho):
            rho = None
        finish = str(finish).strip().lower() if finish not in (None, "") else None
        materials.append((rho, finish))

    unique = []
    for item in materials:
        if item not in unique:
            unique.append(item)

    labels = []
    metadata = []
    for rho, finish in unique:
        parts = []
        if rho is not None:
            parts.append(rf"$\rho={rho:.2f}$")
        if finish:
            parts.append(finish.capitalize())
        if parts:
            labels.append(", ".join(parts))
        metadata.append({"reflectance": rho, "finish": finish})

    if not labels:
        return "", metadata
    if len(labels) == 1:
        return labels[0], metadata
    return "; ".join(labels), metadata


def plot_reflection_cirs(run, results, seed=0, bin_width_ns=0.05, dpi=220):
    """Baseline CIR components, not conditional/unit-area delay distributions.

    Both curves use launched test rays as denominator and the first
    non-reflected receiver arrival as their shared time origin. Scattering
    is allowed in both components. Old exports without counts are skipped.
    """
    if not np.isfinite(bin_width_ns) or bin_width_ns <= 0:
        raise ValueError("Reflection CIR bin width must be positive")
    run = Path(run)
    written = []
    for domain, job in results["cir"]["per_job"].items():
        for receiver_id in job["receivers"]:
            source = run / "cir_by_job" / domain / f"receiver_{receiver_id}_reflection_cir_seed{seed}.csv"
            if not source.exists():
                continue
            values = np.atleast_1d(np.genfromtxt(source, delimiter=",", names=True))
            if not len(values):
                continue
            if np.any(values["unknown"] > 0):
                # Never silently assign unknown reflection history to zero.
                warnings.warn(f"Skipping reflection CIR with unknown reflection counts: {source}")
                continue
            times = values["delay_ns"]
            non = values["non_reflected"]
            ref = values["reflected"]
            positive = non > 0
            if positive.any():
                t0 = float(times[positive].min())
                origin = "first non-reflected arrival"
            elif np.any(ref > 0):
                t0 = float(times[ref > 0].min())
                origin = "first reflected arrival (no non-reflected arrivals)"
            else:
                continue
            delay = times - t0
            # Preserve negative reflected delays if they precede this origin.
            first = min(0.0, np.floor(delay.min()/bin_width_ns)*bin_width_ns)
            edges = np.arange(first, delay.max()+2*bin_width_ns, bin_width_ns)
            x = (edges[:-1]+edges[1:])/2
            curves = [np.histogram(delay, edges, weights=w)[0]/bin_width_ns for w in (non, ref)]
            assert np.isclose(sum(c.sum()*bin_width_ns for c in curves), (non+ref).sum())
            output = run / "reflection_cir" / domain
            output.mkdir(parents=True, exist_ok=True)
            base = output / f"receiver_{receiver_id}_reflection_cir_seed{seed}"
            np.savetxt(base.with_suffix(".csv"), np.column_stack([x, *curves]), delimiter=",",
                       header="delay_after_origin_ns,non_reflected_per_ns,reflected_per_ns", comments="")
            surface_label, surface_metadata = _reflection_surface_summary(job)
            metadata = {
                "origin_absolute_ns": t0, "origin": origin, "bin_width_ns": bin_width_ns,
                "normalization": "arrival weight / (launched test rays * bin width ns)",
                "non_reflected_energy": float(non.sum()), "reflected_energy": float(ref.sum()),
                "definitions": "non_reflected: reflections=0; reflected: reflections>=1; scattering allowed in both"
            }
            if surface_metadata:
                metadata["obstacle_surface_materials"] = surface_metadata
            base.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
            for scale in ("linear", "log"):
                fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
                for ax, curve, label, color, style in zip(axes, curves, ["Non-reflected", "Reflected"],
                                                     ["#1747ff", "#d62728"], ["-", "--"]):
                    displayed = np.where(curve > 0, curve, np.nan) if scale == "log" else curve
                    ax.plot(x, displayed, color=color, linestyle=style, linewidth=1.1,
                            marker="." if scale == "log" else None, markersize=2.5, label=label)
                    ax.set_yscale(scale if np.any(curve > 0) else "linear")
                    if scale == "linear" or not np.any(curve > 0):
                        ax.set_ylim(bottom=0)
                    ax.set_xlim(edges[0], min(1.0, edges[-1]) if label == "Non-reflected" else edges[-1])
                    ax.set_xlabel(f"Delay after {origin} (ns)", fontsize=9)
                    ax.set_ylabel(r"CIR $h(t)$ (ns$^{-1}$)")
                    ax.set_title(f"{'(a)' if label == 'Non-reflected' else '(b)'} {label} rays")
                    ax.grid(alpha=0.25)
                    if not np.any(curve > 0):
                        ax.text(0.5, 0.5, f"No {label.lower()} arrival energy", transform=ax.transAxes,
                                ha="center", fontsize=9)
                title = f"{job['scene']} — {job['phase']} — receiver {receiver_id}"
                if surface_label:
                    title += f" — {surface_label}"
                fig.suptitle(title)
                fig.text(0.5, 0.02, "Shared first non-reflected time origin when available; per launched ray; panel axis ranges differ", ha="center", fontsize=8)
                fig.tight_layout(rect=(0, 0.055, 1, 0.95))
                for suffix in ("png", "svg"):
                    path = output / f"{base.name}_{scale}.{suffix}"
                    fig.savefig(path, dpi=dpi, bbox_inches="tight")
                    written.append(path)
                plt.close(fig)
    return written


def publication_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.65,
            "savefig.transparent": False,
        }
    )


def close_water(a, b, c):
    candidate = np.asarray([a, b, c], dtype=float)
    for values, name in WATER_NAMES.items():
        if np.allclose(candidate, values, rtol=0.0, atol=5e-4):
            return values, name
    values = (float(a), float(b), float(c))
    return values, rf"Medium, $c={c:g}\,\mathrm{{m}}^{{-1}}$"


def job_index(results):
    """Keep every job instead of silently overwriting duplicate water/phase jobs."""
    indexed = defaultdict(list)
    for domain, job in results["cir"]["per_job"].items():
        water_key, water_name = close_water(job["a"], job["b"], job["c"])
        indexed[(water_key, job["phase"])].append((domain, job, water_name))
    for entries in indexed.values():
        entries.sort(key=lambda entry: entry[0])
    return dict(indexed)


def load_response(run, domain, receiver_id, seed):
    path = run / "cir_by_job" / domain / f"receiver_{receiver_id}_cir_seed{seed}.csv"
    if not path.exists():
        print(f"Missing file: {path}")
        return None

    names = path.open(encoding="utf-8").readline().strip().split(",")
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    if table.size == 0:
        return None
    table = np.atleast_2d(table)

    delay = table[:, 0].astype(float)
    curves = {
        name: table[:, index].astype(float)
        for index, name in enumerate(names[1:], start=1)
    }
    if "baseline" not in curves:
        raise ValueError(f"'baseline' column not found in {path}")

    finite = np.isfinite(delay) & np.isfinite(curves["baseline"])
    delay = delay[finite]
    curves = {name: values[finite] for name, values in curves.items()}
    order = np.argsort(delay, kind="stable")
    delay = delay[order]
    curves = {name: values[order] for name, values in curves.items()}

    occupied = np.flatnonzero(curves["baseline"] > 0)
    if not len(occupied):
        return None

    delay = delay - float(delay[occupied[0]])
    valid = delay >= 0
    return delay[valid], {name: values[valid] for name, values in curves.items()}


def bin_impulses(delay, curves, bin_width_ns, max_delay_ns):
    """Turn exact arrival impulses into a regular, physically plottable CIR."""
    if not np.isfinite(bin_width_ns) or bin_width_ns <= 0:
        raise ValueError("CIR display bin width must be positive")
    edges = np.arange(0.0, max_delay_ns + bin_width_ns * 1.0001, bin_width_ns)
    if len(edges) < 2:
        edges = np.asarray([0.0, max_delay_ns], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    binned = {
        name: np.histogram(delay, bins=edges, weights=np.asarray(values, dtype=float))[0]
        for name, values in curves.items()
    }
    return centers, binned


def normalize_binned_cir(curves, bin_width_ns, baseline_energy=None):
    """Normalize one common baseline scale, while retaining accelerated energy loss."""
    if baseline_energy is None:
        baseline_energy = np.sum(curves["baseline"])
    scale = float(baseline_energy * bin_width_ns)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Baseline CIR has no positive binned normalization scale")
    return {name: np.asarray(values, dtype=float) / scale for name, values in curves.items()}


def prepare_display_response(delay, curves, bin_width_ns, max_delay_ns):
    """Use regular histogram CSVs directly; bin legacy irregular impulses once."""
    delay = np.asarray(delay, dtype=float)
    differences = np.diff(delay)
    positive = differences[differences > 0]
    regular = bool(
        len(positive)
        and np.allclose(
            positive,
            np.median(positive),
            rtol=1e-5,
            atol=max(1e-12, abs(float(np.median(positive))) * 1e-8),
        )
    )
    baseline_energy = float(np.sum(curves["baseline"]))
    if regular:
        effective_width = float(np.median(positive))
        mask = (delay >= 0) & (delay <= max_delay_ns)
        return (
            delay[mask],
            {name: np.asarray(values, dtype=float)[mask] for name, values in curves.items()},
            effective_width,
            baseline_energy,
        )
    centers, binned = bin_impulses(delay, curves, bin_width_ns, max_delay_ns)
    return centers, binned, float(bin_width_ns), baseline_energy


def operating_curves(results):
    """Return one accelerated curve for the clean two-curve comparison.

    Use the largest requested validation budget.  In the current run all three
    budgets selected the same threshold, so this is numerically identical to
    the 0.1% and 0.5% columns.
    """
    points = results["test_operating_points"]
    if not points:
        raise ValueError("No test operating points were found")
    point = max(points, key=lambda item: float(item["validation_limit"]))
    limit = float(point["validation_limit"])
    return [
        {
            "threshold": float(point["threshold"]),
            "limit": limit,
            "color": "#d62728",
            "key": f"accelerated_limit_{limit:g}",
        }
    ]


def clean_xy(delay, values, mask):
    x = np.asarray(delay[mask], dtype=float).copy()
    y = np.asarray(values[mask], dtype=float).copy()
    finite = np.isfinite(x) & np.isfinite(y)
    x[~finite] = np.nan
    y[~finite] = np.nan
    # Repeated/backward timestamps should not be joined by a misleading segment.
    if len(x) > 1:
        breaks = np.flatnonzero(np.diff(x) <= 0) + 1
        x[breaks] = np.nan
        y[breaks] = np.nan
    return x, y


def arrivals(job, receiver_id):
    return int(job.get("receivers", {}).get(str(receiver_id), {}).get("receiver_rays", 0))


def decorate_panel(ax, max_delay_ns, bottom=None):
    ax.set_xlim(0, max_delay_ns)
    ax.set_xticks(np.arange(0, max_delay_ns + 0.001, 0.1))
    if bottom is not None:
        ax.set_ylim(bottom=bottom)
    ax.grid(True, color="0.78", linewidth=0.45, alpha=0.85)
    ax.tick_params(direction="in", width=0.6, length=3, labelsize=7.2)
    for spine in ax.spines.values():
        spine.set_linewidth(0.65)


def annotate_arrivals(ax, count):
    ax.text(
        0.96,
        0.94,
        rf"$N_{{\rm arr}}={count:,}$",
        ha="right",
        va="top",
        transform=ax.transAxes,
        fontsize=7.2,
        bbox={
            "boxstyle": "square,pad=0.18",
            "facecolor": "white",
            "edgecolor": "0.35",
            "linewidth": 0.55,
        },
    )


def draw_panel(
    ax,
    payload,
    job,
    receiver_id,
    curve_specs,
    max_delay_ns,
    bin_width_ns,
):
    if payload is None:
        ax.text(0.5, 0.5, "No receiver arrivals", ha="center", va="center", transform=ax.transAxes)
        return

    source_delay, source_curves = payload
    delay, binned_curves, effective_width, baseline_energy = prepare_display_response(
        source_delay, source_curves, bin_width_ns, max_delay_ns
    )
    curves = normalize_binned_cir(
        binned_curves,
        effective_width,
        baseline_energy=baseline_energy,
    )
    mask = np.ones(len(delay), dtype=bool)
    if not len(delay):
        ax.text(0.5, 0.5, "No arrivals in displayed interval", ha="center", va="center", transform=ax.transAxes)
        return

    x, baseline = clean_xy(delay, curves["baseline"], mask)
    finite_count = int(np.count_nonzero(np.isfinite(x) & np.isfinite(baseline)))
    stride = max(1, finite_count // 50)
    finite_indices = np.flatnonzero(np.isfinite(x) & np.isfinite(baseline))[::stride]
    ax.plot(
        x[finite_indices],
        baseline[finite_indices],
        linestyle="none",
        marker="o",
        markersize=2.8,
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=0.6,
        zorder=5,
    )

    for index, spec in enumerate(curve_specs):
        key = spec["key"]
        if key not in curves:
            print(f"Missing column {key!r}; available columns: {', '.join(curves)}")
            continue
        curve_x, curve_y = clean_xy(delay, curves[key], mask)
        ax.plot(curve_x, curve_y, color=spec["color"], linewidth=1.3, zorder=3 + index)

    annotate_arrivals(ax, arrivals(job, receiver_id))
    decorate_panel(ax, max_delay_ns, bottom=0)


def legend_items(curve_specs):
    items = [
        Line2D(
            [],
            [],
            color="black",
            marker="o",
            markerfacecolor="white",
            markersize=3,
            linewidth=0,
            label="Baseline MCRT",
        )
    ]
    items.extend(
        Line2D([], [], color=spec["color"], linewidth=1.2, label="Accelerated")
        for spec in curve_specs
    )
    return items


def available_media(indexed):
    return sorted({key[0] for key in indexed}, key=lambda values: values[2])


def safe_name(value):
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    return text.strip("._-") or "unnamed_scene"


def indexes_by_scene(indexed):
    """Split the water/phase index into explicitly named scene collections."""
    scene_names = sorted(
        {
            str(job.get("scene") or domain)
            for entries in indexed.values()
            for domain, job, _ in entries
        }
    )
    output = []
    for scene_name in scene_names:
        scene_index = {}
        for key, entries in indexed.items():
            selected = [
                entry
                for entry in entries
                if str(entry[1].get("scene") or entry[0]) == scene_name
            ]
            if selected:
                scene_index[key] = selected
        output.append((scene_name, scene_index))
    return output


def create_group_figure(
    run,
    indexed,
    curve_specs,
    group_name,
    phases,
    receiver_id,
    seed,
    max_delay_ns,
    bin_width_ns,
    dpi,
    scene_name,
    duplicate_index,
):
    media = available_media(indexed)
    rows, columns = len(media), len(phases)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(3.25 * columns, 2.18 * rows),
        sharex="col",
        squeeze=False,
    )

    for row, water_key in enumerate(media):
        water_name = WATER_NAMES.get(water_key, rf"$c={water_key[2]:g}\,\mathrm{{m}}^{{-1}}$")
        for column, phase in enumerate(phases):
            ax = axes[row, column]
            choices = indexed.get((water_key, phase), [])
            if duplicate_index >= len(choices):
                ax.set_visible(False)
                continue
            domain, job, _ = choices[duplicate_index]
            payload = load_response(run, domain, receiver_id, seed)
            draw_panel(
                ax,
                payload,
                job,
                receiver_id,
                curve_specs,
                max_delay_ns,
                bin_width_ns,
            )

            if row == 0:
                ax.set_title(PHASE_LABELS.get(phase, phase), fontsize=9.5, pad=5)
            if column == 0:
                ax.set_ylabel("Normalized CIR (ns$^{-1}$)", fontsize=8.2)
                ax.text(
                    -0.33,
                    0.5,
                    water_name + "\n" + rf"$c={water_key[2]:g}\,\mathrm{{m}}^{{-1}}$",
                    ha="center",
                    va="center",
                    rotation=90,
                    transform=ax.transAxes,
                    fontsize=8.2,
                )
            if row == rows - 1:
                ax.set_xlabel("Delay after first arrival (ns)", fontsize=8.2)

    figure.legend(
        handles=legend_items(curve_specs),
        loc="upper center",
        ncol=1 + len(curve_specs),
        frameon=False,
        fontsize=8.3,
        bbox_to_anchor=(0.55, 0.995),
        handlelength=2.3,
        columnspacing=1.2,
    )
    figure.suptitle(
        f"{scene_name} — Receiver {receiver_id + 1}: normalized per-scene channel impulse responses",
        fontsize=11.5,
        y=1.025,
    )
    figure.text(
        0.57,
        0.018,
        r"Time origin: first baseline receiver arrival ($t=0$)",
        ha="center",
        va="center",
        fontsize=7.5,
    )
    figure.subplots_adjust(left=0.15, right=0.99, bottom=0.085, top=0.94, hspace=0.34, wspace=0.18)

    output = run / "publication_cir"
    output.mkdir(parents=True, exist_ok=True)
    duplicate = "" if duplicate_index == 0 else f"_part{duplicate_index + 1}"
    path = output / (
        f"scene_{safe_name(scene_name)}_receiver_{receiver_id}_{group_name}_"
        f"irregular_time_cir{duplicate}_seed{seed}.png"
    )
    figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def create_single_phase_figure(
    run,
    indexed,
    curve_specs,
    phase,
    receiver_id,
    seed,
    max_delay_ns,
    bin_width_ns,
    dpi,
    scene_name,
    duplicate_index,
):
    media = available_media(indexed)
    present_media = [
        water
        for water in media
        if duplicate_index < len(indexed.get((water, phase), []))
    ]
    panel_count = len(present_media)
    columns = min(3, max(1, panel_count))
    rows = max(1, int(np.ceil(panel_count / columns)))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(3.6 * columns, 2.8 * rows + 1.25),
        squeeze=False,
    )

    shown = 0
    for water_key in present_media:
        choices = indexed.get((water_key, phase), [])
        if duplicate_index >= len(choices) or shown >= rows * columns:
            continue
        ax = axes.flat[shown]
        domain, job, _ = choices[duplicate_index]
        payload = load_response(run, domain, receiver_id, seed)
        draw_panel(
            ax,
            payload,
            job,
            receiver_id,
            curve_specs,
            max_delay_ns,
            bin_width_ns,
        )

        water_name = WATER_NAMES.get(water_key, "Optical medium")
        ax.set_title(
            water_name
            + "\n"
            + rf"$a={water_key[0]:g}$, $b={water_key[1]:g}$, "
            + rf"$c={water_key[2]:g}\,\mathrm{{m}}^{{-1}}$",
            fontsize=9.2,
            pad=5,
        )
        if shown % columns == 0:
            ax.set_ylabel("Normalized CIR (ns$^{-1}$)", fontsize=8.5)
        if shown // columns == rows - 1:
            ax.set_xlabel("Delay after first arrival (ns)", fontsize=8.5)
        shown += 1

    for ax in axes.flat[shown:]:
        ax.set_visible(False)

    figure.legend(
        handles=legend_items(curve_specs),
        loc="upper center",
        ncol=1 + len(curve_specs),
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.94),
        handlelength=2.3,
        columnspacing=1.25,
    )
    figure.suptitle(
        f"{scene_name} — {PHASE_LABELS.get(phase, phase)}: "
        f"normalized per-scene CIR, Receiver {receiver_id + 1}",
        fontsize=12,
        y=0.985,
    )
    figure.text(
        0.5,
        0.018,
        r"Time origin: first baseline receiver arrival ($t=0$)",
        ha="center",
        va="center",
        fontsize=7.8,
    )
    figure.subplots_adjust(left=0.13, right=0.98, bottom=0.14, top=0.72, hspace=0.40, wspace=0.25)

    output = run / "publication_cir"
    output.mkdir(parents=True, exist_ok=True)
    safe_phase = phase.replace(".", "p")
    duplicate = "" if duplicate_index == 0 else f"_part{duplicate_index + 1}"
    path = output / (
        f"scene_{safe_name(scene_name)}_receiver_{receiver_id}_{safe_phase}_irregular_time_"
        f"water_comparison_cir{duplicate}_seed{seed}.png"
    )
    figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def generate_publication_figures(
    run,
    results,
    seed=0,
    max_delay_ns=1.0,
    dpi=220,
    bin_width_ns=None,
):
    """Drop-in publication entry point used by train.py.

    Exact arrival impulses are binned with the same width used by the CIR
    distortion metrics.  Only Baseline MCRT and one Accelerated curve (the
    largest requested validation budget) are shown.
    """
    publication_style()
    run = Path(run)
    bin_width_ns = (
        float(bin_width_ns)
        if bin_width_ns is not None
        else float(
            results["cir"].get(
                "bin_width_ns",
                results["cir"].get("metric_bin_width_ns", 0.01),
            )
        )
    )
    reflection_written = plot_reflection_cirs(run, results, seed, bin_width_ns, dpi)
    indexed = job_index(results)
    curve_specs = operating_curves(results)
    written = list(reflection_written)

    cdf = results.get("probability_cdf")
    if cdf:
        data_path = run / cdf["data_file"]
        if data_path.exists():
            with np.load(data_path) as source:
                written.extend(
                    plot_probability_cdfs(
                        {name: source[name] for name in source.files},
                        cdf.get("thresholds", results.get("test_operating_points", [])),
                        run,seed,dpi,
                        first_state=int(cdf.get("first_eligible_state",1)),
                        stride=int(cdf.get("decision_stride",1)),
                    )
                )
        else:
            print(f"Missing probability-CDF data file: {data_path}")

    for scene_name, scene_index in indexes_by_scene(indexed):
        receiver_ids = sorted(
            {
                int(receiver_id)
                for entries in scene_index.values()
                for _, job, _ in entries
                for receiver_id in job.get("receivers", {})
            }
        )
        duplicate_count = max(
            (len(entries) for entries in scene_index.values()), default=1
        )
        for receiver_id in receiver_ids:
            for duplicate_index in range(duplicate_count):
                for group_name, phases in PHASE_GROUPS.items():
                    present = any(
                        duplicate_index < len(scene_index.get((water, phase), []))
                        for water in available_media(scene_index)
                        for phase in phases
                    )
                    if not present:
                        continue
                    written.append(
                        create_group_figure(
                            run,
                            scene_index,
                            curve_specs,
                            group_name,
                            phases,
                            receiver_id,
                            seed,
                            max_delay_ns,
                            bin_width_ns,
                            dpi,
                            scene_name,
                            duplicate_index,
                        )
                    )

                if any(
                    duplicate_index
                    < len(scene_index.get((water, "hg_g0.92"), []))
                    for water in available_media(scene_index)
                ):
                    written.append(
                        create_single_phase_figure(
                            run,
                            scene_index,
                            curve_specs,
                            "hg_g0.92",
                            receiver_id,
                            seed,
                            max_delay_ns,
                            bin_width_ns,
                            dpi,
                            scene_name,
                            duplicate_index,
                        )
                    )
    return written


def _empirical_cdf(values):
    """Return sorted samples and right-continuous empirical CDF ordinates."""
    values=np.asarray(values,dtype=float)
    values=np.sort(values[np.isfinite(values)])
    if not len(values):
        return values,values
    return np.concatenate(([0.0],values)),np.arange(len(values)+1,dtype=float)/len(values)


def _threshold_lines(axis, operating_points):
    """Draw selected cutoffs, combining budgets that selected the same value."""
    grouped=[]
    for point in sorted(operating_points,key=lambda item:float(item["validation_limit"])):
        threshold=float(point["threshold"]); budget=100.0*float(point["validation_limit"])
        match=next((item for item in grouped if np.isclose(item[0],threshold,rtol=1e-10,atol=1e-14)),None)
        if match is None:
            grouped.append([threshold,[budget]])
        else:
            match[1].append(budget)
    for index,(threshold,budgets) in enumerate(grouped):
        budget_text=", ".join(f"{budget:g}%" for budget in budgets)
        suffix="budgets" if len(budgets)>1 else "budget"
        axis.axvline(
            threshold,color=THRESHOLD_COLORS[index%len(THRESHOLD_COLORS)],
            linestyle=(0,(4,2)),linewidth=1.25,alpha=.9,
            label=rf"$p_{{\mathrm{{cut}}}}={threshold:.3g}$ ({budget_text} {suffix})",
            zorder=2,
        )


def _plot_empirical_cdf(hit, miss, operating_points, path, xlabel, title, dpi):
    figure,axis=plt.subplots(figsize=(7.2,4.7),constrained_layout=True)
    for values,label,color,linestyle in (
        (hit,r"Receiver hit ($y=1$)",CDF_COLORS["hit"],"-"),
        (miss,r"Miss ($y=0$)",CDF_COLORS["miss"],"--"),
    ):
        x,y=_empirical_cdf(values)
        if len(x):
            axis.step(x,y,where="post",label=f"{label}, n={len(x)-1:,}",
                      color=color,linestyle=linestyle,linewidth=1.8,zorder=3)
    _threshold_lines(axis,operating_points)
    axis.set(xlabel=xlabel,ylabel="Empirical CDF",title=title,xlim=(0.0,1.0),ylim=(0.0,1.005))
    axis.set_xticks(np.linspace(0,1,6)); axis.set_yticks(np.linspace(0,1,6))
    axis.grid(True,which="major",color="0.86",linewidth=.65)
    axis.legend(frameon=False,fontsize=8.2,loc="lower right")
    path=Path(path)
    figure.savefig(path,dpi=dpi,bbox_inches="tight",facecolor="white")
    plt.close(figure)
    return path


def plot_probability_cdfs(
    distributions, operating_points, output_directory, seed, dpi=220,
    first_state=1, stride=1,
):
    """Render state-level and ray-minimum test-set probability ECDFs."""
    publication_style(); output_directory=Path(output_directory)
    state_path=output_directory/f"test_state_probability_cdf_seed{seed}.png"
    ray_path=output_directory/f"test_ray_minimum_probability_cdf_seed{seed}.png"
    _plot_empirical_cdf(
        distributions.get("state_hit",[]),distributions.get("state_miss",[]),
        operating_points,state_path,
        rf"Predicted hit probability $\hat{{p}}_{{i,k}}$, $k={first_state}+n\,{stride}$",
        "State-level predicted-probability distribution",dpi,
    )
    _plot_empirical_cdf(
        distributions.get("ray_min_hit",[]),distributions.get("ray_min_miss",[]),
        operating_points,ray_path,
        rf"Ray minimum over $k={first_state}+n\,{stride}$: $\min\hat{{p}}_{{i,k}}$",
        "Ray-level minimum predicted-probability distribution",dpi,
    )
    return [state_path,ray_path]


def plot_training(history, path):
    figure, axis = plt.subplots(figsize=(7.6, 4.8))
    epochs = [row["epoch"] for row in history]
    axis.plot(epochs, [row["train_loss"] for row in history], label="Train")
    axis.plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    axis.set(
        xlabel="Epoch",
        ylabel="Binary cross-entropy",
        title="ResMLP training history",
    )
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_film_modulation(rows, path):
    """Plot context-by-block RMS affine FiLM scales and shifts."""
    if not rows:
        raise ValueError("FiLM diagnostics require at least one context row")
    publication_style()
    gamma=np.asarray([row["gamma_rms"] for row in rows],dtype=float)
    beta=np.asarray([row["beta_rms"] for row in rows],dtype=float)
    if gamma.ndim != 2 or beta.shape != gamma.shape:
        raise ValueError("FiLM gamma/beta summaries must have matching context-by-block shapes")
    labels=[f"{row['phase']} | {row['medium']}" for row in rows]
    block_labels=[f"Block {index+1}" for index in range(gamma.shape[1])]
    height=max(4.5,0.34*len(rows)+2.2)
    figure,axes=plt.subplots(
        1,2,figsize=(12.2,height),constrained_layout=True,sharey=True,
    )
    panels=(
        (gamma,r"RMS affine scale $\gamma$"),
        (beta,r"RMS affine shift $\beta$"),
    )
    for axis,(values,title) in zip(axes,panels):
        maximum=max(float(np.nanmax(values)),np.finfo(float).eps)
        image=axis.imshow(
            values,aspect="auto",interpolation="nearest",cmap="magma",
            norm=Normalize(vmin=0.0,vmax=maximum),
        )
        axis.set_title(title)
        axis.set_xlabel("FiLM residual block")
        axis.set_xticks(np.arange(len(block_labels)),labels=block_labels,rotation=35,ha="right")
        axis.set_yticks(np.arange(len(labels)),labels=labels)
        axis.tick_params(labelsize=8)
        colorbar=figure.colorbar(image,ax=axis,pad=0.025,shrink=0.86)
        colorbar.set_label("RMS across states and channels")
        if values.size <= 120:
            threshold=0.58*maximum
            for row_index in range(values.shape[0]):
                for column_index in range(values.shape[1]):
                    value=float(values[row_index,column_index])
                    axis.text(
                        column_index,row_index,f"{value:.2g}",ha="center",va="center",
                        fontsize=7,color="white" if value>threshold else "black",
                    )
    axes[0].set_ylabel("Optical context")
    figure.suptitle(
        "Effective FiLM modulation by physical context and network depth",
        fontsize=13,
    )
    path=Path(path)
    figure.savefig(path,dpi=220,bbox_inches="tight",facecolor="white")
    plt.close(figure)
    return path


def _hg_phase_sort_key(phase):
    match=re.search(r"(?:^|_)g(-?[0-9]+(?:\.[0-9]+)?)",str(phase).lower())
    return float(match.group(1)) if match else -np.inf


def plot_hg_film_heatmaps(rows, output_directory, seed, preferred_phase="hg_g0.92"):
    """Write separate signed-mean gamma/beta heatmaps across known water types.

    The preferred HG phase is used when present. Otherwise the available HG
    phase with the largest parsed anisotropy factor is selected. Unknown media
    remain available in the JSON/overview plot but are omitted here so the rows
    retain the canonical water-type interpretation.
    """
    hg_rows=[row for row in rows if str(row.get("phase","")).lower().startswith("hg")]
    if not hg_rows:
        return {}
    phases=sorted({str(row["phase"]) for row in hg_rows},key=_hg_phase_sort_key)
    phase=preferred_phase if preferred_phase in phases else phases[-1]
    selected=[row for row in hg_rows if str(row["phase"])==phase and row.get("medium") in WATER_NAMES.values()]
    if not selected:
        return {}
    water_order={name:index for index,name in enumerate(WATER_NAMES.values())}
    selected.sort(key=lambda row:water_order[row["medium"]])
    output_directory=Path(output_directory)
    output_directory.mkdir(parents=True,exist_ok=True)
    safe_phase=safe_name(phase)
    paths={}
    for parameter,title,cmap in (
        ("gamma",r"Affine FiLM scale $\gamma$","coolwarm"),
        ("beta",r"Affine FiLM shift $\beta$","PuOr_r"),
    ):
        values=np.asarray([row[f"{parameter}_mean"] for row in selected],dtype=float)
        if values.ndim != 2:
            raise ValueError("HG FiLM summaries must be water-type-by-block matrices")
        if parameter=="gamma":
            display=values-1.0
            color_label=r"Signed mean $\gamma-1$ across validation states/channels"
            annotation=lambda value:f"{value+1.0:.3f}"
        else:
            display=values
            color_label=r"Signed mean $\beta$ across validation states/channels"
            annotation=lambda value:f"{value:.3f}"
        maximum=max(float(np.nanmax(np.abs(display))),1e-8)
        figure,axis=plt.subplots(
            figsize=(max(6.6,1.05*values.shape[1]+2.6),max(3.6,0.58*len(selected)+1.9)),
            constrained_layout=True,
        )
        image=axis.imshow(
            display,aspect="auto",interpolation="nearest",cmap=cmap,
            norm=TwoSlopeNorm(vmin=-maximum,vcenter=0.0,vmax=maximum),
        )
        axis.set_xticks(np.arange(values.shape[1]),labels=[f"Block {i+1}" for i in range(values.shape[1])])
        axis.set_yticks(np.arange(len(selected)),labels=[row["medium"] for row in selected])
        axis.set_xlabel("FiLM residual block")
        axis.set_ylabel("Water type")
        axis.set_title(f"{title} by water type — {PHASE_LABELS.get(phase,phase)}")
        threshold=0.52*maximum
        for row_index in range(display.shape[0]):
            for column_index in range(display.shape[1]):
                value=float(display[row_index,column_index])
                axis.text(
                    column_index,row_index,annotation(value),ha="center",va="center",
                    fontsize=8,color="white" if abs(value)>threshold else "black",
                )
        colorbar=figure.colorbar(image,ax=axis,pad=0.025,shrink=0.90)
        colorbar.set_label(color_label)
        path=output_directory/f"film_{parameter}_by_water_{safe_phase}_seed{seed}.png"
        figure.savefig(path,dpi=220,bbox_inches="tight",facecolor="white")
        plt.close(figure)
        paths[parameter]=path
    paths["phase"]=phase
    return paths


def plot_tradeoff(curve, operating_points, path, divergence_metric="js"):
    figure, axis = plt.subplots(figsize=(7.6, 4.8))
    divergences = np.asarray([row["cir_divergence_max"] for row in curve], dtype=float)
    finite = divergences[np.isfinite(divergences)]
    color_ceiling = float(np.max(finite)) if finite.size else 1.0
    color_values = np.where(np.isfinite(divergences), divergences, color_ceiling)
    color_floor = float(np.min(color_values))
    if color_ceiling <= color_floor:
        color_ceiling = color_floor + max(abs(color_floor), 1.0) * 1e-12
    color_norm = Normalize(vmin=color_floor, vmax=color_ceiling)
    points = axis.scatter(
        100 * np.asarray([row["power_loss_max_job"] for row in curve]),
        100 * np.asarray([row["segment_savings"] for row in curve]),
        c=color_values,
        cmap="viridis",
        norm=color_norm,
        s=24,
    )
    for point in operating_points:
        axis.scatter(
            100 * point["validation_power_loss"],
            100 * point["validation_segment_savings"],
            c=[point["validation_cir_divergence_max"]],
            cmap="viridis",
            norm=color_norm,
            marker="*",
            edgecolors="black",
            linewidths=0.7,
            s=130,
            label=f"target {100 * point['validation_limit']:g}%",
        )
    axis.set(
        xlabel="Validation received-power loss (%)",
        ylabel="Validation segment savings (%)",
        title="Constrained threshold selection",
    )
    colorbar = figure.colorbar(points, ax=axis, pad=0.02)
    colorbar.set_label(f"Worst validation {divergence_metric.upper()} divergence")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_bootstrap_uncertainty(operating_points, path, divergence_metric="js"):
    """Plot within-job ray-bootstrap CIs at the selected test operating points."""
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, max(len(operating_points), 1)))
    for color, point in zip(colors, operating_points):
        uncertainty = point["ray_level_uncertainty"]
        power_rows = uncertainty["per_job_power_loss"]
        divergence_rows = uncertainty["per_job_receiver_divergence"]
        if not power_rows or not divergence_rows:
            continue
        power = max(power_rows, key=lambda row: row["point_estimate"])
        divergence = max(divergence_rows, key=lambda row: row["point_estimate"])
        savings = 100.0 * float(point["segment_savings"])
        label = f"{100*float(point['validation_limit']):g}% budget"
        for axis, row, scale in ((axes[0], power, 100.0), (axes[1], divergence, 1.0)):
            estimate = scale * float(row["point_estimate"])
            low, high = row["bootstrap"]["ci95"]
            if low is None or high is None:
                error = None
            else:
                error = np.asarray([[max(0.0, estimate-scale*float(low))],
                                    [max(0.0, scale*float(high)-estimate)]])
            axis.errorbar(estimate, savings, xerr=error, fmt="o", color=color,
                          capsize=3.0, markersize=6, label=label)
    axes[0].set(xlabel="Worst-job relative power loss (%)", ylabel="Test segment savings (%)",
                title="Ray-bootstrap power-loss uncertainty")
    axes[1].set(xlabel=f"Worst-channel {divergence_metric.upper()} divergence", ylabel="Test segment savings (%)",
                title="Ray-bootstrap CIR-divergence uncertainty")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=8)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _draw_probability_geometry(axis, record):
    obstacle = np.asarray(record.get("obstacle", []), dtype=float)
    receiver = np.asarray(record.get("receiver", []), dtype=float)
    if obstacle.size:
        axis.add_collection(
            PolyCollection(
                obstacle[:, :, :2],
                facecolors=(0.44, 0.45, 0.46, 0.10),
                edgecolors=(0.20, 0.21, 0.22, 0.82),
                linewidths=0.55,
                label="Obstacle",
                zorder=4,
            )
        )
    if receiver.size:
        axis.add_collection(
            PolyCollection(
                receiver[:, :, :2],
                facecolors="none",
                edgecolors="black",
                linewidths=1.25,
                label="Receiver",
                zorder=10,
            )
        )


def _nearest_mesh_hit(origin, direction, triangles):
    """Return the nearest forward ray/triangle intersection, if one exists."""
    triangles = np.asarray(triangles, dtype=float)
    if triangles.size == 0:
        return None
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    edge_one = triangles[:, 1] - triangles[:, 0]
    edge_two = triangles[:, 2] - triangles[:, 0]
    pvec = np.cross(np.broadcast_to(direction, edge_two.shape), edge_two)
    determinant = np.einsum("ij,ij->i", edge_one, pvec)
    valid = np.abs(determinant) > 1e-10
    inverse = np.zeros_like(determinant)
    inverse[valid] = 1.0 / determinant[valid]
    tvec = origin - triangles[:, 0]
    u = np.einsum("ij,ij->i", tvec, pvec) * inverse
    qvec = np.cross(tvec, edge_one)
    v = np.einsum("j,ij->i", direction, qvec) * inverse
    distance = np.einsum("ij,ij->i", edge_two, qvec) * inverse
    valid &= (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1.0 + 1e-8) & (distance > 1e-8)
    if not np.any(valid):
        return None
    nearest = float(np.min(distance[valid]))
    return origin + nearest * direction


def _convex_hull_2d(points):
    """Return a counter-clockwise convex hull without an extra dependency."""
    points = np.unique(np.asarray(points, dtype=float), axis=0)
    if len(points) <= 2:
        return points
    points = points[np.lexsort((points[:, 1], points[:, 0]))]

    def cross(origin, one, two):
        return (one[0] - origin[0]) * (two[1] - origin[1]) - (
            one[1] - origin[1]
        ) * (two[0] - origin[0])

    lower = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in points[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1])


def plot_sampled_obstacle_rays(record, samples, path):
    """Plot two real trajectories with probabilities sampled along each ray."""
    if len(samples) != 2:
        raise ValueError("exactly two sampled rays are required")

    publication_style()
    figure = plt.figure(figsize=(10.6, 8.5))
    axis = figure.add_subplot(111, projection="3d")
    axis.set_proj_type("ortho")
    axis.view_init(elev=22, azim=-58)
    obstacle = np.asarray(record.get("obstacle", []), dtype=float)
    receiver = np.asarray(record.get("receiver", []), dtype=float)
    plotted_points = []

    if obstacle.size:
        axis.add_collection3d(Poly3DCollection3D(
            obstacle, facecolor="#d98c82", edgecolor="#8f3b32",
            linewidth=0.45, alpha=0.42,
        ))
        obstacle_center = obstacle.reshape(-1, 3).mean(axis=0)
        plotted_points.append(obstacle.reshape(-1, 3))

    # Draw the complete receiver mesh. Selecting a single triangle by receiver
    # ID can make a rectangular receiver appear as only half of its surface.
    if receiver.size:
        axis.add_collection3d(Poly3DCollection3D(
            receiver, facecolor="#67c5b3", edgecolor="#147c69",
            linewidth=0.75, alpha=0.60,
        ))
        receiver_center = receiver.reshape(-1, 3).mean(axis=0)
        plotted_points.append(receiver.reshape(-1, 3))

    ray_colors=("#58c5b7","#5aa5dc")
    ray_handles=[]
    probability_annotations=[]
    for index, sample in enumerate(samples):
        positions = np.asarray(sample["positions"], dtype=float)
        directions = np.asarray(sample["directions"], dtype=float)
        probability = np.asarray(sample["probability"], dtype=float)
        if not len(positions) or len(positions) != len(probability):
            raise ValueError("each sampled ray needs matched states and probabilities")

        hit_receiver = bool(sample["label"])
        target = receiver if hit_receiver else obstacle
        endpoint = _nearest_mesh_hit(positions[-1], directions[-1], target)
        if endpoint is None:
            endpoint = positions[-1] + 0.20 * directions[-1]
        points = np.asarray(sample.get("dense_positions", np.vstack((positions, endpoint))), dtype=float)
        dense_probability = np.asarray(sample.get("dense_probability", probability), dtype=float)
        dense_distance = np.asarray(
            sample.get("dense_distance", np.arange(len(dense_probability))), dtype=float,
        )
        if len(points) != len(dense_probability) or len(dense_distance) != len(dense_probability):
            raise ValueError("dense trajectory positions, distances, and probabilities must match")
        color=ray_colors[index]
        line,=axis.plot(
            *points.T,color=color,lw=2.4,ls="--",alpha=0.98,
        )
        marker_indices=np.unique(np.linspace(0,len(points)-1,min(4,len(points)),dtype=int))
        axis.scatter(
            *points[marker_indices].T,s=22,color=color,edgecolor="white",linewidth=0.55,
            depthshade=False,zorder=8,
        )
        if len(points) >= 2:
            arrow_start = 0.72 * points[-2] + 0.28 * points[-1]
            arrow_end = 0.45 * points[-2] + 0.55 * points[-1]
            vector = arrow_end - arrow_start
            axis.quiver(
                *arrow_start, *vector, color=color, linewidth=1.4,
                arrow_length_ratio=0.28, normalize=False,
            )
        endpoint_marker = "s" if hit_receiver else "X"
        axis.scatter(
            *endpoint, marker=endpoint_marker, s=55, color=color,
            edgecolor="white", linewidth=0.7, depthshade=False, zorder=9,
        )

        outcome = "Receiver hit" if hit_receiver else str(sample["outcome"]).replace("_", " ").title()
        for marker_number,marker_index in enumerate(marker_indices):
            if index and marker_number==0:
                continue
            probability_annotations.append((
                points[marker_index],float(np.clip(dense_probability[marker_index],0.0,1.0)),
                color,index,
            ))
        ray_handles.append(Line2D(
            [0],[0],color=color,lw=2.4,ls="--",marker="o",markersize=6,
            label=f"Ray {sample['ray_id']}: {outcome.lower()}",
        ))
        plotted_points.append(points)

    source = np.asarray(samples[0]["positions"], dtype=float)[0]
    axis.scatter(
        *source, marker="o", s=72, color="#f28e2b", edgecolor="white",
        linewidth=0.7, depthshade=False,
    )
    limits = np.vstack(plotted_points)
    low, high = limits.min(axis=0), limits.max(axis=0)
    span = np.maximum(high - low, 1e-6)
    padding = 0.08 * max(float(np.max(span)), 1e-3)
    axis.set_xlim(low[0] - padding, high[0] + padding)
    axis.set_ylim(low[1] - padding, high[1] + padding)
    axis.set_zlim(low[2] - padding, high[2] + padding)
    display_span = np.maximum(span, 0.42 * np.max(span))
    axis.set_box_aspect(display_span)
    label_offset = np.array([0.02, 0.02, 0.035]) * max(float(np.max(span)), 1.0)
    axis.text(*(source + label_offset), "Source", fontsize=9.5, color="#8a4b08")
    if obstacle.size:
        axis.text(*(obstacle_center + label_offset), "Obstacle", fontsize=8.5, color="#6f2924")
    if receiver.size:
        axis.text(*(receiver_center + label_offset), "Receiver", fontsize=8.5, color="#12624f")
    annotation_scale=max(float(np.max(span)),1.0)
    for point,value,color,index in probability_annotations:
        offset=np.array((-.045,-.012,.012) if index==0 else (.045,.012,.012))*annotation_scale
        label=f"{value:.2f}" if value>=0.01 else f"{value:.1e}"
        axis.text(
            *(point+offset),label,fontsize=7.2,color=color,ha="center",va="bottom",
            bbox={"boxstyle":"round,pad=0.12","fc":"white","ec":color,"lw":0.45,"alpha":0.86},
        )
    axis.set_xlabel("$x$ (m)", labelpad=7)
    axis.set_ylabel("$y$ (m)", labelpad=7)
    axis.set_zlabel("$z$ (m)", labelpad=7)
    axis.grid(True, alpha=0.28)
    for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
        pane.set_facecolor((0.98, 0.98, 0.98, 1.0))
    axis.legend(
        handles=ray_handles,loc="upper center",bbox_to_anchor=(0.60,1.04),
        frameon=False,fontsize=9.2,ncol=1,handlelength=2.7,
        title=r"Numbers along rays show $\hat{P}(\mathrm{hit})$",title_fontsize=8.2,
    )
    figure.subplots_adjust(left=0.02,right=0.96,bottom=0.03,top=0.94)
    path = Path(path)
    figure.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def plot_single_receiver_probability_ray(record, sample, path):
    """Plot one real receiver-hit ray as a probability-coloured 3D trajectory."""
    positions = np.asarray(sample["positions"], dtype=float)
    directions = np.asarray(sample["directions"], dtype=float)
    probability = np.asarray(sample["probability"], dtype=float)
    if len(positions) < 2 or len(positions) != len(probability):
        raise ValueError("the single-ray plot requires at least two matched states and probabilities")
    if not bool(sample.get("label", False)):
        raise ValueError("the single-ray plot requires a receiver-hit ray")

    figure = plt.figure(figsize=(8.4, 7.0), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")
    axis.set_proj_type("ortho")
    axis.view_init(elev=23, azim=-57)
    obstacle = np.asarray(record.get("obstacle", []), dtype=float)
    receiver = np.asarray(record.get("receiver", []), dtype=float)
    plotted_points = [positions]

    if obstacle.size:
        axis.add_collection3d(Poly3DCollection3D(
            obstacle,
            facecolor=(0.72, 0.30, 0.26, 0.17),
            edgecolor=(0.42, 0.16, 0.14, 0.48),
            linewidth=0.34,
        ))
        obstacle_center = obstacle.reshape(-1, 3).mean(axis=0)
        axis.text(*(obstacle_center + np.array([0.03, 0.03, 0.04])),
                  "Obstacle", fontsize=9, color="#6f2924")
        plotted_points.append(obstacle.reshape(-1, 3))

    if receiver.size:
        axis.add_collection3d(Poly3DCollection3D(
            receiver,
            facecolor=(0.22, 0.66, 0.52, 0.62),
            edgecolor="#176b55",
            linewidth=0.75,
        ))
        receiver_center = receiver.reshape(-1, 3).mean(axis=0)
        axis.text(*(receiver_center + np.array([0.03, 0.03, 0.04])),
                  "Receiver", fontsize=9, color="#145744")
        plotted_points.append(receiver.reshape(-1, 3))

    endpoint = _nearest_mesh_hit(positions[-1], directions[-1], receiver)
    if endpoint is None:
        endpoint = positions[-1] + 0.20 * directions[-1]
    points = np.vstack((positions, endpoint))
    segments = np.stack((points[:-1], points[1:]), axis=1)
    color_norm = Normalize(vmin=0.0, vmax=1.0)
    trajectory = Line3DCollection3D(
        segments,
        cmap="viridis",
        norm=color_norm,
        linewidths=2.6,
        alpha=0.98,
    )
    trajectory.set_array(np.clip(probability, 0.0, 1.0))
    axis.add_collection3d(trajectory)
    axis.scatter(
        *positions.T,
        c=np.clip(probability, 0.0, 1.0),
        cmap="viridis",
        norm=color_norm,
        s=18,
        edgecolor="white",
        linewidth=0.35,
        depthshade=False,
        zorder=8,
    )
    plotted_points.append(points)

    source = positions[0]
    axis.scatter(*source, marker="o", s=78, color="#f28e2b", edgecolor="white",
                 linewidth=0.8, depthshade=False, zorder=10)
    axis.text(*(source + np.array([0.035, 0.025, 0.04])), "Source", fontsize=9.5)
    axis.scatter(*endpoint, marker="s", s=48, color="#16866b", edgecolor="white",
                 linewidth=0.7, depthshade=False, zorder=10)

    # Keep annotations legible even for long trajectories.
    annotation_indices = np.unique(np.linspace(
        0, len(positions)-1, min(7, len(positions)), dtype=int
    ))
    overall_extent = np.ptp(np.vstack(plotted_points), axis=0)
    label_offset = 0.025 * max(float(np.max(overall_extent)), 1.0)
    for index in annotation_indices:
        value = float(probability[index])
        label = f"p={value:.3f}" if value >= 0.001 else f"p={value:.1e}"
        location = positions[index] + np.array([0.0, 0.0, label_offset])
        axis.text(*location, label, fontsize=7.5, color="#202020",
                  bbox={"boxstyle":"round,pad=0.16", "fc":"white", "ec":"0.75", "alpha":0.88})

    arrow_index = min(len(segments)-1, max(0, len(segments)//2))
    arrow_vector = segments[arrow_index, 1] - segments[arrow_index, 0]
    if np.linalg.norm(arrow_vector) > 0:
        axis.quiver(
            *segments[arrow_index, 0], *arrow_vector,
            color="#202020", linewidth=1.2, arrow_length_ratio=0.25,
            normalize=False,
        )

    limits = np.vstack(plotted_points)
    low, high = limits.min(axis=0), limits.max(axis=0)
    center = 0.5 * (low + high)
    half_range = 0.57 * max(float(np.max(high-low)), 1e-6)
    axis.set_xlim(center[0]-half_range, center[0]+half_range)
    axis.set_ylim(center[1]-half_range, center[1]+half_range)
    axis.set_zlim(center[2]-half_range, center[2]+half_range)
    axis.set_box_aspect((1, 1, 1.20))
    axis.set_xlabel("$x$ (m)", labelpad=7)
    axis.set_ylabel("$y$ (m)", labelpad=7)
    axis.set_zlabel("$z$ (m)", labelpad=7)
    axis.set_title("Receiver-hit ray with statewise model probabilities", pad=14)
    axis.grid(True, alpha=0.25)
    for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
        pane.set_facecolor((0.98, 0.98, 0.98, 1.0))
    colorbar = figure.colorbar(trajectory, ax=axis, pad=0.08, shrink=0.72)
    colorbar.set_label("Predicted probability of eventual receiver hit")
    path = Path(path)
    figure.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def _probability_scene_kind(record):
    """Map dataset scene names to supported probability-field panels."""
    descriptors = record.get("obstacle_descriptors")
    if descriptors is not None:
        if len(descriptors) == 0:
            return "empty"
        if len(descriptors) != 1:
            return None
        descriptor = descriptors[0]
        descriptor_name = (
            f"{descriptor.get('identity', '')} {descriptor.get('primitive_type', '')}"
        ).lower()
        for kind in ("torus", "plate", "sphere", "cube"):
            if kind in descriptor_name:
                return kind
    name = " ".join(
        str(record.get(key, "")) for key in ("scene_family", "scene", "domain")
    ).lower().replace("-", "_")
    if "torus" in name or re.search(r"(?:^|[_ /])scene3(?:[_ /]|$)", name):
        return "torus"
    if "plate" in name or re.search(r"(?:^|[_ /])scene1(?:[_ /]|$)", name):
        return "plate"
    if "sphere" in name or re.search(r"(?:^|[_ /])scene2(?:[_ /]|$)", name):
        return "sphere"
    if "cube" in name:
        return "cube"
    if (
        "empty" in name
        or "no_obstacle" in name
        or "no obstacle" in name
        or re.search(r"(?:^|[_ /])scene0(?:[_ /]|$)", name)
    ):
        return "empty"
    return None


def _probability_transform_signature(record):
    descriptors = record.get("obstacle_descriptors") or []
    if len(descriptors) != 1:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    descriptor = descriptors[0]
    position = tuple(round(float(value), 9) for value in descriptor.get("position", [0, 0, 0]))
    rotation = tuple(round(float(value), 9) for value in descriptor.get("rotation_deg", [0, 0, 0]))
    return position, rotation


def _probability_transform_title(record):
    position, rotation = _probability_transform_signature(record)
    position_text = ", ".join(f"{value:g}" for value in position)
    if all(abs(value) < 1e-12 for value in rotation):
        rotation_text = "0°"
    else:
        rotation_text = "(" + ", ".join(f"{value:g}" for value in rotation) + ")°"
    return f"position=({position_text})\nrotation={rotation_text}"


def _probability_transform_sort_key(record):
    position, rotation = _probability_transform_signature(record)
    return (
        sum(abs(value) for value in rotation),
        sum(value * value for value in position),
        rotation,
        position,
        str(record.get("domain", "")),
    )


def _probability_object_centres(record, object_key, mesh_key):
    """Return stable object centres, falling back to the combined mesh centre."""
    centres = []
    for item in record.get(object_key, []) or []:
        centre = np.asarray(item.get("center", []), dtype=float).reshape(-1)
        if centre.size >= 2 and np.all(np.isfinite(centre[:2])):
            centres.append(centre[:3] if centre.size >= 3 else np.r_[centre[:2], 0.0])
    if centres:
        return centres
    mesh = np.asarray(record.get(mesh_key, []), dtype=float)
    if mesh.size:
        return [mesh.reshape(-1, 3).mean(axis=0)]
    return []


def _draw_probability_geometry_3d(axis, record, floor_z=0.0):
    """Draw physical geometry as footprints on the probability-axis floor.

    The vertical axis is probability rather than physical height, so plotting
    the full three-dimensional mesh would mix incompatible units.  Convex
    footprints preserve the scene layout without implying that obstacle height
    is a probability.
    """
    obstacle = np.asarray(record.get("obstacle", []), dtype=float)
    receiver = np.asarray(record.get("receiver", []), dtype=float)

    if obstacle.size:
        hull = _convex_hull_2d(obstacle[:, :, :2].reshape(-1, 2))
        if len(hull) >= 3:
            vertices = [np.column_stack((hull, np.full(len(hull), floor_z + 0.012)))]
            axis.add_collection3d(Poly3DCollection3D(
                vertices,
                facecolor=(0.34, 0.35, 0.37, 0.72),
                edgecolor=(0.10, 0.10, 0.11, 0.95),
                linewidth=1.0,
                zorder=20,
            ))
            centre = hull.mean(axis=0)
            axis.text(
                centre[0], centre[1], floor_z + 0.055, "Obstacle",
                ha="center", va="bottom", fontsize=8.5, color="#242424",
                zorder=30,
            )

    if receiver.size:
        hull = _convex_hull_2d(receiver[:, :, :2].reshape(-1, 2))
        if len(hull) >= 3:
            closed = np.vstack((hull, hull[0]))
            axis.plot(
                closed[:, 0], closed[:, 1], floor_z + 0.018,
                color="#8b0000", linewidth=1.5, zorder=24,
            )


def _mark_probability_receivers(axis, record, xx, yy, probability):
    """Mark each receiver at the nearest queried surface point."""
    x_min, x_max = float(np.nanmin(xx)), float(np.nanmax(xx))
    y_min, y_max = float(np.nanmin(yy)), float(np.nanmax(yy))
    for centre in _probability_object_centres(record, "receiver_objects", "receiver"):
        rx, ry = map(float, centre[:2])
        if not (x_min <= rx <= x_max and y_min <= ry <= y_max):
            continue
        distance_squared = (xx - rx) ** 2 + (yy - ry) ** 2
        index = np.unravel_index(np.nanargmin(distance_squared), xx.shape)
        value = float(np.clip(probability[index], 0.0, 1.0))
        axis.plot(
            [rx, rx], [ry, ry], [0.0, value],
            color="#202020", linestyle="--", linewidth=0.9, zorder=25,
        )
        axis.scatter(
            [rx], [ry], [value], marker="o", s=68,
            color="#d7191c", edgecolor="white", linewidth=0.75,
            depthshade=True, zorder=32,
        )
        axis.text(
            rx, ry, min(1.0, value + 0.065), "Receiver",
            ha="center", va="bottom", fontsize=9.0, color="#5b0000",
            zorder=34,
        )


def _style_probability_surface_axis(axis, xx, yy, title):
    axis.set_title(title, fontsize=10.5, pad=8)
    axis.set_xlabel(r"$x$ (m)", labelpad=7)
    axis.set_ylabel(r"$y$ (m)", labelpad=7)
    axis.set_zlabel(r"$\hat{P}(\mathrm{hit})$", labelpad=2)
    axis.set(
        xlim=(float(np.nanmin(xx)), float(np.nanmax(xx))),
        ylim=(float(np.nanmin(yy)), float(np.nanmax(yy))),
        zlim=(0.0, 1.0),
    )
    axis.set_zticks(np.linspace(0.0, 1.0, 6))
    axis.view_init(elev=27, azim=-56)
    axis.set_proj_type("persp")
    axis.set_box_aspect((1.0, 1.0, 0.70))
    axis.tick_params(labelsize=8, pad=1.5)
    axis.grid(True, alpha=0.25, linewidth=0.55)
    for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
        pane.set_facecolor((0.97, 0.97, 0.97, 1.0))
        pane.set_edgecolor((0.68, 0.68, 0.68, 1.0))


def plot_probability_fields(
    records,
    query_grid,
    output_directory,
    seed,
    split_mode="mixed",
    grid_z=0.0,
    grid_resolution=None,
):
    """Plot model p(hit receiver) fields in the supplied reference design.

    ``query_grid(record)`` must return ``(xx, yy, probability)`` arrays with
    matching two-dimensional shapes.  Keeping model inference in ``train.py``
    avoids a circular import while all visual logic remains in this module.
    """
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    levels = np.asarray([0.0, 0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 1.000001])
    norm = BoundaryNorm(levels, ncolors=256, clip=True)
    written = []
    panel_order = ("empty", "torus", "plate", "sphere", "cube")
    panel_titles = {
        "empty": "Empty", "torus": "Torus", "plate": "Plate",
        "sphere": "Sphere", "cube": "Cube",
    }
    max_panels = 3

    def render_group(group, titles, path, heading):
        if not 1 <= len(group) <= max_panels:
            raise ValueError("probability-field rows must contain between one and three panels")
        figure, axes = plt.subplots(
            1,
            len(group),
            figsize=(4.35 * len(group) + 0.9, 4.4),
            sharex=True,
            sharey=True,
            constrained_layout=True,
            squeeze=False,
        )
        axes = axes[0]
        image = None
        probability = None
        for index, (record, title) in enumerate(zip(group, titles)):
            axis = axes[index]
            xx, yy, probability = query_grid(record)
            image = axis.contourf(
                xx,
                yy,
                probability,
                levels=levels,
                cmap="viridis",
                norm=norm,
                extend="neither",
                zorder=1,
            )
            _draw_probability_geometry(axis, record)
            axis.set_title(title)
            axis.set_xlabel("x (m)")
            if index == 0:
                axis.set_ylabel("y (m)")
            axis.set(
                xlim=(float(np.nanmin(xx)), float(np.nanmax(xx))),
                ylim=(float(np.nanmin(yy)), float(np.nanmax(yy))),
            )
            axis.set_aspect("equal", adjustable="box")
            axis.grid(False)
        colorbar = figure.colorbar(
            image,
            ax=list(axes),
            pad=0.012,
            shrink=0.92,
            ticks=levels[:-1],
        )
        colorbar.ax.set_yticklabels(["0", ".001", ".01", ".05", ".2", ".5", ".8"])
        colorbar.set_label("Predicted probability of eventual receiver hit")
        figure.suptitle(
            f"{heading}\n"
            f"z={grid_z:g} m, direction=(0, 0, −1), "
            f"{grid_resolution or probability.shape[1]}×"
            f"{grid_resolution or probability.shape[0]} queries per scene"
        )
        figure.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        written.append(path)

    contexts = defaultdict(list)
    for record in records:
        key = (str(record["phase"]), float(record["a"]), float(record["b"]), float(record["c"]))
        contexts[key].append(record)

    for (phase, a, b, c), context_records in sorted(contexts.items()):
        context_records.sort(key=_probability_transform_sort_key)
        suffix = safe_name(f"{phase}_a{a:g}_b{b:g}_c{c:g}")
        by_kind = defaultdict(list)
        for record in context_records:
            kind = _probability_scene_kind(record)
            if kind is not None:
                by_kind[kind].append(record)

        # Some phase/medium combinations do not contain every obstacle scene.
        # Plot the scene types that are actually available instead of aborting
        # the whole evaluation because one or more scene types are absent.
        available_kinds = [kind for kind in panel_order if by_kind[kind]]
        if not available_kinds:
            continue

        # Across-obstacle comparison. Prefer zero rotation and the smallest
        # displacement for each available scene type.  Keep at most three
        # probability fields per PNG and use one shared probability colorbar.
        obstacle_records = [
            min(by_kind[kind], key=_probability_transform_sort_key)
            for kind in available_kinds
        ]
        for page_index, start in enumerate(range(0, len(obstacle_records), max_panels), start=1):
            group = obstacle_records[start:start + max_panels]
            group_kinds = available_kinds[start:start + max_panels]
            render_group(
                group,
                [panel_titles[kind] for kind in group_kinds],
                output_directory / (
                    f"probability_fields_{suffix}_obstacles_"
                    f"page{page_index:02d}_seed{seed}.png"
                ),
                f"Probability fields — phase={phase}, a={a:g}, b={b:g}, c={c:g}, split={split_mode}",
            )

        # Within-obstacle comparisons. Duplicate jobs with the same geometry
        # transform are collapsed; displacement and rotation variants remain.
        for kind in ("torus", "plate", "sphere", "cube"):
            unique = {}
            for record in by_kind[kind]:
                unique.setdefault(_probability_transform_signature(record), record)
            variants = sorted(unique.values(), key=_probability_transform_sort_key)
            if len(variants) < 2:
                continue
            for page_index, start in enumerate(range(0, len(variants), max_panels), start=1):
                group = variants[start:start + max_panels]
                render_group(
                    group,
                    [_probability_transform_title(record) for record in group],
                    output_directory / (
                        f"probability_fields_{suffix}_{kind}_transforms_"
                        f"page{page_index:02d}_seed{seed}.png"
                    ),
                    f"{panel_titles[kind]} transformations — phase={phase}, "
                    f"a={a:g}, b={b:g}, c={c:g}, split={split_mode}",
                )
    return written


def plot_probability_difference_maps(rows, path, heading):
    """Plot obstacle-minus-empty p(hit) maps, with at most three panels."""
    if not 1 <= len(rows) <= 3:
        raise ValueError("probability-difference rows must contain one to three panels")
    maximum = max(
        (float(np.nanmax(np.abs(np.asarray(row["difference"], float)))) for row in rows),
        default=1.0,
    )
    maximum = max(maximum, 1e-8)
    norm = TwoSlopeNorm(vmin=-maximum, vcenter=0.0, vmax=maximum)
    figure, axes = plt.subplots(
        1, len(rows), figsize=(4.35*len(rows)+0.9, 4.35),
        sharex=True, sharey=True, constrained_layout=True, squeeze=False,
    )
    axes = axes[0]
    image = None
    for index, (axis, row) in enumerate(zip(axes, rows)):
        image = axis.pcolormesh(
            row["xx"], row["yy"], row["difference"], shading="auto",
            cmap="RdBu_r", norm=norm, zorder=1,
        )
        _draw_probability_geometry(axis, row["record"])
        axis.set_title(row["title"])
        axis.set_xlabel("x (m)")
        if index == 0:
            axis.set_ylabel("y (m)")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(False)
    colorbar = figure.colorbar(image, ax=list(axes), pad=0.012, shrink=0.92)
    colorbar.set_label(r"$\Delta p=P_{\mathrm{obstacle}}-P_{\mathrm{empty}}$")
    figure.suptitle(heading)
    path = Path(path)
    figure.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def main():
    args = parse_args()
    run = args.run.expanduser().resolve()
    results_path = run / f"results_seed{args.seed}.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if "cir" not in results or "per_job" not in results["cir"]:
        raise ValueError(f"{results_path} does not contain cir.per_job")

    chosen = operating_curves(results)[0]
    print(
        "Plotting one accelerated curve: "
        f"target={100 * chosen['limit']:g}%, threshold={chosen['threshold']:.10g}"
    )
    written = generate_publication_figures(
        run,
        results,
        seed=args.seed,
        max_delay_ns=args.max_delay_ns,
        dpi=args.dpi,
        bin_width_ns=args.bin_width_ns,
    )

    print("\nFigures written:")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
