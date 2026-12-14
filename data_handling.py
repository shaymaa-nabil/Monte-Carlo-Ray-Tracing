"""OceanPhoton data discovery, parsing, features, splits, CIR and delay metrics."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
EXPORT_RE = re.compile(
    rf"^(?P<scene>.+)_(?P<phase>iso|cos|ray|hg_g{NUMBER}|"
    rf"ff_n{NUMBER}_mu{NUMBER})_a(?P<a>{NUMBER})_s(?P<b>{NUMBER})_"
    rf"c(?P<c>{NUMBER})_type2_arrivals\.csv$"
)
PATH_HEADER_RE = re.compile(
    r"^#\s*(hit_receiver|hit_obstacle|max_scatter)\s+Ray\s+(\d+)\s+"
    r"\(segments:\s*(\d+)\)"
)
TOTAL_RE = re.compile(r"^#\s*Total\s+\w+\s+rays:\s*(\d+)")
ZERO_SEGMENT_EPSILON = 1e-12
PATH_ALIGNMENT_TOLERANCE_M = 1e-3
C0_M_PER_S = 299_792_458.0

PHASE_FEATURE_NAMES = [
    "is_iso", "is_hg", "is_ff", "is_rayleigh", "is_cosine",
    "hg_g", "ff_n", "ff_mu",
]
OPTICAL_FEATURE_NAMES = [
    "absorption_a_per_m", "scattering_b_per_m", "attenuation_c_per_m",
    "single_scattering_albedo_b_over_c",
]
OBJECT_TYPES = ("plate", "cube", "sphere", "torus", "triangles")
OBJECT_STATIC_SIZE_NAMES = (
    "half_extent_x", "half_extent_y", "half_extent_z",
    "major_radius", "minor_radius",
)
OBJECT_FEATURE_NAMES = [
    "center_local_x", "center_local_y", "center_local_z",
    "log1p_center_distance", "approximate_signed_surface_distance",
    "approximate_surface_distance_signed_log1p",
    "forward_local_x", "forward_local_y", "forward_local_z",
    *OBJECT_STATIC_SIZE_NAMES,
    *(f"type_{name}" for name in OBJECT_TYPES),
    "surface_reflectance", "surface_is_matte", "surface_is_mirror",
]
OBJECT_CATEGORICAL_FEATURE_NAMES = (
    *(f"type_{name}" for name in OBJECT_TYPES),
    "surface_is_matte", "surface_is_mirror",
)
OBJECT_CATEGORICAL_FEATURE_INDICES = tuple(
    OBJECT_FEATURE_NAMES.index(name) for name in OBJECT_CATEGORICAL_FEATURE_NAMES
)
OBJECT_FEATURE_VERSION = "fast_object_v2_local_frame"
KNOWN_OPTICAL_MEDIA = [
    ((0.053, 0.003, 0.056), "Pure water"),
    ((0.114, 0.037, 0.151), "Clear ocean"),
    ((0.179, 0.219, 0.398), "Coastal ocean"),
    ((0.200, 0.800, 1.000), "Reference medium"),
    ((0.366, 1.824, 2.190), "Turbid water"),
]


def optical_medium_label(record: dict) -> str:
    value = np.asarray([record["a"], record["b"], record["c"]], np.float64)
    for expected, label in KNOWN_OPTICAL_MEDIA:
        if np.allclose(value, expected, rtol=1e-5, atol=1e-7):
            return label
    return f"a={record['a']:g}, b={record['b']:g}, c={record['c']:g}"


def phase_vector(name: str) -> np.ndarray:
    value = np.zeros(8, np.float32)
    if name == "iso":
        value[0] = 1
    elif name.startswith("hg_g"):
        value[1], value[5] = 1, float(name.split("hg_g", 1)[1])
    elif name.startswith("ff_n"):
        match = re.fullmatch(rf"ff_n({NUMBER})_mu({NUMBER})", name)
        if not match:
            raise ValueError(f"Cannot parse Fournier-Forand phase {name!r}")
        value[2], value[6], value[7] = 1, float(match.group(1)), float(match.group(2))
    elif name == "ray":
        value[3] = 1
    elif name == "cos":
        value[4] = 1
    else:
        raise ValueError(f"Unsupported phase function {name!r}")
    return value


def primitive_triangles(item: dict) -> np.ndarray:
    """Convert an analytic primitive to a deterministic triangle mesh."""
    kind = str(item.get("type", "triangles")).lower()
    if kind == "triangles":
        return np.asarray(item.get("triangles", []), np.float32).reshape(-1, 3, 3)
    centre = np.asarray(item.get("center", [0, 0, 0]), np.float64)
    if kind == "plate":
        dimensions = item.get("dimensions")
        if dimensions is None:
            dimensions = [item["width"], item["height"]]
        width, height = dimensions
        x, y, z = centre
        hx, hy = width / 2, height / 2
        vertices = np.array([[x-hx,y-hy,z], [x+hx,y-hy,z], [x+hx,y+hy,z], [x-hx,y+hy,z]])
        return vertices[[[0, 1, 2], [0, 2, 3]]].astype(np.float32)
    if kind == "cube":
        size = item.get("dimensions", item.get("size"))
        half = np.asarray(size, np.float64) / 2
        vertices = centre + np.array([
            [-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
            [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1],
        ]) * half
        faces = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                          [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
        return vertices[faces].astype(np.float32)
    if kind == "sphere":
        longitude = int(item.get("longitude_segments", 64))
        latitude = int(item.get("latitude_segments", 32))
        radius = float(item["radius"])
        rings: list[np.ndarray] = [centre + [0, 0, radius]]
        for i in range(1, latitude):
            theta = math.pi * i / latitude
            rings.append(np.asarray([
                centre + radius * np.array([
                    math.sin(theta)*math.cos(2*math.pi*j/longitude),
                    math.sin(theta)*math.sin(2*math.pi*j/longitude), math.cos(theta),
                ]) for j in range(longitude)
            ]))
        rings.append(centre + [0, 0, -radius])
        triangles = []
        for j in range(longitude):
            triangles.append([rings[0], rings[1][j], rings[1][(j+1) % longitude]])
        for i in range(1, latitude - 1):
            for j in range(longitude):
                k = (j + 1) % longitude
                triangles.extend(([rings[i][j], rings[i+1][j], rings[i+1][k]],
                                  [rings[i][j], rings[i+1][k], rings[i][k]]))
        for j in range(longitude):
            triangles.append([rings[-2][j], rings[-1], rings[-2][(j+1) % longitude]])
        return np.asarray(triangles, np.float32)
    if kind == "torus":
        major = float(item["major_radius"])
        tube = float(item.get("tube_radius", item.get("minor_radius")))
        major_n = int(item.get("major_segments", 96))
        tube_n = int(item.get("tube_segments", item.get("minor_segments", 24)))
        vertices = np.empty((major_n, tube_n, 3), np.float64)
        for i in range(major_n):
            u = 2 * math.pi * i / major_n
            for j in range(tube_n):
                v = 2 * math.pi * j / tube_n
                radial = major + tube * math.cos(v)
                vertices[i, j] = centre + [radial*math.cos(u), radial*math.sin(u), tube*math.sin(v)]
        triangles = []
        for i in range(major_n):
            for j in range(tube_n):
                ni, nj = (i+1) % major_n, (j+1) % tube_n
                triangles.extend(([vertices[i,j], vertices[ni,j], vertices[ni,nj]],
                                  [vertices[i,j], vertices[ni,nj], vertices[i,nj]]))
        return np.asarray(triangles, np.float32)
    raise ValueError(f"Unsupported geometry primitive: {kind}")


def triangle_mesh_area(triangles: np.ndarray) -> np.float32:
    triangles = np.asarray(triangles, np.float64)
    if not len(triangles):
        return np.float32(0)
    return np.float32(0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    ).sum())


def euler_matrix_xyz(degrees) -> np.ndarray:
    x, y, z = np.radians(np.asarray(degrees, np.float64))
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    rx = np.array([[1,0,0], [0,cx,-sx], [0,sx,cx]])
    ry = np.array([[cy,0,sy], [0,1,0], [-sy,0,cy]])
    rz = np.array([[cz,-sz,0], [sz,cz,0], [0,0,1]])
    return rz @ ry @ rx


def transformed_triangles(obj: dict) -> np.ndarray:
    geometry = dict(obj["geometry"])
    kind = str(geometry.get("type", "triangles")).lower()
    if kind != "triangles":
        geometry["center"] = [0, 0, 0]
        if kind == "plate":
            dimensions = geometry.get("dimensions")
            if dimensions is None:
                dimensions = [geometry["width"], geometry["height"]]
            geometry["dimensions"] = [float(value) for value in dimensions]
        elif kind == "cube":
            geometry["dimensions"] = geometry.get("size", geometry.get("dimensions"))
    triangles = primitive_triangles(geometry)
    transform = obj.get("transform", {})
    rotation = euler_matrix_xyz(transform.get("rotation", [0, 0, 0]))
    position = np.asarray(transform.get("position", [0, 0, 0]), np.float64)
    return (triangles @ rotation.T + position).astype(np.float32)


def _object_static_descriptor(obj: dict, triangles: np.ndarray) -> dict:
    """Create one fixed-width, scene-static descriptor from JSON metadata.

    Analytic dimensions come directly from the geometry JSON.  A triangle-only
    legacy object falls back to a local axis-aligned bounding box, computed once
    while the scene is loaded; no mesh operation is performed per photon state.
    """
    geometry = dict(obj.get("geometry", {}))
    kind = str(geometry.get("type", "triangles")).lower()
    if kind not in OBJECT_TYPES:
        kind = "triangles"
    transform = obj.get("transform", {})
    rotation = euler_matrix_xyz(transform.get("rotation", [0, 0, 0]))
    position = np.asarray(transform.get("position", [0, 0, 0]), np.float64)
    local_center = np.asarray(geometry.get("center", [0, 0, 0]), np.float64)
    center = local_center @ rotation.T + position

    half = np.zeros(3, np.float64)
    major = minor = 0.0
    if kind == "plate":
        dimensions = geometry.get("dimensions")
        if dimensions is None:
            dimensions = [geometry["width"], geometry["height"]]
        half[:2] = .5 * np.asarray(dimensions, np.float64)[:2]
    elif kind == "cube":
        dimensions = geometry.get("dimensions", geometry.get("size"))
        dimensions = np.asarray(dimensions, np.float64).reshape(-1)
        if dimensions.size == 1:
            dimensions = np.repeat(dimensions, 3)
        if dimensions.size != 3:
            raise ValueError(f"Cube dimensions must be scalar or length three, got {dimensions.tolist()}")
        half = .5 * dimensions
    elif kind == "sphere":
        half[:] = float(geometry["radius"])
    elif kind == "torus":
        major = float(geometry["major_radius"])
        minor = float(geometry.get("tube_radius", geometry.get("minor_radius")))
        half[:] = [major + minor, major + minor, minor]
    else:
        world = np.asarray(triangles, np.float64).reshape(-1, 3)
        if len(world):
            local = (world - position) @ rotation
            lower, upper = local.min(axis=0), local.max(axis=0)
            local_center = .5 * (lower + upper)
            center = local_center @ rotation.T + position
            half = .5 * (upper - lower)

    reflectance, finish, material = _surface_material(obj)
    one_hot = np.zeros(len(OBJECT_TYPES), np.float32)
    one_hot[OBJECT_TYPES.index(kind)] = 1.0
    return {
        "identity": str(obj.get("identity", "Unnamed object")),
        "primitive_type": kind,
        "position": position.astype(np.float32),
        "center": center.astype(np.float32),
        "rotation": rotation.astype(np.float32),
        "rotation_deg": np.asarray(transform.get("rotation", [0, 0, 0]), np.float32),
        "half_extents": half.astype(np.float32),
        "major_radius": np.float32(major),
        "minor_radius": np.float32(minor),
        "type_one_hot": one_hot,
        "reflectance": np.float32(reflectance),
        "finish": finish,
        "material": material,
    }


def _surface_material(obj: dict) -> tuple[float, str | None, np.ndarray]:
    """Return reflectance, normalized finish name, and numeric material vector.

    OceanPhoton scene exports may place the fields in ``surface`` or directly
    on the object.  Missing legacy fields are represented as reflectance zero
    with unknown finish (both finish indicators zero) rather than inventing a
    matte/mirror label.
    """
    surface = obj.get("surface", {})
    if not isinstance(surface, dict):
        surface = {}
    raw_reflectance = surface.get("reflectance", obj.get("reflectance", 0.0))
    reflectance = float(raw_reflectance)
    if not np.isfinite(reflectance) or not 0.0 <= reflectance <= 1.0:
        raise ValueError(
            f"Obstacle reflectance must lie in [0,1], got {raw_reflectance!r} "
            f"for {obj.get('identity', 'unnamed obstacle')!r}"
        )
    raw_finish = surface.get(
        "reflection_type", surface.get("finish", obj.get("reflection_type", obj.get("finish")))
    )
    finish = str(raw_finish).strip().lower() if raw_finish is not None else None
    aliases = {"diffuse": "matte", "lambertian": "matte", "specular": "mirror"}
    finish = aliases.get(finish, finish)
    if finish not in (None, "", "matte", "mirror"):
        raise ValueError(
            f"Unsupported obstacle finish {raw_finish!r}; expected matte or mirror "
            f"for {obj.get('identity', 'unnamed obstacle')!r}"
        )
    if finish == "":
        finish = None
    vector = np.asarray(
        [reflectance, float(finish == "matte"), float(finish == "mirror")],
        dtype=np.float32,
    )
    return reflectance, finish, vector


def load_geometry(path: Path) -> dict:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    receivers, obstacles = [], []
    receiver_objects, obstacle_objects, obstacle_parts = [], [], []
    for index, obj in enumerate(document.get("objects", []), 1):
        triangles = transformed_triangles(obj)
        role = str(obj.get("role", "")).lower()
        if role == "receiver":
            receivers.append(triangles)
            receiver_objects.append(_object_static_descriptor(obj, triangles))
        elif role == "obstacle":
            obstacles.append(triangles)
            obstacle_parts.append((str(obj.get("identity", f"Obstacle {index}")), triangles))
            obstacle_objects.append(_object_static_descriptor(obj, triangles))
    if not receivers:
        raise ValueError(f"No receiver objects in {path}")
    receiver = np.concatenate(receivers).astype(np.float32, copy=False)
    obstacle = np.concatenate(obstacles).astype(np.float32, copy=False) if obstacles else np.empty((0,3,3), np.float32)
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"))
    return {
        "receiver": receiver, "receiver_coordinates": receiver.reshape(-1),
        "receiver_area": triangle_mesh_area(receiver), "obstacle": obstacle,
        "obstacle_area": triangle_mesh_area(obstacle), "obstacle_parts": obstacle_parts,
        "receiver_object_count": len(receiver_objects),
        "receiver_objects": receiver_objects, "obstacle_objects": obstacle_objects,
        "obstacle_descriptors": [
            {
                "identity": item["identity"], "primitive_type": item["primitive_type"],
                "position": item["position"].tolist(),
                "rotation_deg": item["rotation_deg"].tolist(),
                "reflectance": float(item["reflectance"]), "finish": item["finish"],
            }
            for item in obstacle_objects
        ],
        "geometry_hash": hashlib.sha256(canonical.encode()).hexdigest(),
    }


def _is_geometry_json(path: Path) -> bool:
    """True when ``path`` is a JSON document with an ``objects`` array."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(document, dict) and isinstance(document.get("objects"), list)


def nearest_geometry(job: Path, root: Path) -> Path:
    """Return the closest geometry JSON inherited by ``job``.

    Starting at the job directory, walk upward through parent directories until
    reaching ``root``. The first directory containing exactly one geometry JSON
    (a ``*.json`` with an ``objects`` array; other JSON files such as run
    configurations are ignored) is used, allowing experiment groups to inherit
    a shared geometry while still permitting a more specific geometry file in a
    closer subdirectory.
    """
    job = Path(job).resolve()
    root = Path(root).resolve()

    current = job
    while True:
        choices = [item for item in sorted(current.glob("*.json")) if _is_geometry_json(item)]

        if len(choices) == 1:
            return choices[0]

        if len(choices) > 1:
            raise ValueError(
                f"More than one geometry JSON in {current}: {choices}"
            )

        if current == root:
            break

        if root not in current.parents:
            break

        current = current.parent

    raise FileNotFoundError(
        f"No geometry JSON found for {job} up to data root {root}"
    )


def discover(root, selected_phase="all", include_groups="", max_domains=0) -> list[dict]:
    root = Path(root).expanduser().resolve()
    allowed = {value.strip() for value in include_groups.split(",") if value.strip()}
    geometry_cache, records = {}, []
    for arrival in sorted(root.rglob("*_type2_arrivals.csv")):
        match = EXPORT_RE.match(arrival.name)
        if not match:
            continue
        values = match.groupdict()
        if selected_phase != "all" and values["phase"] != selected_phase:
            continue
        job, group = arrival.parent, arrival.parent.parent.name.strip()
        if allowed and group not in allowed:
            continue
        geometry_path = nearest_geometry(job, root)
        geometry = geometry_cache.setdefault(geometry_path, load_geometry(geometry_path))
        stem = arrival.name[:-len("_arrivals.csv")]
        path_files = {outcome: job / f"{stem}_{outcome}_paths.obj"
                      for outcome in ("hit_receiver", "hit_obstacle", "max_scatter")}
        path_files = {key: value for key, value in path_files.items() if value.exists()}
        if "hit_receiver" not in path_files or "max_scatter" not in path_files:
            raise FileNotFoundError(f"Incomplete path export in {job}")
        a, b, c = (float(values[key]) for key in ("a", "b", "c"))
        if not np.isclose(a + b, c, rtol=1e-5, atol=1e-7):
            raise ValueError(f"Optical coefficients do not satisfy a+b=c in {arrival}")
        albedo = b / c if c > 0 else 0.0
        scene, job_id = values["scene"], job.name.rsplit("_job_", 1)[-1]
        records.append({
            **geometry, "phase": values["phase"], "phase_vector": phase_vector(values["phase"]),
            "optical_vector": np.asarray([a, b, c, albedo], np.float32),
            "a": a, "b": b, "c": c, "albedo": albedo, "scene": scene,
            "scene_family": group, "domain": f"{values['phase']}__{group}__{scene}__{job_id}",
            "geometry_config": geometry_path, "arrivals": arrival, "path_files": path_files,
        })
    records.sort(key=lambda item: item["domain"])
    seen: dict[str, Path] = {}
    for item in records:
        if item["domain"] in seen:
            raise ValueError(
                f"Duplicate job identifier {item['domain']!r}: {seen[item['domain']]} and "
                f"{item['arrivals']}. Jobs are never pooled, so identifiers must be unique."
            )
        seen[item["domain"]] = item["arrivals"]
    if max_domains:
        records = records[:int(max_domains)]
    if not records:
        raise FileNotFoundError(f"No matching OceanPhoton jobs under {root}")
    return records


def header_count(path: Path) -> int:
    with path.open(encoding="utf-8") as stream:
        for line in itertools.islice(stream, 8):
            match = TOTAL_RE.match(line)
            if match:
                return int(match.group(1))
    raise ValueError(f"No total-ray header in {path}")


def quotas_for_files(files: dict[str, Path], maximum: int | None) -> dict[str, int]:
    counts = {key: header_count(path) for key, path in files.items()}
    if not maximum or maximum >= sum(counts.values()):
        return counts
    exact = {key: maximum * count / sum(counts.values()) for key, count in counts.items()}
    quotas = {key: int(math.floor(value)) for key, value in exact.items()}
    for key in sorted(counts, key=lambda k: exact[k] - quotas[k], reverse=True):
        if sum(quotas.values()) >= maximum:
            break
        if quotas[key] < counts[key]:
            quotas[key] += 1
    return quotas


def parse_path_file(path: Path, outcome: str, maximum: int) -> dict:
    positions, directions, segments, lengths, scatters, ray_ids = [], [], [], [], [], []
    vertices, header, removed_zero = [], None, 0
    sentinel = f"# {outcome} Ray 0 (segments: 0)"  # Flush the last ray at EOF.
    with path.open(encoding="utf-8") as stream:
        for line in itertools.chain(stream, [sentinel]):
            if line.startswith("#"):
                current = PATH_HEADER_RE.match(line)
                if current is None:
                    continue
                if header is not None and len(vertices) >= 2:
                    ray = np.asarray(vertices, np.float32)
                    delta = ray[1:] - ray[:-1]
                    distance = np.linalg.norm(delta, axis=1)
                    expected = int(header.group(3))
                    if len(delta) != expected:
                        raise ValueError(f"Segment mismatch in {path}: {len(delta)} != {expected}")
                    keep = np.isfinite(distance) & (distance > ZERO_SEGMENT_EPSILON)
                    removed_zero += int((~keep).sum())
                    if keep.any():
                        positions.append(ray[:-1][keep]); directions.append(delta[keep] / distance[keep, None])
                        segments.append(int(keep.sum())); lengths.append(float(distance[keep].sum()))
                        scatters.append(expected if outcome == "max_scatter" else max(expected - 1, 0))
                        ray_ids.append(int(header.group(2)))
                    if len(segments) >= maximum:
                        break
                header, vertices = current, []
            elif line.startswith("v "):
                vertices.append(tuple(float(value) for value in line.split()[1:4]))
    return {"p": positions, "d": directions, "segments": segments, "path_m": lengths,
            "scatters": scatters, "ray_id": ray_ids, "removed_zero": removed_zero}


def read_arrivals(path: Path, wanted_ray_ids) -> np.ndarray:
    wanted = [int(value) for value in wanted_ray_ids]
    rows = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(line for line in stream if not line.startswith("#"))
        required = {"weight", "path_m", "scatters", "ray_id", "receiver_id", "dx", "dy", "dz"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Arrival CSV missing {sorted(missing)}: {path}")
        wanted_set = set(wanted)
        for row in reader:
            ray_id = int(row["ray_id"])
            if ray_id in wanted_set:
                if ray_id in rows:
                    raise ValueError(f"Duplicate arrival ray_id={ray_id} in {path}")
                rows[ray_id] = (float(row["weight"]), float(row["path_m"]), int(row["scatters"]),
                                ray_id, int(row["receiver_id"]), float(row["dx"]),
                                float(row["dy"]), float(row["dz"]), int(row.get("reflections", -1)))
    missing = [value for value in wanted if value not in rows]
    if missing:
        raise ValueError(f"Arrival CSV is missing {len(missing)} requested ray IDs in {path}")
    dtype = [("weight","f8"),("path_m","f8"),("scatters","i4"),("ray_id","i8"),
             ("receiver_id","i4"),("dx","f8"),("dy","f8"),("dz","f8"),("reflections","i4")]
    return np.asarray([rows[value] for value in wanted], dtype=dtype)


def parse_job(specification: dict, maximum_rays: int | None) -> dict:
    quotas = quotas_for_files(specification["path_files"], maximum_rays)
    blocks = [(outcome, parse_path_file(path, outcome, quotas[outcome]))
              for outcome in ("hit_receiver", "hit_obstacle", "max_scatter")
              if (path := specification["path_files"].get(outcome)) is not None and quotas.get(outcome, 0)]
    receiver_block = next((block for outcome, block in blocks if outcome == "hit_receiver"), None)
    if receiver_block is None:
        raise ValueError(f"No receiver-hit rays were parsed for {specification['domain']} (quota or file empty)")
    arrivals = read_arrivals(specification["arrivals"], receiver_block["ray_id"])
    path_error = float(np.max(np.abs(arrivals["path_m"] - receiver_block["path_m"]))) if len(arrivals) else 0.0
    scatter_ok = np.array_equal(arrivals["scatters"] + np.maximum(arrivals["reflections"], 0), receiver_block["scatters"])
    ray_id_ok = np.array_equal(arrivals["ray_id"], np.asarray(receiver_block["ray_id"], np.int64))
    expected_weight = np.power(specification["albedo"], arrivals["scatters"])
    weight_error = float(np.max(np.abs(arrivals["weight"] - expected_weight))) if len(arrivals) else 0.0
    if not ray_id_ok or path_error > PATH_ALIGNMENT_TOLERANCE_M or not scatter_ok or weight_error > 2e-5:
        raise ValueError(f"Arrival/path validation failed for {specification['domain']}")
    p, d, segment_counts, labels, weights, paths, scatter_counts = [], [], [], [], [], [], []
    outcomes, ray_ids, receiver_ids, arrival_directions, reflections = [], [], [], [], []
    for outcome, block in blocks:
        count = len(block["segments"])
        p.extend(block["p"]); d.extend(block["d"]); segment_counts.extend(block["segments"])
        labels.extend([outcome == "hit_receiver"] * count); paths.extend(block["path_m"])
        scatter_counts.extend(block["scatters"]); outcomes.extend([outcome] * count); ray_ids.extend(block["ray_id"])
        if outcome == "hit_receiver":
            scatter_counts[-count:] = arrivals["scatters"].tolist()
            reflections.extend(arrivals["reflections"].tolist())
            weights.extend(arrivals["weight"].tolist()); paths[-count:] = arrivals["path_m"].tolist()
            receiver_ids.extend(arrivals["receiver_id"].tolist())
            arrival_directions.extend(np.column_stack((arrivals["dx"], arrivals["dy"], arrivals["dz"])).tolist())
        else:
            reflections.extend([-1] * count)  # Unknown, not a zero-reflection claim.
            weights.extend(np.power(specification["albedo"], block["scatters"]).tolist())
            receiver_ids.extend([-1] * count); arrival_directions.extend([[np.nan]*3] * count)
    order = np.argsort(np.asarray(ray_ids), kind="stable")
    ordered = lambda values, dtype=None: np.asarray(values, dtype=dtype)[order]
    positions, directions = [p[i] for i in order], [d[i] for i in order]
    segments = ordered(segment_counts, np.int32)
    return {
        "x": np.concatenate((np.concatenate(positions), np.concatenate(directions)), axis=1).astype(np.float32),
        "label": ordered(labels, bool), "segments": segments,
        "point_label": np.repeat(ordered(labels, bool), segments).astype(np.uint8),
        "ray_weight": ordered(weights, np.float64), "path_m": ordered(paths, np.float64),
        "scatters": ordered(scatter_counts, np.int32), "outcome": ordered(outcomes, "U16"),
        "ray_id": ordered(ray_ids, np.int64), "receiver_id": ordered(receiver_ids, np.int32),
        "arrival_direction": ordered(arrival_directions, np.float32),
        "reflections": ordered(reflections, np.int32),
        "parser_statistics": {"kept_rays": int(len(segments)), "states": int(segments.sum()),
            "removed_zero_length_segments": int(sum(block["removed_zero"] for _, block in blocks)),
            "arrival_path_max_abs_error_m": path_error, "arrival_weight_max_abs_error": weight_error,
            "arrival_scatter_count_match": bool(scatter_ok), "arrival_ray_id_match": bool(ray_id_ok)},
    }


def prepare_scene(specification: dict, cache_root, args) -> dict:
    target = Path(cache_root) / specification["domain"]
    target.mkdir(parents=True, exist_ok=True)
    limit = None if args.max_rays_per_scene == 0 else int(args.max_rays_per_scene)
    sources = [specification["arrivals"], *specification["path_files"].values()]
    metadata = {"sources": {str(path): [path.stat().st_size, path.stat().st_mtime_ns] for path in sources},
                "geometry_hash": specification["geometry_hash"], "limit": limit,
                "feature_version": "oceanphoton_split_paths_v7_fast_objects"}
    names = ("x","label","segments","point_label","ray_weight","path_m","scatters",
             "outcome","ray_id","receiver_id","arrival_direction","reflections")
    metadata_path = target / "metadata.json"
    valid = metadata_path.exists() and json.loads(metadata_path.read_text()) == metadata and all((target/f"{name}.npy").exists() for name in names)
    if args.rebuild_cache or not valid:
        rays = parse_job(specification, limit)
        for name in names:
            np.save(target / f"{name}.npy", rays[name])
        (target / "parser_statistics.json").write_text(json.dumps(rays["parser_statistics"], indent=2))
        metadata_path.write_text(json.dumps(metadata, indent=2))
    record = dict(specification)
    for name in names:
        record[name] = np.load(target / f"{name}.npy", mmap_mode="r")
    return record


def ray_offsets(record: dict) -> tuple[np.ndarray, np.ndarray]:
    segments = np.asarray(record["segments"], np.int64)
    starts = np.r_[0, np.cumsum(segments)[:-1]]
    indices = record.get("ray_indices")
    return (segments, starts) if indices is None else (segments[indices], starts[indices])


def record_labels(record: dict) -> np.ndarray:
    values = np.asarray(record["label"], bool)
    indices = record.get("ray_indices")
    return values if indices is None else values[np.asarray(indices, np.int64)]


def selected_ray_array(record: dict, name: str) -> np.ndarray:
    values = np.asarray(record[name])
    indices = record.get("ray_indices")
    return values if indices is None else values[np.asarray(indices, np.int64)]


def all_state_rows(record: dict) -> np.ndarray:
    segments, starts = ray_offsets(record)
    return np.concatenate([np.arange(start, start + count) for start, count in zip(starts, segments)]) if len(segments) else np.empty(0, np.int64)


def stratified_ray_split(record: dict, seed: int, train_fraction: float, validation_fraction: float) -> dict:
    labels, rng = np.asarray(record["label"], bool), np.random.default_rng(seed)
    output = {name: [] for name in ("train", "validation", "test")}
    for positive in (False, True):
        indices = np.flatnonzero(labels == positive); rng.shuffle(indices)
        one = int(train_fraction * len(indices)); two = one + int(validation_fraction * len(indices))
        for name, part in zip(output, (indices[:one], indices[one:two], indices[two:])):
            output[name].append(part)
    return {name: dict(record, ray_indices=np.sort(np.concatenate(parts)), subset=name) for name, parts in output.items()}


def split_groups(records: list[dict], args) -> tuple[dict[str, list[dict]], str]:
    groups = {name: [] for name in ("train", "validation", "test")}
    split_seed = getattr(args, "split_seed", None)
    split_seed = args.seed if split_seed is None else int(split_seed)
    if args.split_mode == "mixed":
        for index, record in enumerate(records):
            subsets = stratified_ray_split(record, split_seed + 1000*index, args.train_fraction, args.validation_fraction)
            for name in groups:
                groups[name].append(subsets[name])
        description = f"mixed ray split across {len(records)} jobs"
    else:
        by_family = defaultdict(list)
        for record in records:
            by_family[record["scene_family"]].append(record)
        rng = np.random.default_rng(split_seed)
        for items in by_family.values():
            rng.shuffle(items); n = len(items)
            n_train = max(1, int(round(args.train_fraction*n)))
            n_val = max(1, int(round(args.validation_fraction*n))) if n >= 3 else 0
            if n_train + n_val >= n: n_train = max(1, n - n_val - 1)
            groups["train"].extend(items[:n_train]); groups["validation"].extend(items[n_train:n_train+n_val]); groups["test"].extend(items[n_train+n_val:])
        description = "complete-job holdout stratified by scene family"
    for name, subset in groups.items():
        if not subset:
            raise ValueError(f"The {name} split is empty")
    return groups, description


def ray_encoding(position, direction, bands, scale):
    blocks=[position,direction]; base=math.pi*position/float(scale)
    for band in range(bands):
        angle=float(2**band)*base; blocks.extend((torch.sin(angle),torch.cos(angle)))
    return torch.cat(blocks,dim=1)


def _object_tensors(objects, slots, device, label, compact=False):
    if len(objects) > slots:
        raise ValueError(
            f"Scene has {len(objects)} {label} objects but only {slots} slots; "
            f"increase --max-{label}-objects"
        )
    # Training/evaluation keeps the historical fixed slot count. Production
    # inference can keep only active objects because the set encoder is masked
    # and permutation invariant. One masked slot is retained for an empty set
    # because a reduction over a zero-length set is undefined.
    tensor_slots=max(1,len(objects)) if compact else slots
    def padded(name, width):
        value=np.zeros((tensor_slots,width),np.float32)
        if objects:
            value[:len(objects)]=np.asarray([item[name] for item in objects],np.float32).reshape(len(objects),width)
        return torch.as_tensor(value,device=device)
    scalar=lambda name: padded(name,1).squeeze(-1)
    mask=torch.zeros(tensor_slots,dtype=torch.float32,device=device)
    mask[:len(objects)]=1
    tensors={
        "center":padded("center",3), "rotation":padded("rotation",9).reshape(tensor_slots,3,3),
        "half_extents":padded("half_extents",3), "major_radius":scalar("major_radius"),
        "minor_radius":scalar("minor_radius"), "type_one_hot":padded("type_one_hot",len(OBJECT_TYPES)),
        "material":padded("material",3), "mask":mask,
    }
    sizes=torch.cat((tensors["half_extents"],tensors["major_radius"][:,None],tensors["minor_radius"][:,None]),dim=-1)
    tensors["static_features"]=torch.cat((sizes,tensors["type_one_hot"],tensors["material"]),dim=-1)
    return tensors


class SceneGeometry:
    """Precomputed object-level scene tensors used by every prediction batch."""
    def __init__(self, record: dict, args, device, compact=False):
        self.device=device
        self.receiver=_object_tensors(
            record.get("receiver_objects",[]),int(args.max_receiver_objects),device,"receiver",compact
        )
        self.obstacle=_object_tensors(
            record.get("obstacle_objects",[]),int(args.max_obstacle_objects),device,"obstacle",compact
        )
        self.phase_vector=torch.as_tensor(record["phase_vector"],dtype=torch.float32,device=device)
        self.optical_vector=torch.as_tensor(record["optical_vector"],dtype=torch.float32,device=device)
        self.context_vector=torch.cat((self.phase_vector,self.optical_vector),dim=0)


def _signed_distance(local, tensors):
    """Return exact primitive SDFs and documented approximations.

    Plates use an oriented distance to their finite zero-thickness rectangle.
    Generic triangle objects use the signed distance to their descriptor AABB;
    the fast object representation does not retain triangle-level geometry.
    """
    half=tensors["half_extents"][None]
    box_delta=local.abs()-half
    box_distance=torch.linalg.vector_norm(torch.clamp_min(box_delta,0),dim=-1)+torch.clamp_max(box_delta.max(dim=-1).values,0)
    sphere_distance=torch.linalg.vector_norm(local,dim=-1)-half[...,0]
    radial=torch.sqrt(local[...,0].square()+local[...,1].square())-tensors["major_radius"][None]
    torus_distance=torch.sqrt(radial.square()+local[...,2].square())-tensors["minor_radius"][None]
    plate_delta=torch.stack((local[...,0].abs()-half[...,0],local[...,1].abs()-half[...,1]),dim=-1)
    plate_unsigned=torch.sqrt(torch.clamp_min(plate_delta,0).square().sum(-1)+local[...,2].square())
    plate_sign=torch.where(local[...,2] < 0,-torch.ones_like(local[...,2]),torch.ones_like(local[...,2]))
    plate_distance=plate_sign*plate_unsigned
    type_index=tensors["type_one_hot"].argmax(dim=-1)[None]
    return torch.where(type_index==0,plate_distance,
           torch.where(type_index==2,sphere_distance,
           torch.where(type_index==3,torus_distance,box_distance)))


def object_features(position, direction, tensors, forward=None):
    """Build smooth, roll-independent object-local descriptors."""
    if forward is None:
        forward=direction/direction.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    relative=tensors["center"][None]-position[:,None,:]
    relative_local=torch.einsum("boc,ocd->bod",relative,tensors["rotation"])
    forward_local=torch.einsum("bc,ocd->bod",forward,tensors["rotation"])
    center_distance=torch.linalg.vector_norm(relative,dim=-1)
    local=torch.einsum("boc,ocd->bod",position[:,None,:]-tensors["center"][None],tensors["rotation"])
    signed=_signed_distance(local,tensors)
    static=tensors["static_features"][None].expand(len(position),-1,-1)
    return torch.cat((
        relative_local,torch.log1p(center_distance)[...,None],signed[...,None],
        torch.sign(signed)[...,None]*torch.log1p(signed.abs())[...,None],forward_local,static,
    ),dim=-1)


def build_geometries(records, args, device):
    return {record["domain"]: SceneGeometry(record,args,device) for record in records}


def build_inference_geometry(record, args, device):
    """Build a compact scene cache for production inference only."""
    return SceneGeometry(record,args,device,compact=True)


def build_batch(position, direction, geometry: SceneGeometry, args, device):
    if torch.is_tensor(position):
        position=position.to(device=device,dtype=torch.float32)
    else:
        position=torch.as_tensor(np.ascontiguousarray(position),dtype=torch.float32,device=device)
    if torch.is_tensor(direction):
        direction=direction.to(device=device,dtype=torch.float32)
    else:
        direction=torch.as_tensor(np.ascontiguousarray(direction),dtype=torch.float32,device=device)
    count=len(position)
    forward=direction/direction.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    receiver=object_features(position,direction,geometry.receiver,forward)
    obstacle=object_features(position,direction,geometry.obstacle,forward)
    ray=ray_encoding(position,direction,args.fourier_bands,args.fourier_scale)
    context=geometry.context_vector[None].expand(count,-1)
    return {"ray":ray,"receiver":receiver,"receiver_mask":geometry.receiver["mask"][None].expand(count,-1),
            "obstacle":obstacle,"obstacle_mask":geometry.obstacle["mask"][None].expand(count,-1),"context":context}


def batch_from_state_tensor(state, geometry: SceneGeometry, args):
    """Construct one model batch from an ``[N,6]`` state tensor.

    A tracer should pass a CUDA tensor so this function performs no host/device
    transfer. CPU/NumPy input is accepted for integration tests and is moved in
    one operation before position/direction views are taken.
    """
    if torch.is_tensor(state):
        state=state.to(device=geometry.device,dtype=torch.float32,non_blocking=True)
    else:
        state=torch.as_tensor(np.ascontiguousarray(state),dtype=torch.float32,device=geometry.device)
    if state.ndim != 2 or state.shape[1] != 6:
        raise ValueError(f"state must have shape [N,6], got {tuple(state.shape)}")
    return build_batch(state[:,:3],state[:,3:6],geometry,args,geometry.device)


def batch_from_rows(record, rows, geometry, args, device):
    state=np.asarray(record["x"][np.asarray(rows,np.int64)],np.float32)
    return build_batch(state[:,:3],state[:,3:6],geometry,args,device)


def concatenate_batches(batches):
    """Join batches from multiple scenes, padding only their object slots."""
    if not batches:
        raise ValueError("at least one batch is required")
    result={}
    for kind in ("receiver","obstacle"):
        width=max(batch[kind].shape[1] for batch in batches)
        values=[]; masks=[]
        for batch in batches:
            missing=width-batch[kind].shape[1]
            values.append(torch.nn.functional.pad(batch[kind],(0,0,0,missing)))
            masks.append(torch.nn.functional.pad(batch[f"{kind}_mask"],(0,missing)))
        result[kind]=torch.cat(values,dim=0)
        result[f"{kind}_mask"]=torch.cat(masks,dim=0)
    result["ray"]=torch.cat([batch["ray"] for batch in batches],dim=0)
    result["context"]=torch.cat([batch["context"] for batch in batches],dim=0)
    return result


def sample_one_state_per_ray(record, rng, repeats=1):
    segments,starts=ray_offsets(record); keep=segments>0; segments,starts=segments[keep],starts[keep]
    return np.concatenate([starts+(rng.random(len(segments))*segments).astype(np.int64) for _ in range(repeats)])


def fixed_rows(record, seed, maximum):
    rng=np.random.default_rng(seed); rows=sample_one_state_per_ray(record,rng)
    if maximum and len(rows)>maximum: rows=rng.choice(rows,maximum,replace=False)
    return np.sort(rows)


def calculate_normalization(records, geometries, args):
    sums,squares,counts={},{},{}; per=max(1,args.normalization_points//max(len(records),1))
    for index,record in enumerate(records):
        rows=fixed_rows(record,args.seed+17*(index+1),per); geometry=geometries[record["domain"]]
        slots=max(int(args.max_obstacle_objects),int(args.max_receiver_objects))
        chunk=max(1024,min(int(args.feature_chunk),4_000_000//max(1,slots)))
        for start in range(0,len(rows),chunk):
            batch=batch_from_rows(record,rows[start:start+chunk],geometry,args,torch.device("cpu"))
            for key in ("ray","receiver","obstacle","context"):
                values=batch[key].double()
                if key in ("obstacle","receiver"):
                    weight=batch[f"{key}_mask"].double()[...,None]
                    values*=weight; count=weight.sum((0,1)); total=values.sum((0,1)); squared=(values*values).sum((0,1))
                else:
                    count=torch.full((values.shape[-1],),float(values.shape[0])); total=values.sum(0); squared=(values*values).sum(0)
                sums[key]=sums.get(key,0)+total; squares[key]=squares.get(key,0)+squared; counts[key]=counts.get(key,0)+count
    result={}
    for key in sums:
        count=counts[key].clamp_min(1); mean=sums[key]/count; variance=(squares[key]/count-mean*mean).clamp_min(0); std=variance.sqrt(); std[std<1e-6]=1
        mean=torch.where(counts[key]>0,mean,torch.zeros_like(mean))
        if key in ("obstacle","receiver"):
            categorical=torch.as_tensor(OBJECT_CATEGORICAL_FEATURE_INDICES,dtype=torch.long)
            mean[categorical]=0
            std[categorical]=1
        result[key]=(mean.float(),std.float())
    return result


def cir_delay_statistics(times_ns, response):
    """Return energy-weighted mean delay and RMS delay spread."""
    times=np.asarray(times_ns,np.float64); values=np.asarray(response,np.float64)
    valid=np.isfinite(times)&np.isfinite(values)&(values>=0); times,values=times[valid],values[valid]
    total=float(values.sum())
    if not len(values) or total<=0 or float(values.max())<=0:
        return {"energy":total,"mean_delay_ns":None,"rms_delay_spread_ns":None}
    mean=float(np.sum(times*values)/total); rms=float(np.sqrt(np.sum(values*(times-mean)**2)/total))
    return {"energy":total,"mean_delay_ns":mean,"rms_delay_spread_ns":rms}


def weighted_impulses(times_ns, weights, keep=None):
    """Aggregate exact arrival timestamps without regularizing or re-binning."""
    times=np.asarray(times_ns,np.float64); weights=np.asarray(weights,np.float64)
    valid=np.isfinite(times)&np.isfinite(weights)&(weights>=0)
    if keep is not None: valid &= np.asarray(keep,bool)
    times,weights=times[valid],weights[valid]
    if not len(times): return np.empty(0),np.empty(0)
    order=np.argsort(times,kind="stable"); times,weights=times[order],weights[order]
    unique,starts=np.unique(times,return_index=True)
    return unique,np.add.reduceat(weights,starts)


def histogram_cir(times_ns, weights, bin_width_ns, extra_bins=1):
    times=np.asarray(times_ns,np.float64); weights=np.asarray(weights,np.float64)
    valid=np.isfinite(times)&np.isfinite(weights)&(weights>=0); times,weights=times[valid],weights[valid]
    if not len(times): return np.empty(0),np.empty(0),np.empty(0)
    left=math.floor(float(times.min())/bin_width_ns)*bin_width_ns
    right=math.ceil(float(times.max())/bin_width_ns)*bin_width_ns+max(1,int(extra_bins))*bin_width_ns
    edges=np.arange(left,right+.5*bin_width_ns,bin_width_ns); centers=.5*(edges[:-1]+edges[1:])
    response,_=np.histogram(times,bins=edges,weights=weights)
    return centers,response,edges


def arrival_times_ns(record: dict, refractive_index=1.33) -> np.ndarray:
    return refractive_index * selected_ray_array(record,"path_m").astype(np.float64) / C0_M_PER_S * 1e9


def namespace_for_checkpoint(config: dict):
    """Small helper used when inspecting old checkpoints programmatically."""
    return SimpleNamespace(**config)
