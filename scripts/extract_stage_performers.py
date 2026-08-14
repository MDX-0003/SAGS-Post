"""Offline stage-performer extraction from a standard 3DGS PLY model."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.ndimage import binary_closing


@dataclass
class Component:
    label: int
    voxel_count: int
    point_count: int
    opacity_mass: float
    center: list[float]
    extents: list[float]
    horizontal_distance: float
    vertical_extent: float
    compactness: float
    uprightness: float
    score: float
    accepted: bool
    rejection_reason: str | None


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-values))


def robust_inlier_mask(points: np.ndarray, multiplier: float = 8.0) -> np.ndarray:
    median = np.median(points, axis=0)
    mad = np.median(np.abs(points - median), axis=0)
    scale = np.maximum(1.4826 * mad, 1e-6)
    return np.all(np.abs(points - median) <= multiplier * scale, axis=1)


def estimate_voxel_size(points: np.ndarray) -> float:
    span = np.percentile(points, 95, axis=0) - np.percentile(points, 5, axis=0)
    scene_size = float(np.median(span[span > 0]))
    return float(np.clip(scene_size / 110.0, 0.035, 0.12))


def pca_axes(points: np.ndarray) -> np.ndarray:
    centered = points - np.median(points, axis=0)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    return vectors


def component_labels(voxels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique_voxels, inverse = np.unique(voxels, axis=0, return_inverse=True)
    voxel_lookup = {tuple(voxel): index for index, voxel in enumerate(unique_voxels)}
    labels = np.full(len(unique_voxels), -1, dtype=np.int32)
    offsets = np.array(
        [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if (dx, dy, dz) != (0, 0, 0)
        ],
        dtype=np.int32,
    )
    label = 0
    for seed in range(len(unique_voxels)):
        if labels[seed] != -1:
            continue
        labels[seed] = label
        queue = [seed]
        while queue:
            current = queue.pop()
            for neighbor in unique_voxels[current] + offsets:
                neighbor_index = voxel_lookup.get(tuple(neighbor))
                if neighbor_index is not None and labels[neighbor_index] == -1:
                    labels[neighbor_index] = label
                    queue.append(neighbor_index)
        label += 1
    return labels, labels[inverse]


def compute_components(
    points: np.ndarray,
    point_labels: np.ndarray,
    opacity: np.ndarray,
    axes: np.ndarray,
    center_radius: float,
    min_component_points: int,
    max_component_points: int,
) -> list[Component]:
    scene_center = np.median(points, axis=0)
    local = (points - scene_center) @ axes.T
    vertical_index = int(np.argmax(np.ptp(local, axis=0)))
    horizontal_indices = [index for index in range(3) if index != vertical_index]
    components: list[Component] = []
    for label in np.unique(point_labels):
        indices = np.flatnonzero(point_labels == label)
        component_points = points[indices]
        component_local = local[indices]
        extents = np.ptp(component_local, axis=0)
        vertical_extent = float(extents[vertical_index])
        horizontal_extent = float(np.linalg.norm(extents[horizontal_indices]))
        center = np.average(component_points, axis=0, weights=opacity[indices]).tolist()
        center_local = (np.asarray(center) - scene_center) @ axes.T
        horizontal_distance = float(np.linalg.norm(center_local[horizontal_indices]))
        volume = float(np.prod(np.maximum(extents, 1e-4)))
        compactness = float(len(indices) / volume)
        uprightness = float(vertical_extent / max(horizontal_extent, 1e-4))
        opacity_mass = float(np.sum(opacity[indices]))
        score = (
            math.log1p(opacity_mass)
            * min(1.0, uprightness / 1.15)
            * math.exp(-((horizontal_distance / max(center_radius, 1e-4)) ** 2))
            * min(1.0, compactness / 8000.0)
        )
        reason = None
        if len(indices) < min_component_points:
            reason = "too_few_points"
        elif len(indices) > max_component_points:
            reason = "too_many_points"
        elif vertical_extent < 0.45:
            reason = "too_short"
        elif uprightness < 0.35:
            reason = "too_flat"
        elif horizontal_distance > center_radius:
            reason = "outside_center_region"
        components.append(
            Component(
                label=int(label),
                voxel_count=0,
                point_count=int(len(indices)),
                opacity_mass=opacity_mass,
                center=[float(value) for value in center],
                extents=[float(value) for value in extents],
                horizontal_distance=horizontal_distance,
                vertical_extent=vertical_extent,
                compactness=compactness,
                uprightness=uprightness,
                score=float(score),
                accepted=reason is None,
                rejection_reason=reason,
            )
        )
    return components


def smooth_selected_mask(
    voxels: np.ndarray,
    selected_point_mask: np.ndarray,
    voxel_size: float,
    max_added_distance: float,
) -> np.ndarray:
    """Close small holes around selected components without indexing outside a local grid."""
    if not np.any(selected_point_mask):
        return selected_point_mask
    selected_voxels = np.unique(voxels[selected_point_mask], axis=0)
    lower = selected_voxels.min(axis=0) - 2
    upper = selected_voxels.max(axis=0) + 2
    shape = tuple((upper - lower + 1).tolist())
    if np.prod(shape) > 12_000_000:
        return selected_point_mask

    grid = np.zeros(shape, dtype=bool)
    grid[tuple((selected_voxels - lower).T)] = True
    closed = binary_closing(grid, structure=np.ones((3, 3, 3), dtype=bool), iterations=1)

    in_local_bounds = np.all((voxels >= lower) & (voxels <= upper), axis=1)
    candidate_indices = np.flatnonzero(in_local_bounds & ~selected_point_mask)
    if len(candidate_indices) == 0:
        return selected_point_mask
    local_voxels = voxels[candidate_indices] - lower
    point_in_closed = closed[tuple(local_voxels.T)]
    candidate_indices = candidate_indices[point_in_closed]
    if len(candidate_indices) == 0:
        return selected_point_mask

    selected_lookup = {tuple(voxel) for voxel in selected_voxels}
    offsets = np.array(
        [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
        dtype=np.int32,
    )
    adjacent = np.fromiter(
        (
            any(tuple(voxels[index] + offset) in selected_lookup for offset in offsets)
            for index in candidate_indices
        ),
        dtype=bool,
        count=len(candidate_indices),
    )
    refined = selected_point_mask.copy()
    refined[candidate_indices[adjacent]] = True
    return refined


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automatically retain central stage-performer Gaussians from a 3DGS PLY."
    )
    parser.add_argument("input_ply", type=Path, help="Input 3DGS PLY file.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output directory.")
    parser.add_argument("--voxel-size", type=float, default=None, help="Voxel size in scene units; auto by default.")
    parser.add_argument("--min-opacity", type=float, default=0.01, help="Minimum sigmoid opacity.")
    parser.add_argument("--max-scale", type=float, default=1.0, help="Maximum activated Gaussian axis scale.")
    parser.add_argument("--center-radius", type=float, default=None, help="Central-stage horizontal radius; auto by default.")
    parser.add_argument("--max-actors", type=int, default=4, help="Maximum retained performer components.")
    parser.add_argument("--min-component-points", type=int, default=250, help="Minimum points per candidate component.")
    parser.add_argument("--max-component-fraction", type=float, default=0.40, help="Reject components larger than this valid-point fraction.")
    parser.add_argument("--no-boundary-smoothing", action="store_true", help="Disable voxel boundary closing.")
    parser.add_argument("--dry-run", action="store_true", help="Write report only; do not write PLY files.")
    return parser


def write_ply(path: Path, source: PlyData, keep_mask: np.ndarray) -> None:
    elements = []
    for element in source.elements:
        if element.name == "vertex":
            elements.append(PlyElement.describe(element.data[keep_mask], "vertex"))
        else:
            elements.append(element)
    PlyData(elements, text=source.text, byte_order=source.byte_order).write(path)


def run(args: argparse.Namespace) -> dict:
    source = PlyData.read(args.input_ply)
    if "vertex" not in source:
        raise ValueError("PLY has no vertex element.")
    vertex = source["vertex"].data
    required = {"x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2"}
    missing = sorted(required.difference(vertex.dtype.names))
    if missing:
        raise ValueError(f"PLY is not a standard 3DGS PLY; missing fields: {', '.join(missing)}")
    points = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float64)
    opacity = sigmoid(np.asarray(vertex["opacity"], dtype=np.float64))
    scales = np.exp(
        np.clip(
            np.column_stack([vertex["scale_0"], vertex["scale_1"], vertex["scale_2"]]).astype(np.float64),
            -30.0,
            10.0,
        )
    )
    prefilter = (
        np.isfinite(points).all(axis=1)
        & (opacity >= args.min_opacity)
        & (np.max(scales, axis=1) <= args.max_scale)
    )
    robust = np.zeros(len(points), dtype=bool)
    robust[prefilter] = robust_inlier_mask(points[prefilter])
    valid_mask = prefilter & robust
    valid_points = points[valid_mask]
    valid_opacity = opacity[valid_mask]
    if len(valid_points) == 0:
        raise RuntimeError("No Gaussians remain after prefiltering; lower --min-opacity or raise --max-scale.")
    voxel_size = args.voxel_size or estimate_voxel_size(valid_points)
    scene_center = np.median(valid_points, axis=0)
    voxels = np.floor((valid_points - scene_center) / voxel_size).astype(np.int32)
    voxel_labels, point_labels = component_labels(voxels)
    axes = pca_axes(valid_points)
    local = (valid_points - scene_center) @ axes.T
    vertical_index = int(np.argmax(np.ptp(local, axis=0)))
    horizontal_indices = [index for index in range(3) if index != vertical_index]
    horizontal_span = float(np.linalg.norm(np.ptp(local[:, horizontal_indices], axis=0)))
    center_radius = args.center_radius or 0.45 * horizontal_span
    components = compute_components(
        valid_points,
        point_labels,
        valid_opacity,
        axes,
        center_radius,
        args.min_component_points,
        max_component_points=max(args.min_component_points, int(len(valid_points) * args.max_component_fraction)),
    )
    voxel_counts = np.bincount(voxel_labels)
    for component in components:
        component.voxel_count = int(voxel_counts[component.label])
    candidates = sorted((item for item in components if item.accepted), key=lambda item: item.score, reverse=True)
    selected_components = candidates[: args.max_actors]
    selected_labels = {item.label for item in selected_components}
    selected_valid_mask = np.isin(point_labels, list(selected_labels))
    if not args.no_boundary_smoothing:
        selected_valid_mask = smooth_selected_mask(voxels, selected_valid_mask, voxel_size, voxel_size * 2.1)
    final_mask = np.zeros(len(points), dtype=bool)
    final_mask[np.flatnonzero(valid_mask)[selected_valid_mask]] = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input_ply.stem
    report = {
        "input_ply": str(args.input_ply.resolve()),
        "algorithm": "SAGS-inspired offline 3D spatial propagation and central-performer ranking",
        "source_vertex_count": int(len(points)),
        "prefilter_vertex_count": int(np.count_nonzero(prefilter)),
        "valid_vertex_count": int(np.count_nonzero(valid_mask)),
        "retained_vertex_count": int(np.count_nonzero(final_mask)),
        "retained_ratio": float(np.mean(final_mask)),
        "parameters": {
            "voxel_size": float(voxel_size),
            "min_opacity": args.min_opacity,
            "max_scale": args.max_scale,
            "center_radius": float(center_radius),
            "max_actors": args.max_actors,
            "min_component_points": args.min_component_points,
            "boundary_smoothing": not args.no_boundary_smoothing,
        },
        "pca_vertical_axis": int(vertical_index),
        "component_count": len(components),
        "selected_component_labels": sorted(int(label) for label in selected_labels),
        "components": [asdict(component) for component in sorted(components, key=lambda item: item.score, reverse=True)],
    }
    report_path = args.output_dir / f"{stem}_performer_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = args.output_dir / f"{stem}_performer_labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["vertex_index", "is_valid", "component_label", "is_retained"])
        labels_all = np.full(len(points), -1, dtype=np.int32)
        labels_all[valid_mask] = point_labels
        for index in range(len(points)):
            writer.writerow([index, int(valid_mask[index]), int(labels_all[index]), int(final_mask[index])])
    if not args.dry_run:
        write_ply(args.output_dir / f"{stem}_performers.ply", source, final_mask)
        write_ply(args.output_dir / f"{stem}_candidates.ply", source, valid_mask)
    return report


def main() -> None:
    args = build_parser().parse_args()
    report = run(args)
    print(json.dumps({key: report[key] for key in ("source_vertex_count", "valid_vertex_count", "retained_vertex_count", "retained_ratio", "selected_component_labels")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
