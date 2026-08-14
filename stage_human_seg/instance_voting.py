from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class InstanceEvidence:
    key: str
    view_name: str
    view_index: int
    detection_index: int
    detection_score: float
    box_xyxy: np.ndarray
    gaussian_indices: np.ndarray
    coverage: np.ndarray
    center: np.ndarray

    @property
    def box_center(self) -> np.ndarray:
        return np.array([(self.box_xyxy[0] + self.box_xyxy[2]) / 2.0, (self.box_xyxy[1] + self.box_xyxy[3]) / 2.0], dtype=np.float32)

    @property
    def box_area(self) -> float:
        return float(max(self.box_xyxy[2] - self.box_xyxy[0], 1.0) * max(self.box_xyxy[3] - self.box_xyxy[1], 1.0))


def build_instance_evidence(
    key: str,
    view_name: str,
    view_index: int,
    detection_index: int,
    detection_score: float,
    box_xyxy: list[float],
    gaussian_indices: np.ndarray,
    coverage: np.ndarray,
    xyz: np.ndarray,
    min_coverage: float,
) -> InstanceEvidence | None:
    keep = coverage >= min_coverage
    indices = gaussian_indices[keep]
    values = coverage[keep]
    if len(indices) == 0:
        return None
    center = np.average(xyz[indices], axis=0, weights=np.maximum(values, 1e-4))
    return InstanceEvidence(
        key=key,
        view_name=view_name,
        view_index=view_index,
        detection_index=detection_index,
        detection_score=detection_score,
        box_xyxy=np.asarray(box_xyxy, dtype=np.float32),
        gaussian_indices=indices,
        coverage=values,
        center=center,
    )


def select_primary_instances(instances: list[InstanceEvidence], max_actors: int) -> list[InstanceEvidence]:
    """Keep the best few person instances per view; removes audience fragments and duplicate boxes."""
    by_view: dict[str, list[InstanceEvidence]] = {}
    for instance in instances:
        by_view.setdefault(instance.view_name, []).append(instance)
    selected: list[InstanceEvidence] = []
    for view_instances in by_view.values():
        ranked = sorted(
            view_instances,
            key=lambda item: (item.detection_score * np.sqrt(item.box_area) * np.log1p(len(item.gaussian_indices))),
            reverse=True,
        )
        selected.extend(ranked[:max_actors])
    return selected


def _similarity(left: InstanceEvidence, right: InstanceEvidence, image_diagonal: float) -> float:
    overlap = len(set(left.gaussian_indices.tolist()).intersection(right.gaussian_indices.tolist())) / max(
        min(len(left.gaussian_indices), len(right.gaussian_indices)), 1
    )
    center_distance = float(np.linalg.norm(left.center - right.center))
    center_similarity = np.exp(-(center_distance / 1.0) ** 2)
    box_distance = float(np.linalg.norm(left.box_center - right.box_center) / max(image_diagonal, 1.0))
    box_similarity = np.exp(-(box_distance / 0.35) ** 2)
    size_ratio = min(left.box_area, right.box_area) / max(left.box_area, right.box_area)
    return float(0.55 * overlap + 0.25 * center_similarity + 0.15 * box_similarity + 0.05 * size_ratio)


def build_actor_tracks(instances: list[InstanceEvidence], max_actors: int, image_diagonal: float) -> list[list[int]]:
    """Greedily associate high-quality person instances across ordered COLMAP views.

    Each track contains at most one instance per view. New tracks are spawned only until
    max_actors is reached; low-quality audience fragments are ignored rather than merged.
    """
    if not instances:
        return []
    ordered_views = sorted({item.view_index for item in instances})
    by_view: dict[int, list[tuple[int, InstanceEvidence]]] = {}
    for index, instance in enumerate(instances):
        by_view.setdefault(instance.view_index, []).append((index, instance))
    tracks: list[list[int]] = []
    for view_index in ordered_views:
        candidates = sorted(
            by_view[view_index],
            key=lambda pair: pair[1].detection_score * np.sqrt(pair[1].box_area) * np.log1p(len(pair[1].gaussian_indices)),
            reverse=True,
        )
        assigned: set[int] = set()
        for track_index, track in enumerate(tracks):
            previous = instances[track[-1]]
            options = [(candidate_index, candidate) for candidate_index, candidate in candidates if candidate_index not in assigned]
            if not options:
                continue
            candidate_index, candidate = max(options, key=lambda pair: _similarity(previous, pair[1], image_diagonal))
            if _similarity(previous, candidate, image_diagonal) >= 0.12:
                track.append(candidate_index)
                assigned.add(candidate_index)
        for candidate_index, _ in candidates:
            if candidate_index not in assigned and len(tracks) < max_actors:
                tracks.append([candidate_index])
                assigned.add(candidate_index)
    return [track for track in tracks if len(track) >= 2]


def actor_confidences(actor_tracks: list[list[int]], instances: list[InstanceEvidence], point_count: int) -> list[np.ndarray]:
    outputs: list[np.ndarray] = []
    for track in actor_tracks:
        confidence = np.zeros(point_count, dtype=np.float32)
        view_counts = np.zeros(point_count, dtype=np.uint16)
        for instance_index in track:
            evidence = instances[instance_index]
            confidence[evidence.gaussian_indices] += evidence.coverage
            view_counts[evidence.gaussian_indices] += 1
        outputs.append(np.divide(confidence, view_counts, out=np.zeros_like(confidence), where=view_counts > 0))
    return outputs
