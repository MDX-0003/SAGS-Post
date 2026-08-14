from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ActorSeedSet:
    actor_index: int
    reference_view: str
    reference_detection_index: int
    reference_box: list[float]
    gaussian_indices: np.ndarray

    def to_dict(self, xyz: np.ndarray) -> dict:
        return {
            "actor_index": self.actor_index,
            "reference_view": self.reference_view,
            "reference_detection_index": self.reference_detection_index,
            "reference_box": [float(value) for value in self.reference_box],
            "seed_count": int(len(self.gaussian_indices)),
            "gaussian_indices": [int(index) for index in self.gaussian_indices],
            "seed_xyz": xyz[self.gaussian_indices].astype(float).tolist(),
        }


def _box_area(box: list[float]) -> float:
    left, top, right, bottom = box
    return max(0.0, right - left) * max(0.0, bottom - top)


def choose_reference_instances(candidates: list[dict], max_actors: int, reference_view: str = "auto") -> list[dict]:
    """Choose stable central actor masks from a single reference camera.

    Selecting all actors in one image preserves their identity before any 3D evidence
    is accumulated. This is specifically preferable to greedy cross-view detection
    matching when one actor is kneeling or heavily occluded.
    """
    by_view: dict[str, list[dict]] = {}
    for candidate in candidates:
        if reference_view != "auto" and candidate["camera"].name != reference_view:
            continue
        if int(np.count_nonzero(candidate["coverage"] >= 0.02)) == 0:
            continue
        by_view.setdefault(candidate["camera"].name, []).append(candidate)
    if not by_view:
        return []
    ranked_views: list[tuple[float, str, list[dict]]] = []
    for name, items in by_view.items():
        ranked = sorted(items, key=lambda item: float(item["detection"].score) * np.sqrt(_box_area(item["box"])), reverse=True)
        top = ranked[:max_actors]
        if len(top) < max_actors:
            continue
        score = sum(float(item["detection"].score) * np.sqrt(_box_area(item["box"])) for item in top)
        ranked_views.append((score, name, top))
    if not ranked_views:
        best_name, best_items = max(by_view.items(), key=lambda pair: max(float(item["detection"].score) for item in pair[1]))
        return sorted(best_items, key=lambda item: float(item["detection"].score) * np.sqrt(_box_area(item["box"])), reverse=True)[:max_actors]
    return max(ranked_views, key=lambda item: item[0])[2]


def select_spatial_seeds(
    gaussian_indices: np.ndarray,
    coverage: np.ndarray,
    xyz: np.ndarray,
    min_coverage: float,
    seed_count: int,
    min_distance: float,
) -> np.ndarray:
    """Greedily choose high-coverage 3D points with spatial diversity."""
    valid = coverage >= min_coverage
    candidates = gaussian_indices[valid]
    if len(candidates) == 0:
        return np.empty(0, dtype=np.int64)
    candidate_scores = coverage[valid]
    order = np.argsort(candidate_scores)[::-1]
    selected: list[int] = []
    selected_xyz: list[np.ndarray] = []
    for position in order:
        index = int(candidates[position])
        point = xyz[index]
        if selected_xyz and min_distance > 0:
            distances = np.linalg.norm(np.asarray(selected_xyz) - point, axis=1)
            if float(distances.min()) < min_distance:
                continue
        selected.append(index)
        selected_xyz.append(point)
        if len(selected) >= seed_count:
            break
    if len(selected) < min(seed_count, len(candidates)):
        for position in order:
            index = int(candidates[position])
            if index not in selected:
                selected.append(index)
                if len(selected) >= seed_count:
                    break
    return np.asarray(selected, dtype=np.int64)


def make_prompt_box(box_xyxy: list[float], width: int, height: int, scale: float) -> list[float]:
    left, top, right, bottom = [float(value) for value in box_xyxy]
    center_x, center_y = (left + right) * 0.5, (top + bottom) * 0.5
    half_width, half_height = (right - left) * scale * 0.5, (bottom - top) * scale * 0.5
    return [max(0.0, center_x - half_width), max(0.0, center_y - half_height), min(float(width - 1), center_x + half_width), min(float(height - 1), center_y + half_height)]



def choose_actor_instance_mask(
    instance_masks: list[np.ndarray],
    detections: list,
    seed_pixels: np.ndarray,
    prior_box: list[float],
    image_width: int,
    image_height: int,
    min_score: float,
    box_weight: float,
) -> tuple[np.ndarray | None, int | None, float]:
    """Choose the current-view DINO+SAM instance containing the actor's 3D prompts.

    This preserves the instance separation already visible in the DINO/SAM overlays,
    while seeds solve the varying DINO ordering across cameras.
    """
    if len(seed_pixels) == 0 or not instance_masks:
        return None, None, 0.0
    points = np.asarray(seed_pixels, dtype=np.int32)
    left, top, right, bottom = [float(value) for value in prior_box]
    prior_center = np.asarray([(left + right) * 0.5 / image_width, (top + bottom) * 0.5 / image_height], dtype=np.float32)
    prior_size = np.asarray([max(right - left, 1.0) / image_width, max(bottom - top, 1.0) / image_height], dtype=np.float32)
    best_index: int | None = None
    best_score = -np.inf
    for index, (mask, detection) in enumerate(zip(instance_masks, detections)):
        positive_support = float(mask[points[:, 1], points[:, 0]].mean())
        box = detection.box_xyxy
        center = np.asarray([(box[0] + box[2]) * 0.5 / image_width, (box[1] + box[3]) * 0.5 / image_height], dtype=np.float32)
        size = np.asarray([max(box[2] - box[0], 1.0) / image_width, max(box[3] - box[1], 1.0) / image_height], dtype=np.float32)
        center_similarity = float(np.exp(-np.square(np.linalg.norm(center - prior_center) / 0.45)))
        size_similarity = float(np.exp(-np.square(np.linalg.norm(np.log(size / prior_size)) / 1.2)))
        score = positive_support + box_weight * (0.65 * center_similarity + 0.35 * size_similarity)
        if score > best_score:
            best_score = score
            best_index = index
    if best_index is None or best_score < min_score:
        return None, None, float(best_score if np.isfinite(best_score) else 0.0)
    return instance_masks[best_index], best_index, float(best_score)


def make_actor_exclusive_scores(actor_scores: list[np.ndarray], margin: float, background_margin: float) -> tuple[list[np.ndarray], np.ndarray]:
    """Assign each Gaussian to at most one actor and suppress ambiguous/background scores."""
    if not actor_scores:
        return [], np.empty(0, dtype=np.int64)
    stacked = np.stack(actor_scores, axis=0)
    winners = np.argmax(stacked, axis=0)
    top = np.max(stacked, axis=0)
    if stacked.shape[0] == 1:
        second = np.zeros_like(top)
    else:
        second = np.partition(stacked, -2, axis=0)[-2]
    exclusive = []
    for actor_index, score in enumerate(actor_scores):
        owned = (winners == actor_index) & (score >= second + margin) & (score >= background_margin)
        exclusive.append(np.where(owned, score, 0.0).astype(np.float32))
    return exclusive, winners.astype(np.int64)



def adaptive_actor_seed_mask(score: np.ndarray, valid_mask: np.ndarray, quantile: float, floor: float) -> tuple[np.ndarray, float]:
    """Use a per-actor score distribution threshold instead of a global fixed cutoff."""
    values = score[valid_mask & (score > 0)]
    if len(values) == 0:
        return np.zeros_like(valid_mask, dtype=bool), float(floor)
    threshold = max(float(floor), float(np.quantile(values, np.clip(quantile, 0.0, 1.0))))
    return valid_mask & (score >= threshold), threshold


def filter_small_components(xyz: np.ndarray, mask: np.ndarray, radius: float, min_component_size: int) -> np.ndarray:
    """Discard isolated 3D fragments with bounded local graph construction.

    Dense 3DGS clouds can create millions of radius-neighbor edges.  We only need
    enough short edges to identify meaningful connected actor components, so each
    node is linked to a bounded number of nearest neighbors inside the radius.
    """
    from scipy.spatial import cKDTree

    selected = np.flatnonzero(mask)
    if len(selected) == 0 or min_component_size <= 1:
        return mask.copy()
    points = xyz[selected]
    tree = cKDTree(points)
    neighbor_count = min(12, len(selected))
    distances, neighbors = tree.query(points, k=neighbor_count, distance_upper_bound=max(radius, 1e-6), workers=-1)
    if neighbor_count == 1:
        distances = distances[:, None]
        neighbors = neighbors[:, None]
    parent = np.arange(len(selected), dtype=np.int64)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for source, (row_distances, row_neighbors) in enumerate(zip(distances, neighbors)):
        for distance, target in zip(np.atleast_1d(row_distances), np.atleast_1d(row_neighbors)):
            if np.isfinite(distance) and target < len(selected) and target != source:
                union(source, int(target))
    component_sizes: dict[int, int] = {}
    roots = np.empty(len(selected), dtype=np.int64)
    for position in range(len(selected)):
        roots[position] = find(position)
        component_sizes[roots[position]] = component_sizes.get(roots[position], 0) + 1
    keep_local = np.asarray([component_sizes[root] >= min_component_size for root in roots], dtype=bool)
    output = np.zeros_like(mask, dtype=bool)
    output[selected[keep_local]] = True
    return output



def retain_near_actor_seeds(xyz: np.ndarray, valid_mask: np.ndarray, seed_mask: np.ndarray, radius: float) -> np.ndarray:
    """Keep only valid Gaussians within a finite radius of clean actor seeds.

    Unlike iterative graph expansion, this cannot walk through a connected stage or
    audience surface. It is therefore appropriate for recall-oriented but bounded
    final extraction in dense 3DGS reconstructions.
    """
    from scipy.spatial import cKDTree

    seed_indices = np.flatnonzero(seed_mask)
    valid_indices = np.flatnonzero(valid_mask)
    if len(seed_indices) == 0 or len(valid_indices) == 0:
        return np.zeros_like(valid_mask, dtype=bool)
    tree = cKDTree(xyz[seed_indices])
    distances, _ = tree.query(xyz[valid_indices], k=1, workers=-1)
    output = np.zeros_like(valid_mask, dtype=bool)
    output[valid_indices[distances <= max(radius, 0.0)]] = True
    return output



def retain_connected_actor_shell(
    xyz: np.ndarray,
    valid_mask: np.ndarray,
    core_mask: np.ndarray,
    candidate_mask: np.ndarray,
    radius: float,
    iterations: int,
) -> np.ndarray:
    """Grow an actor core only through confidence-supported nearby Gaussians.

    This fills low-confidence limbs attached to a trusted actor body, but cannot
    cross arbitrary stage surfaces because every added point must itself have at
    least some semantic actor evidence and lie close to the existing actor shell.
    """
    from scipy.spatial import cKDTree

    selected = core_mask.copy()
    candidates = valid_mask & candidate_mask & ~selected
    if not np.any(selected) or not np.any(candidates) or radius <= 0 or iterations <= 0:
        return selected
    for _ in range(iterations):
        source_points = xyz[selected]
        candidate_indices = np.flatnonzero(candidates)
        if len(source_points) == 0 or len(candidate_indices) == 0:
            break
        tree = cKDTree(source_points)
        distances, _ = tree.query(xyz[candidate_indices], k=1, workers=-1)
        additions = candidate_indices[distances <= radius]
        if len(additions) == 0:
            break
        selected[additions] = True
        candidates[additions] = False
    return selected



def actor_seed_envelope_mask(
    xyz: np.ndarray,
    candidate_mask: np.ndarray,
    actor_seed_indices: list[np.ndarray],
    margin: float,
) -> np.ndarray:
    """Keep candidate Gaussians inside the combined stable 3D actor-seed envelope.

    Reference seeds are selected from separate DINO+SAM actor masks before any noisy
    multi-view expansion.  Their envelope is therefore much tighter and safer than
    an envelope derived from an already-expanded actor core.
    """
    valid_sets = [indices for indices in actor_seed_indices if len(indices)]
    if not valid_sets:
        return candidate_mask.copy()
    seed_points = xyz[np.concatenate(valid_sets)]
    lower = seed_points.min(axis=0) - margin
    upper = seed_points.max(axis=0) + margin
    inside = np.all((xyz >= lower) & (xyz <= upper), axis=1)
    return candidate_mask & inside
