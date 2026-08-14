from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class VoteAccumulator:
    positive: np.ndarray
    negative: np.ndarray
    visible: np.ndarray
    positive_views: np.ndarray

    @classmethod
    def create(cls, point_count: int) -> "VoteAccumulator":
        return cls(
            positive=np.zeros(point_count, dtype=np.float32),
            negative=np.zeros(point_count, dtype=np.float32),
            visible=np.zeros(point_count, dtype=np.uint16),
            positive_views=np.zeros(point_count, dtype=np.uint16),
        )

    def add_view(
        self,
        gaussian_indices: np.ndarray,
        person_mask_values: np.ndarray,
        depth_consistent: np.ndarray,
        positive_weight: float,
        negative_weight: float = 0.0,
        mask_outside_policy: str = "ignore",
    ) -> int:
        if not (len(gaussian_indices) == len(person_mask_values) == len(depth_consistent)):
            raise ValueError("Projected Gaussian arrays must have matching lengths.")
        if mask_outside_policy not in {"ignore", "negative"}:
            raise ValueError("mask_outside_policy must be 'ignore' or 'negative'.")
        usable = depth_consistent.astype(bool)
        indices = gaussian_indices[usable]
        person_coverage = np.clip(person_mask_values[usable].astype(np.float32), 0.0, 1.0)
        self.visible[indices] += 1
        self.positive[indices] += person_coverage * positive_weight
        self.positive_views[indices[person_coverage > 0]] += 1
        if mask_outside_policy == "negative" and negative_weight > 0:
            self.negative[indices] += (1.0 - person_coverage) * negative_weight
        return int(np.count_nonzero(person_coverage >= 0.15))

    def confidence(self) -> np.ndarray:
        denominator = self.positive + self.negative
        return np.divide(self.positive, denominator, out=np.zeros_like(self.positive), where=denominator > 0)

    def positive_coverage(self) -> np.ndarray:
        return np.divide(self.positive, self.visible, out=np.zeros_like(self.positive), where=self.visible > 0)

    def retained_mask(self, min_visible_views: int, min_vote_ratio: float) -> np.ndarray:
        return (self.visible >= min_visible_views) & (self.positive_coverage() >= min_vote_ratio)


def expand_from_human_seeds(
    xyz: np.ndarray,
    valid_mask: np.ndarray,
    seed_mask: np.ndarray,
    radius: float,
    iterations: int,
    min_neighbors: int,
    component_gap: float | None = None,
) -> np.ndarray:
    """Expand each connected seed component independently to prevent cross-scene leakage."""
    if radius <= 0 or iterations <= 0 or not np.any(seed_mask):
        return seed_mask.copy()
    valid_indices = np.flatnonzero(valid_mask)
    points = xyz[valid_indices]
    local_seed = seed_mask[valid_indices]
    seed_local_indices = np.flatnonzero(local_seed)
    if len(seed_local_indices) == 0:
        return seed_mask.copy()
    tree = cKDTree(points)
    gap = component_gap if component_gap is not None else max(radius * 1.5, radius + 1e-6)

    parent = np.arange(len(seed_local_indices), dtype=np.int64)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    seed_tree = cKDTree(points[seed_local_indices])
    for source, neighbors in enumerate(seed_tree.query_ball_tree(seed_tree, r=gap)):
        for target in neighbors:
            if target > source:
                union(source, target)
    groups: dict[int, list[int]] = {}
    for local_position, point_index in enumerate(seed_local_indices):
        groups.setdefault(find(local_position), []).append(int(point_index))

    selected_local = np.zeros(len(points), dtype=bool)
    for component_seed_indices in groups.values():
        component_selected = np.zeros(len(points), dtype=bool)
        component_selected[np.asarray(component_seed_indices, dtype=np.int64)] = True
        for _ in range(iterations):
            selected_points = points[component_selected]
            neighbor_lists = tree.query_ball_point(selected_points, r=radius, workers=-1)
            neighbor_counts = np.zeros(len(points), dtype=np.uint16)
            for neighbors in neighbor_lists:
                neighbor_counts[np.asarray(neighbors, dtype=np.int64)] += 1
            additions = (~component_selected) & (neighbor_counts >= min_neighbors)
            if not np.any(additions):
                break
            component_selected |= additions
        selected_local |= component_selected
    expanded = seed_mask.copy()
    expanded[valid_indices[selected_local]] = True
    return expanded
