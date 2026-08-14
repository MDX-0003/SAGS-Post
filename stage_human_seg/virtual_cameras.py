from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .types import SegmentationConfig, VirtualCameraSpec


def normalize(vector: np.ndarray) -> np.ndarray:
    magnitude = np.linalg.norm(vector)
    if magnitude < 1e-8:
        raise ValueError("Cannot normalize a zero-length vector.")
    return vector / magnitude


def look_at_world_to_camera(position: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = normalize(target - position)
    right = normalize(np.cross(forward, up))
    corrected_up = normalize(np.cross(right, forward))
    rotation = np.stack([right, corrected_up, -forward], axis=0)
    translation = -rotation @ position
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def generate_virtual_cameras(points: np.ndarray, config: SegmentationConfig) -> list[VirtualCameraSpec]:
    lower = np.percentile(points, 2, axis=0)
    upper = np.percentile(points, 98, axis=0)
    center = (lower + upper) / 2.0
    span = np.maximum(upper - lower, 1e-3)
    vertical_axis = int(np.argmin(span))
    horizontal_axes = [axis for axis in range(3) if axis != vertical_axis]
    horizontal_span = float(np.linalg.norm(span[horizontal_axes]))
    distance = max(horizontal_span * config.camera_distance_scale, float(np.max(span)) * 1.25)
    near = max(distance * 0.02, 0.01)
    far = distance + float(np.linalg.norm(span)) * 3.0
    fovy = math.radians(config.fov_degrees)
    fovx = 2.0 * math.atan(math.tan(fovy / 2.0) * config.image_width / config.image_height)
    up = np.zeros(3, dtype=np.float64)
    up[vertical_axis] = 1.0
    base_direction = np.zeros(3, dtype=np.float64)
    base_direction[horizontal_axes[0]] = -1.0
    side_direction = np.zeros(3, dtype=np.float64)
    side_direction[horizontal_axes[1]] = 1.0
    angles = np.linspace(-config.azimuth_span_degrees / 2.0, config.azimuth_span_degrees / 2.0, config.view_count)
    elevation = math.radians(config.elevation_degrees)
    cameras: list[VirtualCameraSpec] = []
    for index, degrees in enumerate(angles):
        azimuth = math.radians(float(degrees))
        horizontal = normalize(math.cos(azimuth) * base_direction + math.sin(azimuth) * side_direction)
        direction = normalize(horizontal * math.cos(elevation) + up * math.sin(elevation))
        position = center - direction * distance
        cameras.append(
            VirtualCameraSpec(
                name=f"view_{index:03d}",
                position=position.tolist(),
                target=center.tolist(),
                up=up.tolist(),
                fovx_radians=fovx,
                fovy_radians=fovy,
                width=config.image_width,
                height=config.image_height,
                znear=near,
                zfar=far,
            )
        )
    return cameras
