from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import VirtualCameraSpec


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = qvec.astype(np.float64)
    return np.array(
        [
            [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qw * qz, 2 * qx * qz + 2 * qw * qy],
            [2 * qx * qy + 2 * qw * qz, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qw * qx],
            [2 * qx * qz - 2 * qw * qy, 2 * qy * qz + 2 * qw * qx, 1 - 2 * qx * qx - 2 * qy * qy],
        ],
        dtype=np.float64,
    )


def _read_cameras_text(path: Path) -> dict[int, tuple[int, int, float, float]]:
    cameras: dict[int, tuple[int, int, float, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        values = line.split()
        camera_id, model, width, height = int(values[0]), values[1], int(values[2]), int(values[3])
        params = [float(value) for value in values[4:]]
        if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
            focal_x = focal_y = params[0]
        elif model in {"PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"}:
            focal_x, focal_y = params[:2]
        else:
            raise ValueError(f"Unsupported COLMAP camera model {model} for camera {camera_id}.")
        cameras[camera_id] = (width, height, focal_x, focal_y)
    return cameras


def _read_images_text(path: Path) -> list[tuple[int, np.ndarray, np.ndarray, int, str]]:
    records: list[tuple[int, np.ndarray, np.ndarray, int, str]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("#"):
            continue
        values = line.split()
        if len(values) < 10:
            continue
        image_id = int(values[0])
        qvec = np.asarray([float(value) for value in values[1:5]], dtype=np.float64)
        tvec = np.asarray([float(value) for value in values[5:8]], dtype=np.float64)
        camera_id = int(values[8])
        name = values[9]
        records.append((image_id, qvec, tvec, camera_id, name))
        if index < len(lines):
            index += 1
    return records


def _read_colmap_using_sags(sparse_dir: Path):
    import sys

    sags_parent = Path(__file__).resolve().parents[1] / "SAGS-main" / "SAGS-main"
    if sags_parent.is_dir() and str(sags_parent) not in sys.path:
        sys.path.insert(0, str(sags_parent))
    from gaussiansplatting.scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary

    return read_intrinsics_binary(sparse_dir / "cameras.bin"), read_extrinsics_binary(sparse_dir / "images.bin")


def load_colmap_cameras(sparse_dir: Path, max_views: int) -> list[VirtualCameraSpec]:
    sparse_dir = sparse_dir.resolve()
    cameras_bin, images_bin = sparse_dir / "cameras.bin", sparse_dir / "images.bin"
    if cameras_bin.is_file() and images_bin.is_file():
        intrinsics, extrinsics = _read_colmap_using_sags(sparse_dir)
        records = [(image.id, image.qvec, image.tvec, image.camera_id, image.name) for image in extrinsics.values()]
        camera_map = {}
        for camera_id, camera in intrinsics.items():
            if camera.model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
                focal_x = focal_y = float(camera.params[0])
            else:
                focal_x, focal_y = float(camera.params[0]), float(camera.params[1])
            camera_map[camera_id] = (int(camera.width), int(camera.height), focal_x, focal_y)
    else:
        cameras_txt, images_txt = sparse_dir / "cameras.txt", sparse_dir / "images.txt"
        if not cameras_txt.is_file() or not images_txt.is_file():
            raise FileNotFoundError(f"Expected cameras/images .bin or .txt files in {sparse_dir}")
        camera_map = _read_cameras_text(cameras_txt)
        records = _read_images_text(images_txt)
    records.sort(key=lambda item: item[4])
    if not records:
        raise RuntimeError(f"No COLMAP image records found in {sparse_dir}")
    sample_indices = np.linspace(0, len(records) - 1, min(max_views, len(records)), dtype=int)
    specs: list[VirtualCameraSpec] = []
    for selected_index in sample_indices:
        image_id, qvec, tvec, camera_id, image_name = records[int(selected_index)]
        width, height, focal_x, focal_y = camera_map[camera_id]
        rotation = qvec_to_rotmat(qvec)
        camera_center = -rotation.T @ tvec
        forward_world = rotation.T @ np.array([0.0, 0.0, 1.0])
        up_world = -rotation.T @ np.array([0.0, 1.0, 0.0])
        target = camera_center + forward_world
        fovx = 2.0 * np.arctan(width / (2.0 * focal_x))
        fovy = 2.0 * np.arctan(height / (2.0 * focal_y))
        specs.append(
            VirtualCameraSpec(
                name=f"colmap_{image_id:06d}",
                position=camera_center.tolist(),
                target=target.tolist(),
                up=up_world.tolist(),
                fovx_radians=float(fovx),
                fovy_radians=float(fovy),
                width=width,
                height=height,
                znear=0.01,
                zfar=100.0,
                colmap_rotation=rotation.tolist(),
                colmap_translation=tvec.tolist(),
            )
        )
    return specs


def resize_camera_spec(camera: VirtualCameraSpec, width: int, height: int) -> VirtualCameraSpec:
    """Resize a COLMAP camera while preserving its FOV and extrinsic pose."""
    if width <= 0 or height <= 0:
        raise ValueError("Camera output width and height must be positive.")
    return VirtualCameraSpec(
        name=camera.name,
        position=camera.position,
        target=camera.target,
        up=camera.up,
        fovx_radians=camera.fovx_radians,
        fovy_radians=camera.fovy_radians,
        width=width,
        height=height,
        znear=camera.znear,
        zfar=camera.zfar,
        colmap_rotation=camera.colmap_rotation,
        colmap_translation=camera.colmap_translation,
    )
