from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .ply_io import GaussianPly
from .types import SegmentationConfig, VirtualCameraSpec
from .virtual_cameras import look_at_world_to_camera


@dataclass
class RenderedView:
    rgb: np.ndarray
    depth: np.ndarray
    alpha: np.ndarray
    visibility_filter: np.ndarray
    radii: np.ndarray


def resolve_sags_import_root(sags_root: Path) -> Path:
    """Return the directory that must be on sys.path to import gaussiansplatting."""
    resolved = sags_root.resolve()
    if resolved.name == "gaussiansplatting" and (resolved / "__init__.py").is_file():
        return resolved.parent
    if (resolved / "gaussiansplatting" / "__init__.py").is_file():
        return resolved
    raise FileNotFoundError(
        "Expected --sags-root to be either the gaussiansplatting package directory "
        "or its parent directory; received: " + str(resolved)
    )


class SagsRenderer:
    """Thin adapter around the vendored SAGS 3DGS CUDA renderer."""

    def __init__(self, config: SegmentationConfig, sags_root: Path) -> None:
        self.config = config
        self.sags_root = sags_root.resolve()
        self.import_root = resolve_sags_import_root(self.sags_root)
        if str(self.import_root) not in sys.path:
            sys.path.insert(0, str(self.import_root))
        import torch
        from gaussiansplatting.gaussian_renderer import render
        from gaussiansplatting.scene.gaussian_model import GaussianModel

        self.torch = torch
        self.render_fn = render
        self.gaussian_model_cls = GaussianModel
        self.gaussians = None
        self.pipeline = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
        self.background = torch.zeros(3, dtype=torch.float32, device=config.device)

    @staticmethod
    def dependency_errors(config: SegmentationConfig, sags_root: Path) -> list[str]:
        errors: list[str] = []
        try:
            import torch
            if config.device.startswith("cuda") and not torch.cuda.is_available():
                errors.append("CUDA-enabled PyTorch with an accessible NVIDIA GPU")
        except ImportError:
            errors.append("PyTorch")
        try:
            resolve_sags_import_root(sags_root)
        except FileNotFoundError as error:
            errors.append(str(error))
        try:
            import diff_gaussian_rasterization  # noqa: F401
        except ImportError:
            errors.append("SAGS diff_gaussian_rasterization CUDA extension")
        return errors

    def load_ply(self, input_ply: Path) -> None:
        model = self.gaussian_model_cls(sh_degree=3)
        model.load_ply(str(input_ply))
        self.gaussians = model

    def _world_view_numpy(self, spec: VirtualCameraSpec) -> np.ndarray:
        """Return SAGS row-vector world-view matrix, using original COLMAP R/T when available."""
        if spec.colmap_rotation is not None and spec.colmap_translation is not None:
            rotation = np.asarray(spec.colmap_rotation, dtype=np.float32)
            translation = np.asarray(spec.colmap_translation, dtype=np.float32)
            world_to_camera = np.eye(4, dtype=np.float32)
            world_to_camera[:3, :3] = rotation
            world_to_camera[:3, 3] = translation
            return world_to_camera.T
        world_to_camera = look_at_world_to_camera(
            np.asarray(spec.position, dtype=np.float64),
            np.asarray(spec.target, dtype=np.float64),
            np.asarray(spec.up, dtype=np.float64),
        )
        return world_to_camera.astype(np.float32).T

    def _camera(self, spec: VirtualCameraSpec):
        """Build a camera using the exact row-vector convention used by SAGS."""
        torch = self.torch
        from gaussiansplatting.utils.graphics_utils import getProjectionMatrix

        world_view = torch.tensor(self._world_view_numpy(spec), dtype=torch.float32, device=self.config.device)
        projection_tensor = getProjectionMatrix(
            znear=spec.znear,
            zfar=spec.zfar,
            fovX=spec.fovx_radians,
            fovY=spec.fovy_radians,
        ).transpose(0, 1).to(self.config.device)
        full_projection = world_view.unsqueeze(0).bmm(projection_tensor.unsqueeze(0)).squeeze(0)
        camera_center = torch.inverse(world_view)[3, :3]
        return SimpleNamespace(
            image_width=spec.width,
            image_height=spec.height,
            FoVx=spec.fovx_radians,
            FoVy=spec.fovy_radians,
            znear=spec.znear,
            zfar=spec.zfar,
            world_view_transform=world_view,
            projection_matrix=projection_tensor,
            full_proj_transform=full_projection,
            camera_center=camera_center,
        )

    def _camera_numpy_matrices(self, spec: VirtualCameraSpec) -> tuple[np.ndarray, np.ndarray]:
        """Return the same row-vector world-view/projection matrices used by the rasterizer."""
        from gaussiansplatting.utils.graphics_utils import getProjectionMatrix

        world_view = self._world_view_numpy(spec)
        projection = getProjectionMatrix(
            znear=spec.znear,
            zfar=spec.zfar,
            fovX=spec.fovx_radians,
            fovY=spec.fovy_radians,
        ).cpu().numpy().astype(np.float32).T
        return world_view, world_view @ projection

    def render(self, spec: VirtualCameraSpec) -> RenderedView:
        if self.gaussians is None:
            raise RuntimeError("Call load_ply() before rendering.")
        with self.torch.no_grad():
            package = self.render_fn(self._camera(spec), self.gaussians, self.pipeline, self.background)
        rgb = package["render"].permute(1, 2, 0).detach().cpu().numpy()
        depth = package["depth"].squeeze().detach().cpu().numpy()
        alpha = package["alpha"].squeeze().detach().cpu().numpy()
        visible = package["visibility_filter"].detach().cpu().numpy().astype(bool)
        radii = package["radii"].detach().cpu().numpy().astype(np.float32)
        return RenderedView(
            rgb=np.clip(rgb * 255.0, 0, 255).astype(np.uint8),
            depth=depth.astype(np.float32),
            alpha=alpha.astype(np.float32),
            visibility_filter=visible,
            radii=radii,
        )

    def project_gaussian_indices(self, spec: VirtualCameraSpec, gaussian_indices: np.ndarray) -> np.ndarray:
        """Project selected 3D Gaussian centers into one camera and return in-frame pixels.

        The result is intentionally independent of current rasterizer visibility: prompt
        seeds should remain usable when an actor limb is partly occluded in a new view.
        """
        if self.gaussians is None:
            raise RuntimeError("Call load_ply() before projection.")
        selected = np.asarray(gaussian_indices, dtype=np.int64)
        if len(selected) == 0:
            return np.empty((0, 2), dtype=np.int32)
        xyz = self.gaussians.get_xyz.detach().cpu().numpy()[selected]
        world_view, world_view_projection = self._camera_numpy_matrices(spec)
        homogeneous = np.concatenate([xyz, np.ones((len(xyz), 1), dtype=np.float32)], axis=1)
        view_points = homogeneous @ world_view
        clip_points = homogeneous @ world_view_projection
        clip_w = clip_points[:, 3]
        valid_w = clip_w > 1e-6
        ndc = np.divide(clip_points[:, :3], clip_w[:, None], out=np.zeros_like(clip_points[:, :3]), where=valid_w[:, None])
        pixels = np.column_stack([(ndc[:, 0] + 1.0) * 0.5 * spec.width, (1.0 - ndc[:, 1]) * 0.5 * spec.height])
        # Round BEFORE the in-frame test (same as project_visible_gaussians): filtering on
        # the float value first lets e.g. y=539.6 pass "< height" and then round to 540,
        # which is out of bounds for a 540-row mask (IndexError downstream).
        pixel_ids = np.rint(pixels).astype(np.int32)
        in_frame = valid_w & (view_points[:, 2] > 0) & (ndc[:, 2] >= 0.0) & (ndc[:, 2] <= 1.0) & (pixel_ids[:, 0] >= 0) & (pixel_ids[:, 0] < spec.width) & (pixel_ids[:, 1] >= 0) & (pixel_ids[:, 1] < spec.height)
        return pixel_ids[in_frame]


    def project_visible_gaussians(
        self,
        spec: VirtualCameraSpec,
        visibility_filter: np.ndarray,
        radii: np.ndarray | None = None,
        center_margin_px: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project centers with the same row-vector matrix convention used by SAGS rasterization.

        With ``center_margin_px`` > 0, centers up to that many pixels outside the
        frame are also returned (pixels may be negative or beyond the bounds), so
        splat footprints that reach into the view can be evaluated even though the
        center itself projects off-screen.
        """
        if self.gaussians is None:
            raise RuntimeError("Call load_ply() before projection.")
        xyz = self.gaussians.get_xyz.detach().cpu().numpy()
        visible_indices = np.flatnonzero(visibility_filter)
        if len(visible_indices) == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty((0, 2), dtype=np.int32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.float32),
            )
        points = xyz[visible_indices]
        world_view, world_view_projection = self._camera_numpy_matrices(spec)
        homogeneous = np.concatenate([points, np.ones((len(points), 1), dtype=np.float32)], axis=1)
        view_points = homogeneous @ world_view
        clip_points = homogeneous @ world_view_projection
        clip_w = clip_points[:, 3]
        valid_w = clip_w > 1e-6
        ndc = np.divide(clip_points[:, :3], clip_w[:, None], out=np.zeros_like(clip_points[:, :3]), where=valid_w[:, None])
        pixels_x = (ndc[:, 0] + 1.0) * 0.5 * spec.width
        pixels_y = (1.0 - ndc[:, 1]) * 0.5 * spec.height
        pixels = np.column_stack([np.rint(pixels_x), np.rint(pixels_y)]).astype(np.int32)
        depths = view_points[:, 2]
        margin = float(center_margin_px)
        in_frame = (
            valid_w
            & (ndc[:, 2] >= 0.0)
            & (ndc[:, 2] <= 1.0)
            & (pixels[:, 0] >= -margin)
            & (pixels[:, 0] < spec.width + margin)
            & (pixels[:, 1] >= -margin)
            & (pixels[:, 1] < spec.height + margin)
        )
        if radii is None:
            projected_radii = np.ones(len(visible_indices), dtype=np.float32)
        else:
            projected_radii = np.asarray(radii[visible_indices], dtype=np.float32)
        return visible_indices[in_frame], pixels[in_frame], depths[in_frame], projected_radii[in_frame]


def depth_consistent(projected_depth: np.ndarray, rendered_depth: np.ndarray, pixels: np.ndarray, tolerance: float) -> np.ndarray:
    sampled_depth = rendered_depth[pixels[:, 1], pixels[:, 0]]
    relative_error = np.abs(projected_depth - sampled_depth) / np.maximum(np.abs(sampled_depth), 1e-4)
    return np.isfinite(sampled_depth) & (sampled_depth > 0) & (relative_error <= tolerance)


def _footprint_unit_offsets() -> np.ndarray:
    """33 unit offsets: the center plus rings at 0.33 / 0.66 / 1.0 of the sampling
    radius (8 + 8 + 16 directions). The outermost ring must be able to reach mask
    pixels that lie far from a large splat's center — that is the entire point of
    footprint evidence, so the ring count scales with the radius cap."""
    angles8 = np.arange(8, dtype=np.float32) * (np.pi / 4.0)
    angles16 = np.arange(16, dtype=np.float32) * (np.pi / 8.0)
    ring8 = np.stack([np.cos(angles8), np.sin(angles8)], axis=1).astype(np.float32)
    ring16 = np.stack([np.cos(angles16), np.sin(angles16)], axis=1).astype(np.float32)
    return np.concatenate([
        np.zeros((1, 2), np.float32),
        0.33 * ring8,
        0.66 * ring8,
        ring16,
    ], axis=0)


_FOOTPRINT_UNIT_OFFSETS = _footprint_unit_offsets()


def _footprint_coverage(
    person_mask: np.ndarray,
    rendered_depth: np.ndarray,
    pixels: np.ndarray,
    projected_depth: np.ndarray,
    radii: np.ndarray,
    depth_tolerance: float,
    depth_evidence_mode: str,
    depth_soft_scale: float,
    radius_scale: float,
    footprint_max_radius_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Depth-gated person evidence from each Gaussian's projected splat footprint.

    A Gaussian receives evidence whenever its splat covers person-mask pixels whose
    rendered depth agrees with the Gaussian's own depth — even when the Gaussian's
    center projects elsewhere (off the mask, or off-screen entirely). This is what
    lets the large diffuse splats that actually paint low-texture limbs and feet
    accumulate votes. The sampling radius spans ``radii * radius_scale`` (about 2x
    the screen-space sigma, since the rasterizer reports radii ~ 3 sigma), capped at
    ``footprint_max_radius_px``; sample weights follow the splat's radial alpha
    falloff, so distant samples contribute proportionally less and enormous
    background splats gain nothing beyond what their footprint justifies.
    """
    count = len(pixels)
    if count == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=bool)
    height, width = person_mask.shape
    sigma = np.maximum(radii.astype(np.float32) * radius_scale, 1e-3)
    r_eff = np.clip(radii.astype(np.float32) * radius_scale, 1.0, max(footprint_max_radius_px, 1.0))
    offsets = _FOOTPRINT_UNIT_OFFSETS
    ring_fraction = np.linalg.norm(offsets, axis=1).astype(np.float32)
    sample_xy = pixels[:, None, :].astype(np.float32) + r_eff[:, None, None] * offsets[None, :, :]
    sxy = np.rint(sample_xy).astype(np.int32)
    in_bounds = (sxy[..., 0] >= 0) & (sxy[..., 0] < width) & (sxy[..., 1] >= 0) & (sxy[..., 1] < height)
    sx = np.clip(sxy[..., 0], 0, width - 1)
    sy = np.clip(sxy[..., 1], 0, height - 1)
    sample_depth = rendered_depth[sy, sx]
    valid_depth = np.isfinite(sample_depth) & (sample_depth > 0) & in_bounds
    relative_error = np.abs(sample_depth - projected_depth[:, None]) / np.maximum(np.abs(sample_depth), 1e-4)
    if depth_evidence_mode == "strict":
        depth_weight = (valid_depth & (relative_error <= depth_tolerance)).astype(np.float32)
        support = depth_weight.any(axis=1)
    elif depth_evidence_mode == "none":
        depth_weight = valid_depth.astype(np.float32)
        support = valid_depth.any(axis=1)
    else:
        scale = max(depth_soft_scale, depth_tolerance, 1e-4)
        depth_weight = np.exp(-0.5 * (relative_error / scale) ** 2).astype(np.float32) * valid_depth
        depth_weight = np.where(valid_depth, np.maximum(depth_weight, 0.12), 0.0).astype(np.float32)
        support = valid_depth.any(axis=1)
    mask_samples = person_mask[sy, sx].astype(np.float32)
    radial_weight = np.exp(-0.5 * (ring_fraction[None, :] * r_eff[:, None] / sigma[:, None]) ** 2).astype(np.float32)
    radial_weight = radial_weight * valid_depth
    weight_sum = radial_weight.sum(axis=1)
    coverage = (radial_weight * mask_samples * depth_weight).sum(axis=1) / np.maximum(weight_sum, 1e-6)
    coverage = np.where(weight_sum > 0, coverage, 0.0).astype(np.float32)
    return coverage, support


def gaussian_mask_coverage(
    person_mask: np.ndarray,
    rendered_depth: np.ndarray,
    pixels: np.ndarray,
    projected_depth: np.ndarray,
    radii: np.ndarray,
    depth_tolerance: float,
    depth_evidence_mode: str = "soft",
    depth_soft_scale: float = 0.35,
    radius_scale: float = 0.65,
    mode: str = "center",
    footprint_max_radius_px: float = 512.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return continuous person evidence and visibility support from a Gaussian footprint.

    ``mode="center"`` (legacy) samples a small window around each projected Gaussian
    center. ``mode="footprint"`` instead samples the whole clipped splat footprint,
    crediting Gaussians whose splats cover person-mask pixels with depth agreement
    even when their centers project off the mask or off-screen.

    In ``soft`` mode, rasterizer-visible Gaussians receive mask evidence weighted by a
    continuous depth agreement instead of being discarded by a strict binary depth gate.
    This retains partially occluded and boundary Gaussians such as feet and kneeling limbs.
    """
    if depth_evidence_mode not in {"soft", "strict", "none"}:
        raise ValueError("depth_evidence_mode must be 'soft', 'strict', or 'none'.")
    if mode not in {"center", "footprint"}:
        raise ValueError("mode must be 'center' or 'footprint'.")
    if mode == "footprint":
        return _footprint_coverage(
            person_mask,
            rendered_depth,
            pixels,
            projected_depth,
            radii,
            depth_tolerance,
            depth_evidence_mode,
            depth_soft_scale,
            radius_scale,
            footprint_max_radius_px,
        )
    count = len(pixels)
    if count == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=bool)
    height, width = person_mask.shape
    offsets = np.asarray(
        [
            (0.0, 0.0),
            (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0),
            (-0.707, -0.707), (-0.707, 0.707), (0.707, -0.707), (0.707, 0.707),
        ],
        dtype=np.float32,
    )
    effective_radius = np.clip(radii * radius_scale, 1.0, 18.0).astype(np.float32)
    sample_xy = pixels[:, None, :].astype(np.float32) + effective_radius[:, None, None] * offsets[None, :, :]
    sample_xy = np.rint(sample_xy).astype(np.int32)
    sample_xy[..., 0] = np.clip(sample_xy[..., 0], 0, width - 1)
    sample_xy[..., 1] = np.clip(sample_xy[..., 1], 0, height - 1)
    sample_depth = rendered_depth[sample_xy[..., 1], sample_xy[..., 0]]
    valid_depth = np.isfinite(sample_depth) & (sample_depth > 0)
    relative_error = np.abs(sample_depth - projected_depth[:, None]) / np.maximum(np.abs(sample_depth), 1e-4)
    if depth_evidence_mode == "strict":
        depth_weight = valid_depth & (relative_error <= depth_tolerance)
        support = depth_weight.any(axis=1)
        depth_weight = depth_weight.astype(np.float32)
    elif depth_evidence_mode == "none":
        depth_weight = valid_depth.astype(np.float32)
        support = valid_depth.any(axis=1)
    else:
        scale = max(depth_soft_scale, depth_tolerance, 1e-4)
        depth_weight = np.exp(-0.5 * (relative_error / scale) ** 2).astype(np.float32) * valid_depth.astype(np.float32)
        # Projection/rasterizer visibility already rejects out-of-frustum Gaussians.
        # Keep a small floor for valid samples so partial occlusion does not erase limbs.
        depth_weight = np.where(valid_depth, np.maximum(depth_weight, 0.12), 0.0).astype(np.float32)
        support = valid_depth.any(axis=1)
    person_samples = person_mask[sample_xy[..., 1], sample_xy[..., 0]].astype(np.float32)
    coverage = (person_samples * depth_weight).mean(axis=1).astype(np.float32)
    return coverage, support
