from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class SegmentationConfig:
    input_ply: Path
    output_dir: Path
    input_date: str = ""
    input_time: str = ""
    colmap_sparse: Path | None = None
    sags_root: Path | None = None
    device: str = "cuda"
    image_width: int = 960
    image_height: int = 540
    fov_degrees: float = 55.0
    view_count: int = 12
    elevation_degrees: float = 8.0
    azimuth_span_degrees: float = 120.0
    camera_distance_scale: float = 1.8
    prompt: str = "person"
    box_threshold: float = 0.28
    text_threshold: float = 0.22
    sam_model_type: str = "vit_h"
    sam_checkpoint: Path | None = None
    groundingdino_config: Path | None = None
    groundingdino_checkpoint: Path | None = None
    min_mask_area_ratio: float = 0.001
    min_gaussian_opacity: float = 0.01
    min_visible_views: int = 1
    min_vote_ratio: float = 0.35
    positive_weight: float = 1.0
    negative_weight: float = 0.0
    mask_outside_policy: str = "ignore"
    depth_tolerance: float = 0.15
    depth_evidence_mode: str = "soft"
    depth_soft_scale: float = 0.35
    # "footprint" credits a Gaussian when its projected splat covers person-mask
    # pixels (depth-gated), not only when its center lands inside the mask. This is
    # what lets the large diffuse splats that actually paint low-texture limbs and
    # feet accumulate evidence. "center" is the legacy center-only behavior.
    mask_evidence_mode: str = "footprint"
    # Screen-space reach of the footprint sampling disc, in pixels. Rasterizer
    # radii are ~3x sigma_screen, so a 512px cap reaches mask pixels up to a few
    # hundred pixels away from a large splat's center — the diffuse splats that
    # paint legs/feet sit 100-300px away from the pixels they cover. A small cap
    # (e.g. 64) makes footprint evidence degenerate to center evidence for them.
    footprint_max_radius_px: float = 512.0
    seed_vote_ratio: float = 0.35
    seed_min_visible_views: int = 1
    spatial_expand_radius: float = 0.10
    spatial_expand_iterations: int = 2
    spatial_expand_min_neighbors: int = 2
    spatial_component_gap: float = 0.18
    instance_min_coverage: float = 0.08
    max_actors: int = 2
    min_actor_instances: int = 2
    actor_prompt_mode: str = "seed_transfer"
    actor_reference_view: str = "auto"
    actor_seed_count: int = 24
    actor_seed_min_coverage: float = 0.10
    actor_seed_min_distance: float = 0.08
    actor_prompt_min_points: int = 3
    actor_prompt_box_scale: float = 1.35
    actor_prompt_mask_threshold: float = 0.0
    actor_use_competing_negative_points: bool = True
    # How the per-actor SAM prompt mask is combined with the matched DINO+SAM
    # instance mask before voting. Point prompts alone systematically drop
    # low-texture regions (feet, dark limbs); "union" restores that recall while
    # the instance mask still keeps each actor's evidence box-local.
    # "intersect" = legacy conditional crop; "prompt_only" = never touch the mask.
    actor_vote_mask_combine: str = "union"
    actor_instance_match_min_score: float = 0.18
    actor_instance_match_box_weight: float = 0.20
    actor_exclusive_margin: float = 0.02
    actor_background_margin: float = 0.06
    final_retention_mode: str = "adaptive_actor"
    final_actor_seed_quantile: float = 0.62
    final_actor_seed_floor: float = 0.018
    final_actor_min_component_size: int = 24
    final_actor_component_radius: float = 0.16
    final_actor_expand_radius: float = 0.10
    final_actor_expand_iterations: int = 2
    final_actor_expand_min_neighbors: int = 1
    final_actor_seed_neighborhood_radius: float = 0.18
    final_actor_min_positive_views: int = 3
    final_actor_min_mean_coverage: float = 0.025
    actor_max_prompt_mask_area_ratio: float = 0.09
    actor_min_instance_match_score: float = 0.35
    actor_mask_vote_weight_floor: float = 0.20
    final_actor_limb_candidate_coverage: float = 0.006
    final_actor_limb_expand_radius: float = 0.10
    final_actor_limb_expand_iterations: int = 2
    final_actor_core_envelope_margin: float = 0.45
    final_fixed_min_positive_views: int = 2
    final_fixed_min_mean_coverage: float = 0.05
    center_region_ratio: float = 0.78
    max_people_per_view: int = 12
    min_visible_gaussians_per_view: int = 1000
    min_alpha_mean: float = 0.003
    max_mask_area_ratio: float = 0.85
    save_intermediates: bool = True
    enable_gaussian_decomposition: bool = False
    speed_profile: str = "balanced"
    dry_run: bool = False

    def to_dict(self) -> dict:
        values = asdict(self)
        return {key: str(value) if isinstance(value, Path) else value for key, value in values.items()}


@dataclass
class VirtualCameraSpec:
    name: str
    position: list[float]
    target: list[float]
    up: list[float]
    fovx_radians: float
    fovy_radians: float
    width: int
    height: int
    znear: float
    zfar: float
    colmap_rotation: list[list[float]] | None = None
    colmap_translation: list[float] | None = None


@dataclass
class Detection:
    box_xyxy: list[float]
    score: float
    label: str


@dataclass
class ViewResult:
    name: str
    visible_gaussians: int
    projected_gaussians: int
    depth_consistent_gaussians: int
    detected_people: int
    mask_area_ratio: float
    alpha_mean: float
    alpha_max: float
    voted_gaussians: int
    accepted_for_voting: bool
    rejection_reason: str | None = None


@dataclass
class RunReport:
    status: Literal["ok", "dry_run", "dependency_error", "no_people_detected"]
    input_ply: str
    output_dir: str
    source_gaussians: int
    elapsed_seconds: float = 0.0
    stage_seconds: dict[str, float] = field(default_factory=dict)
    retained_gaussians: int = 0
    retained_ratio: float = 0.0
    view_results: list[ViewResult] = field(default_factory=list)
    missing_requirements: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

