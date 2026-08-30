from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .colmap_cameras import load_colmap_cameras, resize_camera_spec
from .ply_io import GaussianPly, write_json
from .renderer import SagsRenderer, gaussian_mask_coverage
from .instance_voting import actor_confidences, build_actor_tracks, build_instance_evidence, select_primary_instances
from .semantic_models import check_semantic_dependencies, detect_people, load_semantic_models, save_mask_overlay, save_prompt_overlay, segment_people_instances, segment_with_point_prompts
from .types import RunReport, SegmentationConfig, ViewResult
from .virtual_cameras import generate_virtual_cameras
from .voting import VoteAccumulator, expand_from_human_seeds
from .seed_transfer import ActorSeedSet, actor_seed_envelope_mask, adaptive_actor_seed_mask, choose_actor_instance_mask, choose_reference_instances, filter_small_components, make_actor_exclusive_scores, make_prompt_box, retain_connected_actor_shell, retain_near_actor_seeds, select_spatial_seeds


def _default_project_paths() -> dict[str, Path]:
    root = Path(__file__).resolve().parents[1]
    dependencies = root / "SAGS-main" / "SAGS-main" / "gaussiansplatting" / "dependencies"
    return {
        "sags_root": root / "SAGS-main" / "SAGS-main" / "gaussiansplatting",
        "colmap_sparse": root / "sparse",
        "sam_checkpoint": dependencies / "checkpoints" / "sam_vit_h_4b8939.pth",
        "groundingdino_checkpoint": dependencies / "checkpoints" / "groundingdino_swint_ogc.pth",
        "groundingdino_config": dependencies / "GroundingDINO" / "groundingdino" / "config" / "GroundingDINO_SwinT_OGC.py",
    }


# Real PLY names always follow {MMDD}-{HHMMSS}, e.g. 0805-140403.ply.
_PLY_NAME_RE = re.compile(r"^(\d{4})-(\d{6})$")


def parse_input_ply_meta(input_ply: Path) -> tuple[str, str, str]:
    """Return (date, time, stem) parsed from a {MMDD}-{HHMMSS} PLY name.
    Falls back to ("", "", stem) when the name does not match the convention."""
    stem = input_ply.stem
    match = _PLY_NAME_RE.match(stem)
    if match:
        return match.group(1), match.group(2), stem
    return "", "", stem


def derive_output_dir(input_ply: Path, root: Path) -> Path:
    """Default output directory: <repo>/result/<date>/<stem> for {MMDD}-{HHMMSS}
    names (a per-frame run dir, so different frames of the same date never
    overwrite each other), otherwise <repo>/result/<stem>."""
    date, _, stem = parse_input_ply_meta(input_ply)
    if date:
        return root / "result" / date / stem
    return root / "result" / stem


# Regenerable artifacts of a run: removed by _clean_stale_outputs so a rerun
# into the same directory never leaves stale files behind (e.g. actor_01_*
# leftovers when the rerun detects a single actor, or overlays of views that
# are no longer sampled). The final *-sags.ply and *_timing.json history are
# always kept. Deletion is whitelist-based on purpose: an accidentally reused
# --output-dir can never wipe unrelated files.
_REGENERABLE_FILES = {
    "report.json", "run_config.json", "runtime.json", "virtual_cameras.json",
    "actor_seeds.json", "gaussian_votes.csv", "confidence_summary.json",
    "human_only.ply", "human_only_clean.ply", "human_only_adaptive.ply",
    "human_only_fixed.ply", "human_confidence.ply",
}


def _clean_stale_outputs(output_dir: Path) -> None:
    """Remove regenerable artifacts from a previous run into output_dir."""
    if not output_dir.is_dir():
        return
    for entry in output_dir.iterdir():
        if entry.is_dir():
            if entry.name == "views":
                shutil.rmtree(entry, ignore_errors=True)
            continue
        name = entry.name
        if name in _REGENERABLE_FILES or (name.startswith("actor_") and name.endswith(".ply")):
            entry.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    defaults = _default_project_paths()
    parser = argparse.ArgumentParser(
        description="Extract stage performers from a 3DGS PLY using SAGS, GroundingDINO, and SAM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input_ply", type=Path, help="Input 3DGS PLY.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory. Default: <repo>/result/<MMDD> derived from the input PLY name.")
    parser.add_argument("--view-count", type=int, default=12, help="Uniformly sampled real COLMAP views. Use 12 as the default (fast) or 24 for final quality.")
    parser.add_argument("--max-actors", type=int, default=4, help="Maximum number of central performers to preserve.")
    parser.add_argument("--actor-reference-view", default="colmap_000001", help="Reference COLMAP view used to anchor actors; use auto only if this view is unsuitable.")
    parser.add_argument("--speed", choices=("quality", "balanced", "fast"), default="balanced", help="balanced keeps current quality; fast renders fewer/smaller views; quality uses full resolution.")
    parser.add_argument("--completeness", type=float, default=1.0, metavar="0..1", help="Human recall strength in [0,1]. Higher retains more limbs and nearby points; 0.5 is balanced.")
    parser.add_argument("--background-cleanup", type=float, default=0.9, metavar="0..1", help="Far-background cleanup strength in [0,1]. Higher removes more distant background; 0.5 is balanced.")
    parser.add_argument("--limb-expansion", type=float, default=1.0, metavar="0..1", help="Low-confidence limb completion strength in [0,1]. Higher recovers more legs, feet, and clothing; 0.5 is balanced.")
    parser.add_argument("--dry-run", action="store_true", help="Validate paths and dependencies without GPU inference.")
    parser.add_argument("--advanced", action="store_true", help="Show and enable expert path/model/threshold controls.")

    advanced = parser.add_argument_group("advanced options (normally unnecessary)")
    advanced.add_argument("--sags-root", type=Path, default=defaults["sags_root"], help=argparse.SUPPRESS)
    advanced.add_argument("--colmap-sparse", type=Path, default=defaults["colmap_sparse"], help=argparse.SUPPRESS)
    advanced.add_argument("--sam-checkpoint", type=Path, default=defaults["sam_checkpoint"], help=argparse.SUPPRESS)
    advanced.add_argument("--groundingdino-config", type=Path, default=defaults["groundingdino_config"], help=argparse.SUPPRESS)
    advanced.add_argument("--groundingdino-checkpoint", type=Path, default=defaults["groundingdino_checkpoint"], help=argparse.SUPPRESS)
    advanced.add_argument("--device", default="cuda", help=argparse.SUPPRESS)
    advanced.add_argument("--image-width", type=int, default=960, help=argparse.SUPPRESS)
    advanced.add_argument("--image-height", type=int, default=540, help=argparse.SUPPRESS)
    advanced.add_argument("--box-threshold", type=float, default=0.28, help=argparse.SUPPRESS)
    advanced.add_argument("--text-threshold", type=float, default=0.22, help=argparse.SUPPRESS)
    advanced.add_argument("--actor-seed-count", type=int, default=40, help=argparse.SUPPRESS)
    advanced.add_argument("--final-actor-min-positive-views", type=int, default=3, help=argparse.SUPPRESS)
    advanced.add_argument("--final-actor-core-envelope-margin", type=float, default=0.45, help=argparse.SUPPRESS)
    advanced.add_argument("--mask-evidence-mode", choices=("footprint", "center"), default="footprint", help=argparse.SUPPRESS)
    advanced.add_argument("--footprint-max-radius-px", type=float, default=512.0, help=argparse.SUPPRESS)
    advanced.add_argument("--actor-vote-mask-combine", choices=("union", "intersect", "prompt_only"), default="union", help=argparse.SUPPRESS)
    advanced.add_argument("--save-intermediates", action=argparse.BooleanOptionalAction, default=True, help=argparse.SUPPRESS)
    return parser


def config_from_args(args: argparse.Namespace) -> SegmentationConfig:
    profile = {
        "quality": {"image_width": 960, "image_height": 540, "view_count": max(args.view_count, 24)},
        "balanced": {"image_width": 960, "image_height": 540, "view_count": args.view_count},
        "fast": {"image_width": 768, "image_height": 432, "view_count": min(args.view_count, 12)},
    }[args.speed]
    for name, value in (("--completeness", args.completeness), ("--background-cleanup", args.background_cleanup), ("--limb-expansion", args.limb_expansion)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0.0 and 1.0, got {value}.")
    # 0 is conservative and 1 is recall-oriented. 0.5 exactly matches the
    # previously verified balanced configuration.
    completeness_value = args.completeness
    completeness = {
        "min_positive_views": int(round(4.0 - 2.0 * completeness_value)),
        "min_mean_coverage": 0.040 - 0.040 * completeness_value,
        "seed_quantile": 0.66 - 0.12 * completeness_value,
    }
    cleanup = 0.55 - 0.20 * args.background_cleanup
    limb_value = args.limb_expansion
    limb = {
        "candidate": 0.008 - 0.008 * limb_value,
        "radius": 0.04 + 0.12 * limb_value,
        "iterations": int(round(3.0 * limb_value)),
    }
    input_date, input_time, _ = parse_input_ply_meta(args.input_ply)
    return SegmentationConfig(
        input_ply=args.input_ply,
        output_dir=args.output_dir,
        input_date=input_date,
        input_time=input_time,
        colmap_sparse=args.colmap_sparse,
        sags_root=args.sags_root if hasattr(args, "sags_root") else _default_project_paths()["sags_root"],
        device=getattr(args, "device", "cuda"),
        view_count=profile["view_count"],
        image_width=profile["image_width"],
        image_height=profile["image_height"],
        sam_checkpoint=args.sam_checkpoint,
        groundingdino_config=args.groundingdino_config,
        groundingdino_checkpoint=args.groundingdino_checkpoint,
        box_threshold=getattr(args, "box_threshold", 0.28),
        text_threshold=getattr(args, "text_threshold", 0.22),
        max_actors=args.max_actors,
        actor_reference_view=args.actor_reference_view,
        actor_seed_count=getattr(args, "actor_seed_count", 40),
        final_actor_seed_quantile=completeness["seed_quantile"],
        final_actor_min_positive_views=getattr(args, "final_actor_min_positive_views", completeness["min_positive_views"]),
        final_actor_min_mean_coverage=completeness["min_mean_coverage"],
        final_actor_limb_candidate_coverage=limb["candidate"],
        final_actor_limb_expand_radius=limb["radius"],
        final_actor_limb_expand_iterations=limb["iterations"],
        final_actor_core_envelope_margin=getattr(args, "final_actor_core_envelope_margin", cleanup),
        mask_evidence_mode=getattr(args, "mask_evidence_mode", "footprint"),
        footprint_max_radius_px=max(float(getattr(args, "footprint_max_radius_px", 512.0)), 1.0),
        actor_vote_mask_combine=getattr(args, "actor_vote_mask_combine", "union"),
        save_intermediates=getattr(args, "save_intermediates", True),
        speed_profile=args.speed,
        dry_run=args.dry_run,
    )


def dependency_report(config: SegmentationConfig, sags_root: Path) -> list[str]:
    return list(dict.fromkeys(SagsRenderer.dependency_errors(config, sags_root) + check_semantic_dependencies(config)))


def save_votes_csv(path: Path, votes: VoteAccumulator, confidence: np.ndarray, retained: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gaussian_index", "visible_views", "positive_votes", "negative_votes", "positive_coverage", "retained"])
        for index in range(len(retained)):
            writer.writerow([index, int(votes.visible[index]), float(votes.positive[index]), float(votes.negative[index]), float(confidence[index]), int(retained[index])])



def _write_timing_files(config: SegmentationConfig, report: RunReport, started_wall: datetime) -> None:
    """Mirror LiteGS timing.json convention: write runtime.json (latest) and a
    per-run <HHMMSS>_timing.json so every run leaves a timing record."""
    run_id = started_wall.strftime("%H%M%S")
    payload = {
        "run_id": run_id,
        "input_ply": Path(report.input_ply).name,
        "input_date": config.input_date,
        "input_time": config.input_time,
        "status": report.status,
        "source_gaussians": report.source_gaussians,
        "retained_gaussians": report.retained_gaussians,
        "retained_ratio": report.retained_ratio,
        "stage_seconds": report.stage_seconds,
        "total_seconds": round(report.elapsed_seconds, 3),
        "started_at": started_wall.isoformat(timespec="seconds"),
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    write_json(config.output_dir / "runtime.json", payload)
    write_json(config.output_dir / f"{run_id}_timing.json", payload)

def run(config: SegmentationConfig, sags_root: Path | None = None) -> RunReport:
    started_at = time.perf_counter()
    started_wall = datetime.now().astimezone()
    stage_seconds: dict[str, float] = {}
    sags_root = sags_root or config.sags_root
    _clean_stale_outputs(config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = config.output_dir / "views"
    audit_dir.mkdir(exist_ok=True)
    phase_started = time.perf_counter()
    ply = GaussianPly.read(config.input_ply)
    valid_mask = ply.valid_mask(config.min_gaussian_opacity)
    stage_seconds["load_input"] = time.perf_counter() - phase_started
    camera_source = "virtual"
    if config.colmap_sparse is not None:
        cameras = [resize_camera_spec(camera, config.image_width, config.image_height) for camera in load_colmap_cameras(config.colmap_sparse, config.view_count)]
        camera_source = "colmap"
    else:
        cameras = generate_virtual_cameras(ply.xyz[valid_mask], config)
    write_json(config.output_dir / "run_config.json", config.to_dict())
    write_json(config.output_dir / "virtual_cameras.json", {"source": camera_source, "cameras": [camera.__dict__ for camera in cameras]})
    phase_started = time.perf_counter()
    missing = dependency_report(config, sags_root)
    stage_seconds["dependency_check"] = time.perf_counter() - phase_started
    report = RunReport(
        status="dry_run" if config.dry_run else "ok",
        input_ply=str(config.input_ply.resolve()),
        output_dir=str(config.output_dir.resolve()),
        source_gaussians=ply.count,
        missing_requirements=missing,
        notes=["COLMAP reconstruction cameras are used for rendering." if camera_source == "colmap" else "Virtual cameras are generated from scene bounds."],
    )
    if config.dry_run:
        report.notes.append("Dry-run completed without rendering or semantic inference.")
        report.elapsed_seconds = time.perf_counter() - started_at
        report.stage_seconds = stage_seconds
        _write_timing_files(config, report, started_wall)
        write_json(config.output_dir / "report.json", report.to_dict())
        return report
    if missing:
        report.status = "dependency_error"
        report.notes.append("No rendering or semantic inference ran. Install all requirements in report.json.")
        report.elapsed_seconds = time.perf_counter() - started_at
        report.stage_seconds = stage_seconds
        _write_timing_files(config, report, started_wall)
        write_json(config.output_dir / "report.json", report.to_dict())
        return report

    phase_started = time.perf_counter()
    renderer = SagsRenderer(config, sags_root)
    renderer.load_ply(config.input_ply)
    semantic_models = load_semantic_models(config)
    stage_seconds["load_models"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    cached_views: list[dict] = []
    instance_candidates: list[dict] = []
    for view_index, camera in enumerate(cameras):
        rendered = renderer.render(camera)
        detections = detect_people(rendered.rgb, semantic_models, config)
        masks = segment_people_instances(rendered.rgb, detections, semantic_models, config)
        indices, pixels, point_depths, radii = renderer.project_visible_gaussians(camera, rendered.visibility_filter, rendered.radii)
        # Splat-footprint voting needs every Gaussian whose splat reaches into the
        # view, including centers that project off-screen; seed selection keeps the
        # strict center-in-frame projection.
        vote_margin = config.footprint_max_radius_px if config.mask_evidence_mode == "footprint" else 0.0
        vote_indices, vote_pixels, vote_depths, vote_radii = renderer.project_visible_gaussians(camera, rendered.visibility_filter, rendered.radii, center_margin_px=vote_margin)
        person_mask = np.any(np.stack(masks, axis=0), axis=0) if masks else np.zeros(rendered.rgb.shape[:2], dtype=bool)
        mask_ratio = float(person_mask.mean())
        alpha_mean = float(rendered.alpha.mean())
        rejection = None
        if int(rendered.visibility_filter.sum()) < config.min_visible_gaussians_per_view:
            rejection = "too_few_visible_gaussians"
        elif alpha_mean < config.min_alpha_mean:
            rejection = "alpha_too_low"
        elif mask_ratio > config.max_mask_area_ratio:
            rejection = "person_mask_covers_too_much_of_view"
        elif not detections:
            rejection = "no_person_detection"
        cached = {"camera": camera, "rendered": rendered, "detections": detections, "masks": masks, "indices": indices, "pixels": pixels, "depths": point_depths, "radii": radii, "vote_indices": vote_indices, "vote_pixels": vote_pixels, "vote_depths": vote_depths, "vote_radii": vote_radii, "accepted": rejection is None, "rejection": rejection}
        cached_views.append(cached)
        for detection_index, (detection, mask) in enumerate(zip(detections, masks)):
            coverage, support = gaussian_mask_coverage(mask, rendered.depth, pixels, point_depths, radii, config.depth_tolerance, config.depth_evidence_mode, config.depth_soft_scale)
            instance_candidates.append({"view_index": view_index, "camera": camera, "detection_index": detection_index, "detection": detection, "mask": mask, "indices": indices, "coverage": coverage, "support": support, "box": detection.box_xyxy})
            if config.save_intermediates:
                np.save(audit_dir / f"{camera.name}_instance_{detection_index:02d}_mask.npy", mask)
        report.view_results.append(ViewResult(name=camera.name, visible_gaussians=int(rendered.visibility_filter.sum()), projected_gaussians=int(len(indices)), depth_consistent_gaussians=int(len(indices)), detected_people=len(detections), mask_area_ratio=mask_ratio, alpha_mean=alpha_mean, alpha_max=float(rendered.alpha.max()), voted_gaussians=0, accepted_for_voting=rejection is None, rejection_reason=rejection))
        if config.save_intermediates:
            cv2.imwrite(str(audit_dir / f"{camera.name}_rgb.png"), cv2.cvtColor(rendered.rgb, cv2.COLOR_RGB2BGR))
            np.save(audit_dir / f"{camera.name}_depth.npy", rendered.depth)
            np.save(audit_dir / f"{camera.name}_alpha.npy", rendered.alpha)
            np.save(audit_dir / f"{camera.name}_person_mask.npy", person_mask)
            save_mask_overlay(audit_dir / f"{camera.name}_overlay.png", rendered.rgb, person_mask, detections)
            write_json(audit_dir / f"{camera.name}_detections.json", {"detections": [item.__dict__ for item in detections]})

    stage_seconds["render_detect_initial_masks"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    references = choose_reference_instances(instance_candidates, config.max_actors, config.actor_reference_view)
    if not references:
        report.status = "no_people_detected"
        report.notes.append("No valid DINO+SAM person instance was available to anchor an actor.")
        report.elapsed_seconds = time.perf_counter() - started_at
        report.stage_seconds = stage_seconds
        _write_timing_files(config, report, started_wall)
        write_json(config.output_dir / "report.json", report.to_dict())
        return report
    actor_seeds: list[ActorSeedSet] = []
    for actor_index, reference in enumerate(references):
        seed_indices = select_spatial_seeds(reference["indices"], reference["coverage"], ply.xyz, config.actor_seed_min_coverage, config.actor_seed_count, config.actor_seed_min_distance)
        if len(seed_indices) < config.actor_prompt_min_points:
            continue
        actor_seeds.append(ActorSeedSet(actor_index=actor_index, reference_view=reference["camera"].name, reference_detection_index=reference["detection_index"], reference_box=reference["box"], gaussian_indices=seed_indices))
    if not actor_seeds:
        report.status = "no_people_detected"
        report.notes.append("Reference person masks did not map to enough stable 3D Gaussian seeds.")
        report.elapsed_seconds = time.perf_counter() - started_at
        report.stage_seconds = stage_seconds
        _write_timing_files(config, report, started_wall)
        write_json(config.output_dir / "report.json", report.to_dict())
        return report
    write_json(config.output_dir / "actor_seeds.json", {"mode": config.actor_prompt_mode, "actors": [seed.to_dict(ply.xyz) for seed in actor_seeds]})

    stage_seconds["select_actor_seeds"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    actor_votes = [VoteAccumulator.create(ply.count) for _ in actor_seeds]
    actor_audit: list[dict] = []
    colors = [(255, 64, 64), (64, 220, 255), (255, 190, 64), (190, 64, 255)]
    for cached in cached_views:
        camera = cached["camera"]
        rendered = cached["rendered"]
        indices, pixels, point_depths, radii = cached["indices"], cached["pixels"], cached["depths"], cached["radii"]
        vote_indices, vote_pixels, vote_depths, vote_radii = cached["vote_indices"], cached["vote_pixels"], cached["vote_depths"], cached["vote_radii"]
        projected_seeds = [renderer.project_gaussian_indices(camera, actor.gaussian_indices) for actor in actor_seeds]
        for actor_position, (actor, votes, seed_pixels) in enumerate(zip(actor_seeds, actor_votes, projected_seeds)):
            if len(seed_pixels) < config.actor_prompt_min_points:
                actor_audit.append({"actor": actor.actor_index, "view": camera.name, "prompt_points": int(len(seed_pixels)), "accepted": False, "reason": "too_few_visible_seed_points"})
                continue
            negative_points = np.concatenate([points for index, points in enumerate(projected_seeds) if index != actor_position and len(points)], axis=0) if config.actor_use_competing_negative_points and any(len(points) for index, points in enumerate(projected_seeds) if index != actor_position) else np.empty((0, 2), dtype=np.int32)
            matched_mask, matched_detection, match_score = choose_actor_instance_mask(cached["masks"], cached["detections"], seed_pixels, actor.reference_box, config.image_width, config.image_height, config.actor_instance_match_min_score, config.actor_instance_match_box_weight)
            prompt_box = cached["detections"][matched_detection].box_xyxy if matched_detection is not None else make_prompt_box(actor.reference_box, config.image_width, config.image_height, config.actor_prompt_box_scale)
            prompt_mask = segment_with_point_prompts(rendered.rgb, seed_pixels, semantic_models, config, prompt_box, negative_points)
            vote_mask = prompt_mask
            if matched_mask is not None:
                # DINO/SAM instance matching is a disambiguation prior, not a hard crop:
                # hard intersection removed kneeling limbs when the detector box was partial.
                overlap_ratio = float(np.count_nonzero(prompt_mask & matched_mask) / max(np.count_nonzero(prompt_mask), 1))
                if config.actor_vote_mask_combine == "intersect":
                    if overlap_ratio >= 0.30:
                        vote_mask = prompt_mask & matched_mask
                elif config.actor_vote_mask_combine == "union":
                    # Point prompts preserve instance identity but systematically drop
                    # low-texture regions (feet, dark limbs): SAM snaps to the confident
                    # body part the seeds sit on. The box-prompted instance mask covers
                    # those pixels, so union restores their recall while staying
                    # instance-local (one mask per detection, never merged).
                    vote_mask = prompt_mask | matched_mask
            mask_area_ratio = float(vote_mask.mean())
            mask_quality = min(1.0, config.actor_max_prompt_mask_area_ratio / max(mask_area_ratio, 1e-6))
            match_quality = min(1.0, match_score / max(config.actor_min_instance_match_score, 1e-6))
            vote_weight = max(config.actor_mask_vote_weight_floor, mask_quality * match_quality)
            accepted = mask_area_ratio <= config.actor_max_prompt_mask_area_ratio or vote_weight > config.actor_mask_vote_weight_floor
            coverage, support = gaussian_mask_coverage(vote_mask, rendered.depth, vote_pixels, vote_depths, vote_radii, config.depth_tolerance, config.depth_evidence_mode, config.depth_soft_scale, mode=config.mask_evidence_mode, footprint_max_radius_px=config.footprint_max_radius_px)
            if accepted:
                coverage = coverage * vote_weight
                voted_count = votes.add_view(vote_indices, coverage, support, config.positive_weight, config.negative_weight, config.mask_outside_policy)
            else:
                voted_count = 0
            actor_audit.append({"actor": actor.actor_index, "view": camera.name, "prompt_points": int(len(seed_pixels)), "negative_prompt_points": int(len(negative_points)), "matched_detection_index": matched_detection, "instance_match_score": match_score, "mask_area_ratio": mask_area_ratio, "vote_weight": vote_weight, "voted_gaussians": int(voted_count), "accepted": accepted})
            if config.save_intermediates:
                # The saved "prompt mask" is the mask that actually received votes
                # (prompt combined with the matched instance per actor_vote_mask_combine).
                np.save(audit_dir / f"{camera.name}_actor_{actor.actor_index:02d}_prompt_mask.npy", vote_mask)
                save_prompt_overlay(audit_dir / f"{camera.name}_actor_{actor.actor_index:02d}_prompt_overlay.png", rendered.rgb, vote_mask, seed_pixels, colors[actor.actor_index % len(colors)])

    stage_seconds["actor_prompt_voting"] = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    raw_actor_scores = [vote.positive_coverage() for vote in actor_votes]
    actor_scores, actor_assignment = make_actor_exclusive_scores(raw_actor_scores, config.actor_exclusive_margin, config.actor_background_margin)
    # Actor-specific PLYs are exclusive for inspection. The final performer PLY remains
    # recall-oriented and uses the raw union so no limb is discarded merely because it is
    # geometrically ambiguous between adjacent actors.
    confidence = np.maximum.reduce(raw_actor_scores) if raw_actor_scores else np.zeros(ply.count, dtype=np.float32)
    for actor, score in zip(actor_seeds, actor_scores):
        ply.write_confidence_visualization(config.output_dir / f"actor_{actor.actor_index:02d}_confidence.ply", score)
    if actor_scores:
        ply.write_confidence_visualization(config.output_dir / "actor_ambiguity_confidence.ply", np.maximum.reduce(raw_actor_scores) - np.maximum.reduce(actor_scores))
    combined_votes = VoteAccumulator.create(ply.count)
    combined_votes.positive = confidence.copy()
    combined_votes.visible = np.maximum.reduce([vote.visible for vote in actor_votes]) if actor_votes else combined_votes.visible
    combined_votes.positive_views = np.maximum.reduce([vote.positive_views for vote in actor_votes]) if actor_votes else combined_votes.positive_views
    fixed_actor_masks: list[np.ndarray] = []
    for vote in actor_votes:
        fixed_actor_masks.append(valid_mask & (vote.positive_views >= config.final_fixed_min_positive_views) & (vote.positive_coverage() >= config.final_fixed_min_mean_coverage))
    fixed_retained = np.any(np.stack(fixed_actor_masks, axis=0), axis=0) if fixed_actor_masks else np.zeros(ply.count, dtype=bool)
    adaptive_actor_masks: list[np.ndarray] = []
    adaptive_core_masks: list[np.ndarray] = []
    adaptive_thresholds: list[float] = []
    for raw_score, vote in zip(raw_actor_scores, actor_votes):
        positive_views = vote.positive_views
        mean_coverage = vote.positive_coverage()
        multi_view_support = valid_mask & (positive_views >= config.final_actor_min_positive_views) & (mean_coverage >= config.final_actor_min_mean_coverage)
        seed_mask, threshold = adaptive_actor_seed_mask(raw_score, multi_view_support, config.final_actor_seed_quantile, config.final_actor_seed_floor)
        clean_seed_mask = filter_small_components(ply.xyz, seed_mask, config.final_actor_component_radius, config.final_actor_min_component_size)
        # Trusted core requires multi-view support. Low-confidence limbs are then
        # recovered only when geometrically attached to that core and already carry
        # a minimum amount of semantic actor evidence.
        core_mask = multi_view_support | retain_near_actor_seeds(ply.xyz, valid_mask, clean_seed_mask, config.final_actor_seed_neighborhood_radius)
        limb_candidates = raw_score >= config.final_actor_limb_candidate_coverage
        expanded_mask = retain_connected_actor_shell(ply.xyz, valid_mask, core_mask, limb_candidates, config.final_actor_limb_expand_radius, config.final_actor_limb_expand_iterations)
        adaptive_actor_masks.append(expanded_mask)
        adaptive_core_masks.append(core_mask)
        adaptive_thresholds.append(threshold)
    adaptive_retained = np.any(np.stack(adaptive_actor_masks, axis=0), axis=0) if adaptive_actor_masks else np.zeros(ply.count, dtype=bool)
    actor_seed_indices = [actor.gaussian_indices for actor in actor_seeds]
    clean_retained = actor_seed_envelope_mask(ply.xyz, adaptive_retained, actor_seed_indices, config.final_actor_core_envelope_margin)
    retained = clean_retained if config.final_retention_mode == "adaptive_actor" else fixed_retained
    ply.write_confidence_visualization(config.output_dir / "human_confidence.ply", confidence)
    final_ply_path = config.output_dir / f"{config.input_ply.stem}-sags.ply"
    ply.write_subset(final_ply_path, retained)
    ply.write_subset(config.output_dir / "human_only.ply", retained)  # legacy alias, same content
    ply.write_subset(config.output_dir / "human_only_clean.ply", clean_retained)
    ply.write_subset(config.output_dir / "human_only_adaptive.ply", adaptive_retained)
    ply.write_subset(config.output_dir / "human_only_fixed.ply", fixed_retained)
    save_votes_csv(config.output_dir / "gaussian_votes.csv", combined_votes, confidence, retained)
    summary = {"nonzero_count": int(np.count_nonzero(confidence)), "retained_count": int(np.count_nonzero(retained)), "clean_retained_count": int(np.count_nonzero(clean_retained)), "adaptive_retained_count": int(np.count_nonzero(adaptive_retained)), "fixed_retained_count": int(np.count_nonzero(fixed_retained)), "actor_count": len(actor_seeds), "adaptive_actor_seed_thresholds": adaptive_thresholds, "core_envelope_margin": config.final_actor_core_envelope_margin, "exclusive_margin": config.actor_exclusive_margin, "background_margin": config.actor_background_margin, "actor_audit": actor_audit}
    write_json(config.output_dir / "confidence_summary.json", summary)
    stage_seconds["postprocess_and_write"] = time.perf_counter() - phase_started
    report.elapsed_seconds = time.perf_counter() - started_at
    report.stage_seconds = stage_seconds
    report.retained_gaussians = int(retained.sum())
    report.retained_ratio = float(retained.mean())
    report.status = "ok" if report.retained_gaussians else "no_people_detected"
    report.notes.append(f"Seed-transfer actor prompting used {len(actor_seeds)} anchored actors and {sum(len(actor.gaussian_indices) for actor in actor_seeds)} 3D seed Gaussians.")
    report.notes.append(f"Vote evidence: mask_evidence_mode={config.mask_evidence_mode} (footprint radius <= {config.footprint_max_radius_px:.0f}px), actor_vote_mask_combine={config.actor_vote_mask_combine}.")
    _write_timing_files(config, report, started_wall)
    write_json(config.output_dir / "report.json", report.to_dict())
    return report

def main() -> None:
    parser = build_parser()
    if "--advanced" in __import__("sys").argv and any(flag in __import__("sys").argv for flag in ("-h", "--help")):
        for action in parser._actions:
            if action.help == argparse.SUPPRESS:
                action.help = "Advanced override."
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = derive_output_dir(args.input_ply, Path(__file__).resolve().parents[1])
    config = config_from_args(args)
    report = run(config)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    print(f"Total runtime: {report.elapsed_seconds:.1f} seconds")
    if report.stage_seconds:
        print("Stage runtime (seconds): " + ", ".join(f"{name}={seconds:.1f}" for name, seconds in report.stage_seconds.items()))
    raise SystemExit(0 if report.status in {"ok", "dry_run"} else 2)


if __name__ == "__main__":
    main()
