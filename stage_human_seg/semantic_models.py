from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .types import Detection, SegmentationConfig


@dataclass
class SemanticModels:
    dino_model: Any
    sam_predictor: Any


def check_semantic_dependencies(config: SegmentationConfig) -> list[str]:
    missing: list[str] = []
    try:
        import torch  # noqa: F401
    except ImportError:
        missing.append("PyTorch")
    try:
        import segment_anything  # noqa: F401
    except ImportError:
        missing.append("segment-anything")
    try:
        import groundingdino
        import importlib
        importlib.import_module("groundingdino._C")
    except ImportError:
        missing.append("GroundingDINO with compiled `_C` CUDA extension")
    except OSError as error:
        missing.append(f"GroundingDINO `_C` extension failed to load: {error}")
    if config.sam_checkpoint is None or not config.sam_checkpoint.is_file():
        missing.append("SAM checkpoint (--sam-checkpoint)")
    if config.groundingdino_config is None or not config.groundingdino_config.is_file():
        missing.append("GroundingDINO config (--groundingdino-config)")
    if config.groundingdino_checkpoint is None or not config.groundingdino_checkpoint.is_file():
        missing.append("GroundingDINO checkpoint (--groundingdino-checkpoint)")
    return missing


def load_semantic_models(config: SegmentationConfig) -> SemanticModels:
    import torch
    from groundingdino.util.inference import load_model
    from segment_anything import SamPredictor, sam_model_registry

    dino_model = load_model(str(config.groundingdino_config), str(config.groundingdino_checkpoint))
    sam = sam_model_registry[config.sam_model_type](checkpoint=str(config.sam_checkpoint)).to(config.device)
    return SemanticModels(dino_model=dino_model, sam_predictor=SamPredictor(sam))


def detect_people(image_rgb: np.ndarray, models: SemanticModels, config: SegmentationConfig) -> list[Detection]:
    import torch
    from groundingdino.datasets import transforms as transforms
    from groundingdino.util.inference import predict
    from torchvision.ops import nms

    transform = transforms.Compose([
        transforms.RandomResize([800], max_size=1333),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected an HxWx3 RGB image, got shape {image_rgb.shape}.")
    image_uint8 = np.ascontiguousarray(np.clip(image_rgb, 0, 255).astype(np.uint8, copy=False))
    image_pil = Image.fromarray(image_uint8, mode="RGB")
    image_tensor, _ = transform(image_pil, None)
    image_tensor = image_tensor.to(config.device)
    boxes, logits, phrases = predict(
        model=models.dino_model,
        image=image_tensor,
        caption=config.prompt,
        box_threshold=config.box_threshold,
        text_threshold=config.text_threshold,
        device=config.device,
    )
    height, width = image_rgb.shape[:2]
    if len(boxes) == 0:
        return []
    boxes_xyxy = boxes.clone()
    boxes_xyxy[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2.0) * width
    boxes_xyxy[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2.0) * height
    boxes_xyxy[:, 2] = (boxes[:, 0] + boxes[:, 2] / 2.0) * width
    boxes_xyxy[:, 3] = (boxes[:, 1] + boxes[:, 3] / 2.0) * height
    keep = nms(boxes_xyxy, logits, 0.55)[: config.max_people_per_view]
    center_margin_x = (1.0 - config.center_region_ratio) * width / 2.0
    center_margin_y = (1.0 - config.center_region_ratio) * height / 2.0
    detections: list[Detection] = []
    for index in keep.tolist():
        left, top, right, bottom = boxes_xyxy[index].tolist()
        center_x, center_y = (left + right) / 2.0, (top + bottom) / 2.0
        if not (center_margin_x <= center_x <= width - center_margin_x and center_margin_y <= center_y <= height - center_margin_y):
            continue
        detections.append(Detection(box_xyxy=[left, top, right, bottom], score=float(logits[index]), label=str(phrases[index])))
    return detections


def segment_people_instances(
    image_rgb: np.ndarray,
    detections: list[Detection],
    models: SemanticModels,
    config: SegmentationConfig,
) -> list[np.ndarray]:
    """Return one SAM mask per DINO person detection; never merge instances here."""
    import torch
    if not detections:
        return []
    boxes = torch.tensor([item.box_xyxy for item in detections], dtype=torch.float32, device=config.device)
    models.sam_predictor.set_image(image_rgb)
    transformed = models.sam_predictor.transform.apply_boxes_torch(boxes, image_rgb.shape[:2])
    masks, _, _ = models.sam_predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed,
        multimask_output=False,
    )
    return [mask.detach().cpu().numpy().astype(bool) for mask in masks[:, 0]]


def segment_with_point_prompts(
    image_rgb: np.ndarray,
    positive_points_xy: np.ndarray,
    models: SemanticModels,
    config: SegmentationConfig,
    box_xyxy: list[float] | None = None,
    negative_points_xy: np.ndarray | None = None,
) -> np.ndarray:
    """Segment one actor with positive own-seeds and negative competing actor seeds."""
    import torch

    positives = np.asarray(positive_points_xy, dtype=np.float32).reshape(-1, 2)
    negatives = np.asarray(negative_points_xy if negative_points_xy is not None else np.empty((0, 2)), dtype=np.float32).reshape(-1, 2)
    if len(positives) < config.actor_prompt_min_points:
        return np.zeros(image_rgb.shape[:2], dtype=bool)
    points = np.concatenate([positives, negatives], axis=0)
    labels = np.concatenate([np.ones(len(positives), dtype=np.int64), np.zeros(len(negatives), dtype=np.int64)])
    models.sam_predictor.set_image(image_rgb)
    point_coords = torch.as_tensor(points[None], dtype=torch.float32, device=config.device)
    point_labels = torch.as_tensor(labels[None], dtype=torch.int64, device=config.device)
    transformed_box = None
    if box_xyxy is not None:
        boxes = torch.as_tensor([box_xyxy], dtype=torch.float32, device=config.device)
        transformed_box = models.sam_predictor.transform.apply_boxes_torch(boxes, image_rgb.shape[:2])
    masks, _, _ = models.sam_predictor.predict_torch(
        point_coords=point_coords,
        point_labels=point_labels,
        boxes=transformed_box,
        multimask_output=False,
    )
    return masks[0, 0].detach().cpu().numpy().astype(bool)


def save_prompt_overlay(
    path: Path,
    image_rgb: np.ndarray,
    mask: np.ndarray,
    prompt_points_xy: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    overlay = image_rgb.copy()
    if np.any(mask):
        overlay[mask] = (0.45 * overlay[mask] + 0.55 * np.asarray(color)).astype(np.uint8)
    for point in np.asarray(prompt_points_xy, dtype=np.float32).reshape(-1, 2):
        cv2.circle(overlay, tuple(np.rint(point).astype(int)), 4, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(overlay, tuple(np.rint(point).astype(int)), 6, (255, 255, 255), 1, lineType=cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def segment_people(image_rgb: np.ndarray, detections: list[Detection], models: SemanticModels, config: SegmentationConfig) -> np.ndarray:
    masks = segment_people_instances(image_rgb, detections, models, config)
    if not masks:
        return np.zeros(image_rgb.shape[:2], dtype=bool)
    return np.any(np.stack(masks, axis=0), axis=0)


def save_mask_overlay(path: Path, image_rgb: np.ndarray, mask: np.ndarray, detections: list[Detection]) -> None:
    overlay = image_rgb.copy()
    overlay[mask] = (0.35 * overlay[mask] + 0.65 * np.array([0, 255, 0])).astype(np.uint8)
    for detection in detections:
        x0, y0, x1, y1 = [int(value) for value in detection.box_xyxy]
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 64, 0), 2)
        cv2.putText(overlay, f"person {detection.score:.2f}", (x0, max(16, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 64, 0), 1)
    cv2.imwrite(str(path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
