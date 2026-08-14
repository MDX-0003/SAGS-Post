from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


class GaussianPly:
    def __init__(self, ply: PlyData) -> None:
        if "vertex" not in ply:
            raise ValueError("PLY does not contain a vertex element.")
        self.ply = ply
        self.vertex = ply["vertex"].data
        required = {"x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2"}
        missing = sorted(required.difference(self.vertex.dtype.names))
        if missing:
            raise ValueError(f"Input is not a standard 3DGS PLY. Missing: {', '.join(missing)}")

    @classmethod
    def read(cls, path: Path) -> "GaussianPly":
        return cls(PlyData.read(path))

    @property
    def count(self) -> int:
        return len(self.vertex)

    @property
    def xyz(self) -> np.ndarray:
        return np.column_stack([self.vertex["x"], self.vertex["y"], self.vertex["z"]]).astype(np.float64)

    @property
    def opacity(self) -> np.ndarray:
        logits = np.clip(np.asarray(self.vertex["opacity"], dtype=np.float64), -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-logits))

    @property
    def activated_scales(self) -> np.ndarray:
        values = np.column_stack([self.vertex["scale_0"], self.vertex["scale_1"], self.vertex["scale_2"]])
        return np.exp(np.clip(values.astype(np.float64), -30.0, 10.0))

    def valid_mask(self, min_opacity: float) -> np.ndarray:
        points = self.xyz
        return np.isfinite(points).all(axis=1) & (self.opacity >= min_opacity) & (np.max(self.activated_scales, axis=1) < 3.0)

    def write_filtered(self, output_path: Path, keep_mask: np.ndarray) -> None:
        if keep_mask.shape != (self.count,):
            raise ValueError("keep_mask length must equal the input vertex count.")
        elements = []
        for element in self.ply.elements:
            if element.name == "vertex":
                elements.append(PlyElement.describe(element.data[keep_mask], "vertex"))
            else:
                elements.append(element)
        PlyData(elements, text=self.ply.text, byte_order=self.ply.byte_order).write(output_path)

    def write_subset(self, output_path: Path, keep_mask: np.ndarray) -> None:
        """Write a valid 3DGS PLY containing only selected Gaussian vertices."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.write_filtered(output_path, keep_mask.astype(bool, copy=False))

    def write_confidence_visualization(self, output_path: Path, confidence: np.ndarray) -> None:
        """Write a continuous blue?cyan?yellow?red confidence heat map as DC colors."""
        if confidence.shape != (self.count,):
            raise ValueError("confidence length must equal the input vertex count.")
        values = np.clip(confidence.astype(np.float32), 0.0, 1.0)
        # Gamma below one expands subtle low-confidence differences; high confidence saturates red early.
        enhanced = np.power(values, 0.42, dtype=np.float32)
        anchors_x = np.array([0.0, 0.08, 0.22, 0.42, 0.65, 1.0], dtype=np.float32)
        anchors_rgb = np.array(
            [
                [0.002, 0.006, 0.035],
                [0.015, 0.050, 0.42],
                [0.000, 0.62, 0.95],
                [0.12, 0.95, 0.25],
                [1.00, 0.76, 0.02],
                [0.95, 0.02, 0.01],
            ],
            dtype=np.float32,
        )
        rgb = np.column_stack([np.interp(enhanced, anchors_x, anchors_rgb[:, channel]) for channel in range(3)])
        data = self.vertex.copy()
        # 3DGS DC convention: rendered RGB approximately equals f_dc * 0.28209479 + 0.5.
        sh_dc = (rgb - 0.5) / 0.28209479177387814
        data["f_dc_0"] = sh_dc[:, 0]
        data["f_dc_1"] = sh_dc[:, 1]
        data["f_dc_2"] = sh_dc[:, 2]
        PlyData([PlyElement.describe(data, "vertex")], text=self.ply.text, byte_order=self.ply.byte_order).write(output_path)

    def scene_bounds(self, valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = self.xyz[valid_mask]
        return np.percentile(points, 2, axis=0), np.percentile(points, 98, axis=0)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
