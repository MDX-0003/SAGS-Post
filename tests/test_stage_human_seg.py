from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from stage_human_seg.ply_io import GaussianPly

from stage_human_seg.types import SegmentationConfig
from stage_human_seg.virtual_cameras import generate_virtual_cameras, look_at_world_to_camera
from stage_human_seg.voting import VoteAccumulator
from stage_human_seg.seed_transfer import adaptive_actor_seed_mask, choose_actor_instance_mask, choose_reference_instances, filter_small_components, make_actor_exclusive_scores, make_prompt_box, select_spatial_seeds


class VirtualCameraTests(unittest.TestCase):
    def test_generate_front_arc_cameras(self) -> None:
        rng = np.random.default_rng(12)
        points = rng.normal(size=(500, 3)) * np.array([4.0, 0.7, 3.0])
        config = SegmentationConfig(input_ply=Path('input.ply'), output_dir=Path('outputs'), view_count=7)
        cameras = generate_virtual_cameras(points, config)
        self.assertEqual(len(cameras), 7)
        self.assertTrue(all(camera.width == 960 and camera.height == 540 for camera in cameras))
        self.assertTrue(all(camera.zfar > camera.znear > 0 for camera in cameras))
        matrix = look_at_world_to_camera(np.array(cameras[0].position), np.array(cameras[0].target), np.array(cameras[0].up))
        self.assertEqual(matrix.shape, (4, 4))
        self.assertTrue(np.isfinite(matrix).all())


class VotingTests(unittest.TestCase):
    def test_positive_and_negative_votes(self) -> None:
        votes = VoteAccumulator.create(5)
        votes.add_view(
            gaussian_indices=np.array([0, 1, 2, 3]),
            person_mask_values=np.array([True, True, False, True]),
            depth_consistent=np.array([True, True, True, False]),
            positive_weight=1.0,
            negative_weight=0.25,
        )
        votes.add_view(
            gaussian_indices=np.array([0, 1, 2]),
            person_mask_values=np.array([True, False, False]),
            depth_consistent=np.array([True, True, True]),
            positive_weight=1.0,
            negative_weight=0.25,
        )
        self.assertEqual(votes.visible.tolist(), [2, 2, 2, 0, 0])
        self.assertEqual(votes.positive_views.tolist(), [2, 1, 0, 0, 0])
        self.assertAlmostEqual(float(votes.confidence()[0]), 1.0)
        self.assertAlmostEqual(float(votes.confidence()[1]), 1.0)
        self.assertAlmostEqual(float(votes.positive_coverage()[1]), 0.5)
        self.assertAlmostEqual(float(votes.confidence()[2]), 0.0)
        retained = votes.retained_mask(min_visible_views=2, min_vote_ratio=0.75)
        self.assertEqual(retained.tolist(), [True, False, False, False, False])

    def test_negative_policy_is_opt_in(self) -> None:
        votes = VoteAccumulator.create(1)
        votes.add_view(
            gaussian_indices=np.array([0]),
            person_mask_values=np.array([False]),
            depth_consistent=np.array([True]),
            positive_weight=1.0,
            negative_weight=0.25,
            mask_outside_policy="negative",
        )
        votes.add_view(
            gaussian_indices=np.array([0]),
            person_mask_values=np.array([True]),
            depth_consistent=np.array([True]),
            positive_weight=1.0,
            negative_weight=0.25,
            mask_outside_policy="negative",
        )
        self.assertAlmostEqual(float(votes.confidence()[0]), 0.8)


class ColmapCameraTests(unittest.TestCase):
    def test_load_text_model_and_preserve_extrinsics(self) -> None:
        from stage_human_seg.colmap_cameras import load_colmap_cameras, resize_camera_spec

        with tempfile.TemporaryDirectory() as temporary_directory:
            sparse = Path(temporary_directory)
            (sparse / "cameras.txt").write_text("1 PINHOLE 1000 500 800 750 500 250\n", encoding="utf-8")
            (sparse / "images.txt").write_text(
                "1 1 0 0 0 0 0 0 1 image_0001.png\n\n", encoding="utf-8"
            )
            cameras = load_colmap_cameras(sparse, 4)
            self.assertEqual(len(cameras), 1)
            self.assertEqual(cameras[0].width, 1000)
            self.assertIsNotNone(cameras[0].colmap_rotation)
            self.assertIsNotNone(cameras[0].colmap_translation)
            resized = resize_camera_spec(cameras[0], 960, 540)
            self.assertEqual((resized.width, resized.height), (960, 540))
            self.assertEqual(resized.colmap_rotation, cameras[0].colmap_rotation)


class InstanceVotingTests(unittest.TestCase):
    def test_builds_two_actor_tracks(self) -> None:
        from stage_human_seg.instance_voting import (
            actor_confidences,
            build_actor_tracks,
            build_instance_evidence,
            select_primary_instances,
        )

        xyz = np.array([[0, 0, 0], [0.1, 0, 0], [3, 0, 0], [3.1, 0, 0]], dtype=np.float32)
        instances = []
        for view_index in range(3):
            instances.append(build_instance_evidence(
                f"standing_{view_index}", f"view_{view_index}", view_index, 0, 0.9,
                [600, 200, 720, 440], np.array([0, 1]), np.array([0.9, 0.8]), xyz, 0.1,
            ))
            instances.append(build_instance_evidence(
                f"kneeling_{view_index}", f"view_{view_index}", view_index, 1, 0.8,
                [300, 280, 430, 440], np.array([2, 3]), np.array([0.8, 0.7]), xyz, 0.1,
            ))
        primary = select_primary_instances(instances, max_actors=2)
        tracks = build_actor_tracks(primary, max_actors=2, image_diagonal=1100.0)
        self.assertEqual(sorted(len(track) for track in tracks), [3, 3])
        scores = actor_confidences(tracks, primary, point_count=4)
        self.assertEqual(len(scores), 2)
        self.assertTrue(any(float(score[0]) > 0 and float(score[2]) == 0 for score in scores))


class SeedTransferTests(unittest.TestCase):
    def test_spatial_seed_selection_prefers_separated_high_coverage_points(self) -> None:
        xyz = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        selected = select_spatial_seeds(np.array([0, 1, 2, 3]), np.array([0.95, 0.9, 0.8, 0.7]), xyz, 0.1, 3, 0.2)
        self.assertEqual(selected.tolist(), [0, 2, 3])

    def test_reference_selection_keeps_two_instances_from_one_view(self) -> None:
        camera = type('Camera', (), {'name': 'ref'})()
        other = type('Camera', (), {'name': 'other'})()
        candidates = [
            {'camera': camera, 'detection': type('D', (), {'score': 0.9})(), 'box': [10, 10, 110, 210], 'coverage': np.array([0.2])},
            {'camera': camera, 'detection': type('D', (), {'score': 0.8})(), 'box': [150, 10, 250, 180], 'coverage': np.array([0.2])},
            {'camera': other, 'detection': type('D', (), {'score': 0.99})(), 'box': [0, 0, 300, 300], 'coverage': np.array([0.2])},
        ]
        selected = choose_reference_instances(candidates, 2, 'auto')
        self.assertEqual([item['camera'].name for item in selected], ['ref', 'ref'])



    def test_exclusive_scores_assign_each_point_to_one_actor(self) -> None:
        scores, winners = make_actor_exclusive_scores([np.array([0.9, 0.6, 0.08]), np.array([0.3, 0.59, 0.7])], margin=0.02, background_margin=0.06)
        np.testing.assert_allclose(scores[0], [0.9, 0.0, 0.0])
        np.testing.assert_allclose(scores[1], [0.0, 0.0, 0.7])
        self.assertEqual(winners.tolist(), [0, 0, 1])

    def test_adaptive_seed_threshold_is_actor_relative(self) -> None:
        score = np.array([0.0, 0.01, 0.03, 0.05, 0.10])
        mask, threshold = adaptive_actor_seed_mask(score, np.ones(5, dtype=bool), quantile=0.5, floor=0.018)
        self.assertAlmostEqual(threshold, 0.04)
        self.assertEqual(mask.tolist(), [False, False, False, True, True])

    def test_component_filter_removes_isolated_background_fragment(self) -> None:
        xyz = np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.06, 0.0, 0.0], [5.0, 5.0, 5.0]])
        kept = filter_small_components(xyz, np.array([True, True, True, True]), radius=0.1, min_component_size=3)
        self.assertEqual(kept.tolist(), [True, True, True, False])

    def test_instance_mask_selection_prefers_seed_supported_mask(self) -> None:
        left = np.zeros((10, 10), dtype=bool)
        right = np.zeros((10, 10), dtype=bool)
        left[:, :5] = True
        right[:, 5:] = True
        detections = [type('D', (), {'box_xyxy': [0, 0, 5, 10]})(), type('D', (), {'box_xyxy': [5, 0, 10, 10]})()]
        mask, index, score = choose_actor_instance_mask([left, right], detections, np.array([[7, 3], [8, 6]]), [5, 0, 10, 10], 10, 10, 0.1, 0.2)
        self.assertEqual(index, 1)
        self.assertTrue(mask[3, 7])
        self.assertGreater(score, 0.9)

    def test_prompt_box_is_clamped_and_enlarged(self) -> None:
        box = make_prompt_box([10, 20, 30, 60], 100, 80, 2.0)
        self.assertEqual(box, [0.0, 0.0, 40.0, 79.0])


class PlyIoTests(unittest.TestCase):
    def test_write_subset_preserves_selected_vertices(self) -> None:
        dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("opacity", "f4"), ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"), ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4")]
        vertices = np.zeros(3, dtype=dtype)
        vertices["opacity"] = 1.0
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.ply"
            output = Path(directory) / "subset.ply"
            PlyData([PlyElement.describe(vertices, "vertex")]).write(source)
            GaussianPly.read(source).write_subset(output, np.array([True, False, True]))
            self.assertEqual(len(PlyData.read(output)["vertex"].data), 2)


if __name__ == '__main__':
    unittest.main()
