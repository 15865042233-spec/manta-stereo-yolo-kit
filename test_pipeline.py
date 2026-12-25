import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import pipeline


class PipelineTests(unittest.TestCase):
    def test_inference_views_keep_fixed_batch_and_select_one_dark_branch(self):
        bright = np.full((720, 1280, 3), 100, dtype=np.uint8)
        views, enhancement, brightness = pipeline.inference_views(bright)
        self.assertEqual(len(views), pipeline.INFERENCE_BATCH)
        self.assertEqual(enhancement, "none")
        self.assertGreater(brightness, pipeline.DARK_THRESHOLD)
        self.assertTrue(all(view.shape == (1280, 1280, 3) for view, *_ in views))

        dark = np.full((720, 1280, 3), 30, dtype=np.uint8)
        views, enhancement, brightness = pipeline.inference_views(dark)
        self.assertEqual(len(views), pipeline.INFERENCE_BATCH)
        self.assertIn(enhancement, {"clahe", "gamma"})
        self.assertLess(brightness, pipeline.DARK_THRESHOLD)

    def test_merge_detections_returns_original_coordinate_box(self):
        merged = pipeline._merge_detections([
            (10.0, 10.0, 30.0, 30.0, 0.8),
            (11.0, 11.0, 31.0, 31.0, 0.7),
            (100.0, 100.0, 120.0, 120.0, 0.9),
        ])
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0][4], 0.9)
        self.assertTrue(10.0 <= merged[1][0] <= 11.0)

    def test_upright_left_does_not_use_right_eye(self):
        pair = np.zeros((720, 2560, 3), dtype=np.uint8)
        pair[0, 0] = (10, 20, 30)
        pair[:, 1280:] = 255
        left = pipeline.left_image(pair, 180)
        self.assertEqual(left.shape, (720, 1280, 3))
        self.assertEqual(left[-1, -1].tolist(), [10, 20, 30])
        with self.assertRaises(ValueError):
            pipeline.left_image(pair[:, :1280], 0)

    def test_acceptance_matches_each_target_once_and_counts_background_errors(self):
        scores = pipeline.score_frames(
            [[(5, 5, 15, 15)], []],
            [[(5, 5, 15, 15), (5, 5, 15, 15)], [(0, 0, 4, 4)]],
        )
        self.assertEqual(scores, {"misses": 0, "false_positives": 2, "targets": 1})
        self.assertFalse(pipeline.improved({"misses": 1, "false_positives": 0}, scores))
        self.assertFalse(pipeline.improved(scores, scores))
        self.assertTrue(pipeline.improved(scores, {"misses": 0, "false_positives": 1}))

    def test_registry_preserves_current_model_if_engine_build_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "model.pt"
            source.write_bytes(b"first")

            def build(weights):
                weights.with_suffix(".engine").write_bytes(b"engine")

            registry = pipeline.Registry(root)
            first = registry.activate(source, build)
            source.write_bytes(b"second")

            def fail(weights):
                weights.with_suffix(".engine").write_bytes(b"incomplete")
                raise RuntimeError("build failed")

            with self.assertRaisesRegex(RuntimeError, "build failed"):
                registry.activate(source, fail, expected=first)
            self.assertEqual(registry.active(), first)
            self.assertEqual(first.read_bytes(), b"first")
            self.assertIsNone(registry.activate(source, build, lambda _: False, expected=first))
            self.assertEqual(registry.active(), first)
            second = registry.activate(source, build, lambda _: True, expected=first)
            self.assertEqual(second.read_bytes(), b"second")
            self.assertEqual(registry.active(), second)
            with self.assertRaisesRegex(RuntimeError, "版本已变化"):
                registry.activate(source, build, expected=first)
            self.assertEqual(registry.active(), second)

    def test_acceptance_disallows_training_image_copies(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = []
            for name in ("train", "acceptance"):
                folder = root / name
                (folder / "images").mkdir(parents=True)
                (folder / "labels").mkdir()
                image = folder / "images" / f"{name}.png"
                cv2.imwrite(str(image), np.zeros((32, 32, 3), dtype=np.uint8))
                (folder / "labels" / f"{name}.txt").write_text("0 .5 .5 .2 .2\n")
                images.extend(pipeline.labeled_images(folder))
            with self.assertRaisesRegex(ValueError, "重复"):
                pipeline.check_holdout(images[:1], images[1:])

    def test_explicit_background_label_and_invalid_label(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            cv2.imwrite(str(root / "images/negative.png"), np.zeros((20, 20, 3), dtype=np.uint8))
            labels = root / "labels/negative.txt"
            with self.assertRaisesRegex(ValueError, "缺少"):
                pipeline.labeled_images(root)
            labels.write_text("")
            self.assertEqual(pipeline.labeled_images(root)[0][1], [])
            labels.write_text("1 .5 .5 .2 .2\n")
            with self.assertRaisesRegex(ValueError, "类别"):
                pipeline.labeled_images(root)

    def test_video_prelabel_saves_only_detected_left_frames_and_can_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "pair.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 1, (2560, 720))
            self.assertTrue(writer.isOpened())
            pair = np.zeros((720, 2560, 3), dtype=np.uint8)
            pair[:, 1280:] = 230
            writer.write(pair)
            pair[:, :1280] = 50
            writer.write(pair)
            writer.release()
            args = SimpleNamespace(video=video, confidence=0.85, calibration=None,
                                   train_dir=root / "train", samples_per_second=1, rotate=180)

            def detect(image):
                return [((320, 180, 960, 540), 0.96)] if image.mean() > 25 else []

            with patch.object(pipeline, "Detector", return_value=detect):
                self.assertEqual(pipeline.prepare(args, root / "vessel.pt"), 1)
                self.assertEqual(pipeline.prepare(args, root / "vessel.pt"), 1)
            with patch.object(pipeline, "Detector", return_value=lambda image: []):
                args.train_dir = root / "empty-train"
                self.assertEqual(pipeline.prepare(args, root / "vessel.pt"), 0)
            args.train_dir = root / "train"
            samples = pipeline.labeled_images(args.train_dir)
            self.assertEqual(len(samples), 1)
            self.assertTrue(samples[0][0].stem.endswith("_00000001"))
            self.assertEqual(samples[0][1], [(0.25, 0.25, 0.75, 0.75)])

    def test_live_preview_loads_promoted_engine_without_restarting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            registry = pipeline.Registry(root)
            source = root / "model.pt"

            def build(weights):
                weights.with_suffix(".engine").write_bytes(weights.read_bytes())

            source.write_bytes(b"first")
            first = registry.activate(source, build)
            with (patch.object(pipeline, "Detector", side_effect=lambda path, _: lambda _: path.read_bytes()),
                  patch.object(pipeline, "release_gpu"),
                  patch.object(pipeline.time, "monotonic", side_effect=[0.0, 2.0])):
                detector = pipeline.ActiveDetector(registry, first)
                self.assertEqual(detector(None), b"first")
                source.write_bytes(b"new")
                registry.activate(source, build, expected=first)
                self.assertEqual(detector(None), b"new")


if __name__ == "__main__":
    unittest.main()
