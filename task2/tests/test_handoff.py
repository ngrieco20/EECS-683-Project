"""Check the committed model contract without downloading ResNet weights."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

from task2.inference import DEFAULT_MODEL, MODEL_INFO, PACKAGE, SPLIT, ICDetector, validation_data


class HandoffTests(unittest.TestCase):
    def test_selected_model_checksum_and_configuration(self):
        info = json.loads(MODEL_INFO.read_text())
        self.assertEqual(hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest(), info["model_sha256"])
        bundle = joblib.load(DEFAULT_MODEL)
        self.assertFalse(bundle["crop"])
        self.assertEqual(bundle["weights"], "IMAGENET1K_V2")
        self.assertEqual(bundle["classifier"].named_steps["scale"], "passthrough")
        classifier = bundle["classifier"].named_steps["classifier"]
        self.assertEqual((classifier.kernel, classifier.C, classifier.gamma), ("rbf", 10.0, "scale"))
        self.assertIsNone(classifier.class_weight)

    def test_validation_manifest_matches_reference_predictions(self):
        all_rows = pd.read_csv(SPLIT)
        with tempfile.TemporaryDirectory() as directory:
            for identifier in all_rows.loc[all_rows.split == "validation"].image_identifier:
                path = Path(directory) / identifier
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            actual = validation_data(directory)
        expected = pd.read_csv(PACKAGE / "results/validation_predictions.csv")
        self.assertEqual(actual.image_identifier.tolist(), expected.image_identifier.tolist())
        self.assertEqual(actual.true_label.tolist(), expected.true_label.tolist())
        self.assertEqual((len(actual), actual.chip_id.nunique()), (24, 12))
        self.assertFalse(set(actual.chip_id) & set(all_rows.loc[all_rows.split == "train"].chip_id))

    def test_perturbation_is_applied_before_prediction_without_editing_files(self):
        detector = object.__new__(ICDetector)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chip.png"
            Image.new("RGB", (8, 8), (100, 100, 100)).save(path)
            before = path.read_bytes()
            def check_images(images, batch_size):
                self.assertEqual(images[0].getpixel((0, 0)), (50, 50, 50))
                return np.array([1])
            with patch.object(detector, "predict_images", side_effect=check_images):
                labels = detector.predict_paths([path], lambda image: ImageEnhance.Brightness(image).enhance(0.5))
            np.testing.assert_array_equal(labels, [1])
            self.assertEqual(path.read_bytes(), before)

    def test_bad_transform_fails_clearly(self):
        detector = object.__new__(ICDetector)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chip.png"
            Image.new("RGB", (8, 8), "white").save(path)
            with self.assertRaisesRegex(TypeError, "PIL image"):
                detector.predict_paths([path], lambda image: np.asarray(image))


if __name__ == "__main__":
    unittest.main()
