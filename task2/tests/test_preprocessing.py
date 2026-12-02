"""Checks for crop behavior and leakage prevention; no model download required."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from task2.crop import crop_chip


class CropTests(unittest.TestCase):
    def test_crop_retains_body_and_margin_without_changing_pixels(self):
        image = Image.new("RGB", (800, 600), "white")
        ImageDraw.Draw(image).rectangle((310, 230, 490, 370), fill=(25, 35, 45))
        cropped, box = crop_chip(image)
        self.assertFalse(box["fallback"])
        self.assertEqual(cropped.width, cropped.height)
        self.assertLess(cropped.width, image.width)
        self.assertLess(box["left"], 310)
        self.assertGreater(box["right"], 490)
        self.assertLess(box["top"], 230)
        self.assertGreater(box["bottom"], 370)
        self.assertEqual(cropped.getpixel((400 - box["left"], 300 - box["top"])), (25, 35, 45))

    def test_uniform_image_falls_back(self):
        image = Image.new("RGB", (120, 80), "white")
        result, info = crop_chip(image)
        self.assertTrue(info["fallback"])
        np.testing.assert_array_equal(np.asarray(result), np.asarray(image))

    def test_edge_chip_uses_background_padding(self):
        image = Image.new("RGB", (200, 200), "white")
        ImageDraw.Draw(image).rectangle((0, 70, 50, 130), fill="black")
        result, info = crop_chip(image)
        self.assertFalse(info["fallback"])
        self.assertLess(info["left"], 0)
        self.assertEqual(result.getpixel((0, 0)), (255, 255, 255))

    def test_largest_component_ignores_small_dark_speck(self):
        image = Image.new("RGB", (400, 300), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((160, 100, 240, 200), fill="black")
        draw.rectangle((10, 10, 15, 15), fill="black")
        _, info = crop_chip(image)
        self.assertGreater(info["left"], 50)
        self.assertGreater(info["top"], 30)


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pandas as pd
        from task2.common import prepare_split
        cls.pd = pd
        cls.prepare_split = staticmethod(prepare_split)

    def frame(self):
        rows = []
        for folder, prefix, label in (("Authentic", "A", 0), ("Counterfeit", "C", 1)):
            for number in range(15):
                for face in ("F", "B"):
                    rows.append({"image_identifier": f"{folder}/{prefix}-X-08DIP-{number:02d}{face}-D.png",
                                 "true_label": label, "chip_id": f"{prefix}-X-08DIP-{number:02d}-D"})
        return self.pd.DataFrame(rows)

    def test_split_keeps_chip_pairs_together_and_is_repeatable(self):
        first, train, validation = self.prepare_split(self.frame())
        second, _, _ = self.prepare_split(self.frame())
        self.assertEqual(first.split.tolist(), second.split.tolist())
        self.assertFalse(set(first.iloc[train].chip_id) & set(first.iloc[validation].chip_id))
        self.assertEqual(set(train) | set(validation), set(range(len(first))))

    def test_task1_manifest_can_be_relocated_without_changing_membership(self):
        frame, _, _ = self.prepare_split(self.frame())
        saved = frame.copy()
        saved.image_identifier = "dataset/" + saved.image_identifier
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.csv"
            saved.sample(frac=1, random_state=7).to_csv(path, index=False)
            actual, _, _ = self.prepare_split(self.frame(), path)
        self.assertEqual(frame.split.tolist(), actual.split.tolist())

    def test_manifest_cannot_split_a_chip_pair(self):
        frame, _, validation = self.prepare_split(self.frame())
        frame.loc[validation[0], "split"] = "train"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.csv"
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "views cross"):
                self.prepare_split(self.frame(), path)

    def test_manifest_rejects_missing_images_and_incorrect_labels(self):
        frame, _, _ = self.prepare_split(self.frame())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.csv"
            frame.iloc[1:].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "same images"):
                self.prepare_split(self.frame(), path)
            frame.loc[0, "true_label"] = 1
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "labels disagree"):
                self.prepare_split(self.frame(), path)


if __name__ == "__main__":
    unittest.main()
