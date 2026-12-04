"""Checks for Task 3 perturbations; no model download or dataset required."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from task3.perturbations import CONDITIONS, REFERENCE, brightness, mirror, resolution, rotate


def sample(size=(256, 192)):
    image = Image.new("RGB", size, (90, 120, 150))
    ImageDraw.Draw(image).rectangle((60, 50, 140, 110), fill=(20, 20, 20))
    return image


class PerturbationTests(unittest.TestCase):
    def test_every_condition_keeps_size_and_mode(self):
        image = sample()
        for parameter, label, _, transform in CONDITIONS:
            with self.subTest(parameter=parameter, level=label):
                result = transform(image)
                self.assertEqual((result.size, result.mode), (image.size, "RGB"))
                self.assertIn(parameter, REFERENCE)

    def test_brightness_scales_and_clips(self):
        image = Image.new("RGB", (4, 4), (100, 200, 50))
        self.assertEqual(brightness(image, 0.6).getpixel((0, 0)), (60, 120, 30))
        self.assertEqual(brightness(image, 1.4).getpixel((0, 0)), (140, 255, 70))

    def test_resolution_restores_size_and_removes_fine_detail(self):
        stripes = Image.new("L", (64, 48), 0)
        for x in range(0, 64, 2):
            ImageDraw.Draw(stripes).line((x, 0, x, 47), fill=255)
        stripes = stripes.convert("RGB")
        reduced = resolution(stripes, 8)
        self.assertEqual(reduced.size, stripes.size)
        self.assertLess(np.asarray(reduced).std(), 5)  # 1-px stripes average to flat gray
        self.assertEqual(resolution(sample((2465, 1920)), 64).size, (2465, 1920))

    def test_orientation_inverses_and_size(self):
        image = sample()
        np.testing.assert_array_equal(np.asarray(rotate(rotate(image, 180), 180)), np.asarray(image))
        np.testing.assert_array_equal(np.asarray(mirror(mirror(image))), np.asarray(image))
        self.assertEqual(rotate(image, 15).size, image.size)
        self.assertFalse(np.array_equal(np.asarray(rotate(image, 5)), np.asarray(image)))

    def test_rotation_fills_corners_with_mean_color(self):
        image = Image.new("RGB", (80, 60), (200, 100, 50))
        self.assertEqual(rotate(image, 15).getpixel((0, 0)), (200, 100, 50))

    def test_source_file_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chip.png"
            sample().save(path)
            before = path.read_bytes()
            with Image.open(path) as source:
                image = source.convert("RGB")
            for _, _, _, transform in CONDITIONS:
                transform(image)
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
