"""Label-independent IC cropping for Task 2; requires only NumPy and Pillow."""

from math import ceil, floor

import numpy as np
from PIL import Image

CROP_VERSION = "otsu-largest-component-square-v1"


def _largest_component(mask):
    """Return the bounding box of the largest 4-connected foreground region."""
    seen = mask.copy()
    height, width = seen.shape
    best_size, best_box = 0, None
    for y, x in zip(*np.nonzero(mask)):
        if not seen[y, x]:
            continue
        stack = [(int(y), int(x))]
        seen[y, x] = False
        count, xmin, xmax, ymin, ymax = 0, x, x, y, y
        while stack:
            row, col = stack.pop()
            count += 1
            xmin, xmax = min(xmin, col), max(xmax, col)
            ymin, ymax = min(ymin, row), max(ymax, row)
            for ny, nx in ((row - 1, col), (row + 1, col),
                           (row, col - 1), (row, col + 1)):
                if 0 <= ny < height and 0 <= nx < width and seen[ny, nx]:
                    seen[ny, nx] = False
                    stack.append((ny, nx))
        if count > best_size:
            best_size = count
            best_box = (int(xmin), int(ymin), int(xmax) + 1, int(ymax) + 1)
    return best_size, best_box


def crop_chip(image, margin=0.18):
    """Crop a dark IC on a light background, retaining margin for its pins.

    Otsu thresholding locates the body on a thumbnail; original RGB pixels are
    cropped, not thresholded. A square, padded crop prevents the subsequent
    ResNet center crop from truncating a rectangular package. No labels or
    filenames are used. Uniform/implausible detections retain the original.
    Returns (RGB image, metadata); bounds may extend beyond the input image.
    """
    if not 0 <= margin <= 1:
        raise ValueError("Crop margin must be between 0 and 1.")
    image = image.convert("RGB")
    thumb = image.copy()
    thumb.thumbnail((320, 320), Image.Resampling.LANCZOS)
    gray = np.asarray(thumb.convert("L"))
    width, height = image.size
    fallback = {"left": 0, "top": 0, "right": width, "bottom": height,
                "fallback": True}
    if int(gray.max()) - int(gray.min()) < 12:
        return image, {**fallback, "reason": "low_contrast"}

    histogram = np.bincount(gray.ravel(), minlength=256).astype(float)
    counts = histogram.cumsum()
    sums = (histogram * np.arange(256)).cumsum()
    denominator = counts * (counts[-1] - counts)
    variance = np.full(256, -1.0)
    valid = denominator > 0
    variance[valid] = ((sums[-1] * counts[valid] - sums[valid] * counts[-1]) ** 2
                       / denominator[valid])
    threshold = int(variance.argmax())
    size, box = _largest_component(gray <= threshold)
    if box is None or not 0.002 <= size / gray.size <= 0.85:
        return image, {**fallback, "reason": "implausible_foreground"}

    x0, y0, x1, y1 = box
    x0, x1 = x0 * width / thumb.width, x1 * width / thumb.width
    y0, y1 = y0 * height / thumb.height, y1 * height / thumb.height
    side = max(1, ceil(max(x1 - x0, y1 - y0) * (1 + 2 * margin)))
    left, top = floor((x0 + x1 - side) / 2), floor((y0 + y1 - side) / 2)
    right, bottom = left + side, top + side
    pixels = np.asarray(thumb)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    background = tuple(int(c) for c in np.median(border, axis=0))
    result = Image.new("RGB", (side, side), background)
    clipped = (max(0, left), max(0, top), min(width, right), min(height, bottom))
    result.paste(image.crop(clipped), (clipped[0] - left, clipped[1] - top))
    return result, {"left": left, "top": top, "right": right, "bottom": bottom,
                    "fallback": False, "reason": "detected"}
