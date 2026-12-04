"""Image perturbations for Task 3. Each function takes and returns an RGB PIL image.

The original image is the reference and is never passed through a transform here;
the runner evaluates it with no transform so it matches Task 2 exactly.
"""

from functools import partial

from PIL import Image, ImageEnhance, ImageOps, ImageStat


def brightness(image, factor):
    """Multiply every pixel by factor, clipped to 0-255 (1.0 = unchanged)."""
    return ImageEnhance.Brightness(image).enhance(factor)


def resolution(image, k):
    """Simulate a k-times lower-resolution camera at the same framing.

    BOX averages each k x k block (like sensor binning); BICUBIC restores the
    exact original size so the model's resize/center-crop frames it identically.
    """
    width, height = image.size
    small = image.resize((max(1, width // k), max(1, height // k)), Image.Resampling.BOX)
    return small.resize((width, height), Image.Resampling.BICUBIC)


def rotate(image, degrees):
    """Rotate counterclockwise about the center, keeping the original size.

    Exposed corners are filled with the image's mean color so they do not add a
    black border. Pillow performs 180 degrees as an exact pixel transpose.
    """
    fill = tuple(round(value) for value in ImageStat.Stat(image).mean)
    return image.rotate(degrees, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=fill)


def mirror(image):
    """Flip left-right (marking text becomes mirror-reversed)."""
    return ImageOps.mirror(image)


# Reference (original-image) position and label for each parameter's plot panel.
# Resolution is labeled by the short side of the 2560x1920 validation images.
REFERENCE = {"Brightness": (1.0, "1.0"),
             "Resolution": (1920, "original"),
             "Orientation": (0, "0°")}

# (parameter, level label, numeric x for plotting, transform), in plotting order.
# Resolution starts at k=8 because the model already shrinks the 1920 px short
# side to 232 px; only levels below 232 px remove detail the model would see.
# Orientation skips 90/270 degrees: on a 4:3 image they change what the center
# crop contains. Orientation x values are category positions, not angles.
CONDITIONS = (
    [("Brightness", f"{f:.1f}", f, partial(brightness, factor=f))
     for f in (0.4, 0.6, 0.8, 1.2, 1.4, 1.6)]
    + [("Resolution", f"{1920 // k} px", 1920 // k, partial(resolution, k=k))
       for k in (8, 16, 32, 64)]
    + [("Orientation", "5°", 1, partial(rotate, degrees=5)),
       ("Orientation", "15°", 2, partial(rotate, degrees=15)),
       ("Orientation", "180°", 3, partial(rotate, degrees=180)),
       ("Orientation", "flip", 4, mirror)]
)
