"""Stable interface for Task 3: frozen ResNet-50 features and the selected SVM."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import torch

from task2.common import choose_device, load_extractor, score as classification_metrics

PACKAGE = Path(__file__).resolve().parent
DEFAULT_MODEL = PACKAGE / "model/improved_svm.joblib"
MODEL_INFO = PACKAGE / "model/metadata.json"
SPLIT = PACKAGE / "results/dataset_split.csv"


def resolve_weights_cache(weights_cache=None):
    if weights_cache is not None:
        return Path(weights_cache)
    existing = PACKAGE / "results/cache/torch"
    return (existing if (existing / "checkpoints/resnet50-11ad3fa6.pth").exists()
            else PACKAGE / "local/torch")


def validation_data(dataset_dir):
    """Return the fixed validation records, including absolute image paths.

    Order matches the recorded Task 2 predictions. No splitting or fitting is
    performed. The CSV labels are 0=authentic and 1=counterfeit.
    """
    metadata = json.loads(MODEL_INFO.read_text())
    if hashlib.sha256(SPLIT.read_bytes()).hexdigest() != metadata["split_sha256"]:
        raise ValueError("The handoff split changed; restore the committed split.")
    frame = pd.read_csv(SPLIT)
    frame = frame.loc[frame.split == "validation"].copy().reset_index(drop=True)
    dataset_dir = Path(dataset_dir).resolve()
    paths = [(dataset_dir / identifier).resolve() for identifier in frame.image_identifier]
    if any(dataset_dir not in path.parents for path in paths):
        raise ValueError("Validation paths must stay within the dataset directory.")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing validation images: " + ", ".join(missing[:3]))
    frame["path"] = paths
    return frame


class ICDetector:
    """Load once and reuse across original/perturbed images without retraining.

    The selected model uses original images: RGB conversion followed by the
    IMAGENET1K_V2 resize/center-crop/normalization. No automatic chip cropping,
    texture features, augmentation, or feature scaling is applied.
    """

    def __init__(self, device="cpu", weights_cache=None):
        metadata = json.loads(MODEL_INFO.read_text())
        if hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest() != metadata["model_sha256"]:
            raise ValueError("The selected model checksum does not match its handoff metadata.")
        bundle = joblib.load(DEFAULT_MODEL)
        if bundle["weights"] != "IMAGENET1K_V2" or bundle["crop"] or bundle.get("feature_mode") != "resnet":
            raise ValueError("The handoff bundle does not describe the expected ResNet/SVM pipeline.")
        self.classifier = bundle["classifier"]
        self.device = choose_device(device)
        self.extractor, self.preprocess = load_extractor(self.device, resolve_weights_cache(weights_cache))

    def extract_features(self, images, batch_size=16):
        """Extract frozen 2,048-dimensional features from PIL images in order."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        images = list(images)
        if not images:
            return np.empty((0, 2048), dtype=np.float32)
        blocks = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = torch.stack([self.preprocess(im.convert("RGB"))
                                     for im in images[start:start + batch_size]]).to(self.device)
                blocks.append(self.extractor(batch).cpu().numpy())
        return np.concatenate(blocks)

    def predict_images(self, images, batch_size=16):
        """Return integer labels for PIL images (0 authentic, 1 counterfeit)."""
        X = self.extract_features(images, batch_size)
        return self.classifier.predict(X) if len(X) else np.empty(0, dtype=int)

    def predict_paths(self, paths, image_transform=None, batch_size=16):
        """Predict paths, optionally perturbing each RGB image in memory first.

        image_transform must accept and return a PIL image. It runs before
        ResNet preprocessing, so Task 3 can alter brightness/resolution/etc.
        Source files are never modified. Only one batch is held in memory.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        paths = list(paths)
        predictions = []
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as source:
                    image = source.convert("RGB")
                if image_transform is not None:
                    image = image_transform(image)
                    if not isinstance(image, Image.Image):
                        raise TypeError("image_transform must return a PIL image")
                images.append(image)
            predictions.append(self.predict_images(images, batch_size))
        return np.concatenate(predictions) if predictions else np.empty(0, dtype=int)
