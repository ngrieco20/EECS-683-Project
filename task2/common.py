"""Shared dataset, split, feature extraction, and scoring helpers."""

from pathlib import Path
import re
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torchvision.models import ResNet50_Weights, resnet50
from task2.crop import crop_chip

SEED = 42
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def chip_id(path):
    # Exactly the grouping rule used by Task 1.
    return re.sub(r"(\d+)[FB](?=-|$)", r"\1", path.stem, flags=re.IGNORECASE)


def load_dataset(directory):
    records = []
    for folder, label in (("Authentic", 0), ("Counterfeit", 1)):
        if not (directory / folder).is_dir():
            raise FileNotFoundError(directory / folder)
        for path in sorted((directory / folder).rglob("*")):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                records.append({"image_identifier": path.relative_to(directory).as_posix(),
                                "true_label": label, "chip_id": chip_id(path)})
    frame = pd.DataFrame(records)
    if frame.empty or frame.true_label.nunique() != 2:
        raise ValueError("The dataset must contain images in both classes.")
    return frame


def _relative_identifier(value):
    # Accept Task 1's 'dataset/Authentic/...' and portable 'Authentic/...'.
    parts = str(value).replace("\\", "/").split("/")
    for i, part in enumerate(parts):
        if part in ("Authentic", "Counterfeit"):
            return "/".join(parts[i:])
    raise ValueError(f"Unrecognized image identifier in split: {value}")


def prepare_split(frame, manifest=None):
    """Use an existing manifest or reproduce Task 1's first grouped fold."""
    frame = frame.copy()
    if manifest is not None:
        saved = pd.read_csv(manifest)
        required = {"image_identifier", "true_label", "chip_id", "split"}
        if not required.issubset(saved.columns):
            raise ValueError(f"Split file must contain {sorted(required)}")
        saved["image_identifier"] = saved.image_identifier.map(_relative_identifier)
        if saved.image_identifier.duplicated().any():
            raise ValueError("Duplicate images in split file.")
        if set(saved.image_identifier) != set(frame.image_identifier):
            raise ValueError("Split manifest and dataset do not contain exactly the same images.")
        saved = saved.set_index("image_identifier").loc[frame.image_identifier].reset_index()
        if not np.array_equal(saved.true_label, frame.true_label):
            raise ValueError("Split manifest labels disagree with the dataset folders.")
        if not np.array_equal(saved.chip_id, frame.chip_id):
            raise ValueError("Split manifest chip IDs disagree with Task 1's grouping rule.")
        frame["split"] = saved["split"].to_numpy()
    else:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        _, validation = next(splitter.split(frame, frame.true_label, frame.chip_id))
        frame["split"] = "train"
        frame.loc[validation, "split"] = "validation"
    if set(frame.split) != {"train", "validation"}:
        raise ValueError("Split must contain only train and validation, with both present.")
    train = np.flatnonzero(frame.split == "train")
    validation = np.flatnonzero(frame.split == "validation")
    if set(frame.iloc[train].chip_id) & set(frame.iloc[validation].chip_id):
        raise ValueError("A chip's views cross the training/validation boundary.")
    for indices in (train, validation):
        if frame.iloc[indices].true_label.nunique() != 2:
            raise ValueError("Both classes must appear in each split.")
    return frame, train, validation


def load_extractor(device, cache_dir):
    # Keep downloads local to Task 2; never write into Task 1's outputs.
    torch.hub.set_dir(str(cache_dir))
    weights = ResNet50_Weights.IMAGENET1K_V2
    if ResNet50_Weights.DEFAULT != weights:
        raise RuntimeError("Task 1's DEFAULT weights changed; verify the baseline weights first.")
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.requires_grad_(False)
    return model.to(device).eval(), weights.transforms()


def choose_device(requested):
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")


def features(paths, model, transform, device, crop=False, margin=0.18, batch_size=16):
    blocks = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            batch = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as source:
                    image = source.convert("RGB")
                    if crop:
                        image, _ = crop_chip(image, margin)
                    batch.append(transform(image))
            blocks.append(model(torch.stack(batch).to(device)).cpu().numpy())
            print(f"  {'cropped' if crop else 'original'}: {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
    return np.concatenate(blocks)


def score(y_true, predictions):
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {"Accuracy": accuracy_score(y_true, predictions),
            "Precision": precision_score(y_true, predictions, zero_division=0),
            "Recall": recall_score(y_true, predictions, zero_division=0),
            "F1": f1_score(y_true, predictions, zero_division=0),
            "True negatives": int(tn), "False positives": int(fp),
            "False negatives": int(fn), "True positives": int(tp)}


