from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torch


EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
DATASET_SLUG = "rushilprajapati/data-final"


def download_dataset(destination: Path) -> Path:
    import kagglehub

    destination.mkdir(parents=True, exist_ok=True)
    # KaggleHub downloads only the dataset named in the homework.
    return Path(kagglehub.dataset_download(DATASET_SLUG, output_dir=str(destination)))


def find_images(root: Path) -> list[Path]:
    all_paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not all_paths:
        raise FileNotFoundError(f"No image files under {root}; check the Kaggle download/extraction")
    # The Kaggle dataset has six classes. Select ONLY the assigned class.
    paths = [p for p in all_paths if any(
        "histopathology" in part.lower() for part in p.relative_to(root).parts[:-1]
    )]
    if paths:
        return paths
    # Also accept a --data path already pointing directly at the class images.
    if all(p.parent == root for p in all_paths) or "histopathology" in root.name.lower():
        return all_paths
    raise ValueError(
        f"Could not identify a Histopathology folder under {root}. "
        "Pass --data pointing to the Histopathology image folder; never train on all six classes."
    )


class HistologyImages(Dataset):
    def __init__(self, root: Path, size: int = 64):
        self.paths = find_images(root)
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            image = image.resize((self.size, self.size), Image.Resampling.BICUBIC)
            array = np.asarray(image, dtype=np.float32).copy() / 127.5 - 1
        return torch.from_numpy(array).permute(2, 0, 1)
