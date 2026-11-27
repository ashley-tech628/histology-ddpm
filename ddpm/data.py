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
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise FileNotFoundError(f"No image files under {root}; check the Kaggle download/extraction")
    return paths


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
