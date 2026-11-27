"""Compute IS and FID using the PyTorch-Ignite metrics from the assigned tutorial."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, random_split
from ignite.engine import Engine
from ignite.metrics import FID, InceptionScore

from ddpm.data import HistologyImages


def load_rgb(path: Path) -> torch.Tensor:
    # The linked Ignite tutorial resizes each image to 299x299 with PIL.
    import numpy as np

    with Image.open(path) as image:
        image = image.convert("RGB").resize((299, 299), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1) / 255


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--generated", type=Path, default=Path("runs/histology/generated"))
    p.add_argument("--out", type=Path, default=Path("runs/histology/metrics.json"))
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    dataset = HistologyImages(args.data)
    n_val = max(1, round(0.1 * len(dataset)))
    _, val_set = random_split(dataset, [len(dataset) - n_val, n_val],
                              generator=torch.Generator().manual_seed(args.seed))
    real_paths = [dataset.paths[i] for i in val_set.indices]
    fake_paths = sorted(args.generated.glob("*.png"))
    count = min(args.count, len(real_paths), len(fake_paths))
    if count < 2:
        raise ValueError("Need at least two held-out real and generated images")
    real_paths = real_paths[:count]
    fake_paths = fake_paths[:count]
    paired = list(zip(fake_paths, real_paths))

    def collate(batch):
        fake, real = zip(*batch)
        return torch.stack([load_rgb(p) for p in fake]), torch.stack([load_rgb(p) for p in real])

    loader = DataLoader(paired, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # This follows the assignment's Ignite tutorial: FID receives (fake, real),
    # while IS receives only fake via output_transform.
    evaluator = Engine(lambda engine, batch: (batch[0].to(device), batch[1].to(device)))
    FID(device=device).attach(evaluator, "fid")
    InceptionScore(device=device, output_transform=lambda output: output[0]).attach(evaluator, "is")
    metrics = evaluator.run(loader).metrics
    result = {"fid": float(metrics["fid"]), "is": float(metrics["is"]),
              "real_count": count, "generated_count": count,
              "real_split": "seeded held-out 10%", "seed": args.seed,
              "resize": "PIL bilinear to 299x299; RGB [0,1]", "metric_library": "pytorch-ignite"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
