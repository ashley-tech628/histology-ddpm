"""Generate individual images and a contact sheet from a trained checkpoint."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ddpm.diffusion import Diffusion
from ddpm.model import UNet


def load_model(path: Path, device: str):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config = ckpt["config"]
    model = UNet(config["base_channels"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), Diffusion(config["diffusion_steps"], device)


def save_images(images, output: Path, start: int = 0):
    output.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images):
        array = ((image.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
        Image.fromarray(array).save(output / f"{start + index:05d}.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=Path("runs/histology/last.pt"))
    p.add_argument("--out", type=Path, default=Path("runs/histology/generated"))
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--sample-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()
    if args.count < 1 or args.batch_size < 1:
        raise ValueError("count and batch-size must be positive")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, diffusion = load_model(args.checkpoint, device)
    for start in range(0, args.count, args.batch_size):
        n = min(args.batch_size, args.count - start)
        images = diffusion.sample(model, n, sample_steps=args.sample_steps, seed=args.seed + start)
        save_images(images, args.out, start)
        print(f"Generated {start + n}/{args.count}", flush=True)
    paths = sorted(args.out.glob("*.png"))[:16]
    sheet = Image.new("RGB", (4 * 64, 4 * 64), "white")
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            sheet.paste(im, ((i % 4) * 64, (i // 4) * 64))
    sheet.save(args.out.parent / "samples_grid.png")


if __name__ == "__main__":
    main()
