"""Train an unconditional DDPM on the exact Kaggle dataset in the assignment."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from ddpm.data import DATASET_SLUG, HistologyImages, download_dataset
from ddpm.diffusion import Diffusion
from ddpm.model import UNet


def args_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--download", action="store_true", help="Download the assignment's Kaggle dataset to --data")
    p.add_argument("--out", type=Path, default=Path("runs/histology"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--diffusion-steps", type=int, default=1000)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=Path)
    p.add_argument("--max-batches", type=int, help="Quick smoke run only; omit for the report")
    return p.parse_args()


def main():
    args = args_parser()
    if args.epochs < 1 or args.batch_size < 1 or args.diffusion_steps < 2:
        raise ValueError("epochs, batch-size and diffusion-steps must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = download_dataset(args.data) if args.download else args.data
    dataset = HistologyImages(root)
    if len(dataset) < 2:
        raise ValueError("At least two images are required")
    n_val = max(1, round(0.1 * len(dataset)))
    train_set, val_set = random_split(dataset, [len(dataset) - n_val, n_val],
                                      generator=torch.Generator().manual_seed(args.seed))
    loader_args = dict(batch_size=args.batch_size, num_workers=args.workers,
                       pin_memory=(device == "cuda"))
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    model = UNet(args.base_channels).to(device)
    diffusion = Diffusion(args.diffusion_steps, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    args.out.mkdir(parents=True, exist_ok=True)
    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        config = checkpoint["config"]
        if config["base_channels"] != args.base_channels or config["diffusion_steps"] != args.diffusion_steps:
            raise ValueError("Resume model config must match --base-channels and --diffusion-steps")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
    config = vars(args).copy()
    config["data"] = str(root)
    config["out"] = str(args.out)
    config["resume"] = str(args.resume) if args.resume else None
    config["dataset_slug"] = DATASET_SLUG
    config["image_count"] = len(dataset)
    config["train_count"] = len(train_set)
    config["val_count"] = len(val_set)
    config["device"] = device
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Dataset: {DATASET_SLUG}; found {len(dataset)} images; train={len(train_set)}, validation={len(val_set)}; device={device}")
    loss_file = args.out / "losses.csv"
    if not args.resume:
        with loss_file.open("w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss"])
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total = seen = 0
        for batch_index, images in enumerate(train_loader):
            if args.max_batches and batch_index >= args.max_batches:
                break
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = diffusion.training_loss(model, images)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(images)
            seen += len(images)
        if not seen:
            raise ValueError("No training batches")
        model.eval()
        val_total = val_seen = 0
        with torch.no_grad():
            for batch_index, images in enumerate(val_loader):
                if args.max_batches and batch_index >= args.max_batches:
                    break
                images = images.to(device, non_blocking=True)
                loss = diffusion.training_loss(model, images)
                val_total += loss.item() * len(images)
                val_seen += len(images)
        train_loss, val_loss = total / seen, val_total / val_seen
        with loss_file.open("a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss])
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "config": config}, args.out / "last.pt")
        print(f"epoch {epoch}/{args.epochs}: train={train_loss:.5f}, val={val_loss:.5f}", flush=True)
    print(f"Saved checkpoint and losses in {args.out}")


if __name__ == "__main__":
    main()
