"""Continue a trained DDPM with EMA weights, without changing the baseline run.

The generated ema.pt checkpoint is compatible with sample.py. last_training.pt
contains raw weights and optimizer state so an interrupted fine-tune can resume.
"""
import argparse
import copy
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from ddpm.data import HistologyImages
from ddpm.diffusion import Diffusion
from ddpm.model import UNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/histology/last.pt"))
    p.add_argument("--out", type=Path, default=Path("runs/histology_ema"))
    p.add_argument("--target-epoch", type=int, default=65,
                   help="Absolute epoch to reach; 65 adds 15 epochs to the 50-epoch baseline")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-batches", type=int, help="Smoke test only; omit for the real experiment")
    return p.parse_args()


def fixed_validation(model, diffusion, loader, device, seed, max_batches):
    """Hold validation timesteps/noise fixed across epochs for comparable loss."""
    cuda_devices = [torch.cuda.current_device()] if device == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        model.eval()
        total = count = 0
        with torch.no_grad():
            for i, images in enumerate(loader):
                if max_batches and i >= max_batches:
                    break
                images = images.to(device, non_blocking=True)
                loss = diffusion.training_loss(model, images)
                total += loss.item() * len(images)
                count += len(images)
    return total / count


def main():
    args = parse_args()
    if args.target_epoch < 1 or args.batch_size < 1 or not 0 < args.ema_decay < 1:
        raise ValueError("target-epoch and batch-size must be positive; EMA decay must be in (0,1)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    resume_path = args.out / "last_training.pt"
    source_path = resume_path if resume_path.exists() else args.checkpoint
    source = torch.load(source_path, map_location=device, weights_only=False)
    config = dict(source["config"])
    dataset = HistologyImages(args.data)
    if len(dataset) != config["image_count"]:
        raise ValueError("Image count differs from the original run; use the same dataset")
    seed = config["seed"]
    n_val = max(1, round(0.1 * len(dataset)))
    train_set, val_set = random_split(
        dataset, [len(dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(seed),
    )
    loader_args = dict(batch_size=args.batch_size, num_workers=args.workers,
                       pin_memory=(device == "cuda"))
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    model = UNet(config["base_channels"]).to(device)
    model.load_state_dict(source["raw_model"] if "raw_model" in source else source["model"])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if "ema_model" in source:
        ema.load_state_dict(source["ema_model"])
    diffusion = Diffusion(config["diffusion_steps"], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    optimizer.load_state_dict(source["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = args.learning_rate

    start_epoch = source["epoch"] + 1
    end_epoch = args.target_epoch
    if start_epoch > end_epoch:
        print(f"Already reached epoch {source['epoch']}; EMA checkpoint: {args.out / 'ema.pt'}")
        return
    log_path = args.out / "ema_losses.csv"
    if not log_path.exists() or "ema_model" not in source:
        with log_path.open("w", newline="") as file:
            csv.writer(file).writerow(["epoch", "train_loss", "ema_val_loss"])
    run_config = dict(config)
    run_config.update({"ema_decay": args.ema_decay, "fine_tune_learning_rate": args.learning_rate,
                       "source_checkpoint": str(source_path), "out": str(args.out)})
    (args.out / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        total = seen = 0
        for i, images in enumerate(train_loader):
            if args.max_batches and i >= args.max_batches:
                break
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = diffusion.training_loss(model, images)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                for ema_param, param in zip(ema.parameters(), model.parameters()):
                    ema_param.lerp_(param, 1 - args.ema_decay)
            total += loss.item() * len(images)
            seen += len(images)
        ema_val = fixed_validation(ema, diffusion, val_loader, device, seed + 10000, args.max_batches)
        train_loss = total / seen
        with log_path.open("a", newline="") as file:
            csv.writer(file).writerow([epoch, train_loss, ema_val])
        torch.save({"model": ema.state_dict(), "epoch": epoch, "config": run_config},
                   args.out / "ema.pt")
        torch.save({"raw_model": model.state_dict(), "ema_model": ema.state_dict(),
                    "optimizer": optimizer.state_dict(), "epoch": epoch, "config": run_config},
                   args.out / "last_training.pt")
        print(f"epoch {epoch}: train={train_loss:.5f}, fixed_ema_val={ema_val:.5f}", flush=True)
    print(f"EMA checkpoint: {args.out / 'ema.pt'}")


if __name__ == "__main__":
    main()
