import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=Path("runs/histology/losses.csv"))
    p.add_argument("--out", type=Path, default=Path("runs/histology/loss_curve.png"))
    args = p.parse_args()
    with args.csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No epochs in loss file")
    epochs = [int(r["epoch"]) for r in rows]
    plt.figure(figsize=(6.4, 3.6))
    for column, label in (("train_loss", "Training"), ("val_loss", "Validation")):
        plt.plot(epochs, [float(r[column]) for r in rows], label=label)
    plt.xlabel("Epoch")
    plt.ylabel("Noise-prediction MSE")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=180)


if __name__ == "__main__":
    main()
