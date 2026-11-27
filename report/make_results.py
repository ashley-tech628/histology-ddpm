"""Insert measured values into the LaTeX report; refuses missing evidence."""
import csv
import json
from pathlib import Path


def main():
    run = Path("runs/histology")
    with (run / "losses.csv").open(newline="") as f:
        losses = list(csv.DictReader(f))
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if not losses or not (run / "loss_curve.png").is_file() or not (run / "samples_grid.png").is_file():
        raise RuntimeError("Finish training, plotting, sampling and evaluation first")
    values = {
        "Epochs": int(losses[-1]["epoch"]),
        "TrainLoss": f'{float(losses[-1]["train_loss"]):.4f}',
        "ValLoss": f'{float(losses[-1]["val_loss"]):.4f}',
        "FIDscore": f'{metrics["fid"]:.3f}',
        "ISscore": f'{metrics["is"]:.3f}',
        "EvalCount": metrics["real_count"],
        "ImageCount": config["image_count"],
        "TrainCount": config["train_count"],
        "ValCount": config["val_count"],
    }
    output = Path("report/results.tex")
    output.write_text("\n".join(f"\\newcommand{{\\{key}}}{{{value}}}" for key, value in values.items()) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
