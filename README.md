# Histopathology image generation with DDPM

Homework 3 implementation. The **only** training data source is the Histopathology class in the assigned [Kaggle dataset](https://www.kaggle.com/datasets/rushilprajapati/data-final), described in the handout as 5,179 files. The Kaggle dataset has six classes; the loader selects only paths within a `Histopathology` folder and refuses ambiguous multi-folder layouts. `download_data.py` downloads exactly `rushilprajapati/data-final` (the complete archive is about 2.5 GB). Data and outputs stay out of Git.

For a Kaggle Notebook workflow, follow [KAGGLE_ZH.md](KAGGLE_ZH.md). The dataset is mounted directly there, so the download step is skipped.

For an optional checkpoint-preserving EMA fine-tuning experiment, see [IMPROVE_ZH.md](IMPROVE_ZH.md).

## DataHub / JupyterLab

These commands assume a Linux terminal in JupyterLab. Choose a GPU-enabled PyTorch server if your DataHub offers one. Your university may name the image differently. Check GPU availability with `python -c "import torch; print(torch.cuda.is_available())"`.

The repository is private. Authenticate on DataHub with your own GitHub account before cloning:

```bash
gh auth login --hostname github.com --web
gh repo clone ashley-tech628/histology-ddpm
cd histology-ddpm
python -m pip install --user -r requirements.txt
python -c "import torch, torchvision, ignite; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python download_data.py
python train.py --data data --out runs/histology --epochs 50 --batch-size 32
python plot_losses.py
python sample.py --checkpoint runs/histology/last.pt --count 512 --batch-size 16
python evaluate.py --data data --generated runs/histology/generated --count 512
```

If `gh` is unavailable on DataHub, download this private repository as a ZIP from GitHub while signed in, upload it through JupyterLab, and extract it. If `torch` or `torchvision` is missing, install a **matching pair** according to the [official PyTorch selector](https://pytorch.org/get-started/locally/) for the DataHub CUDA version, then rerun the import check. If the Kaggle download asks for credentials, authenticate with your own Kaggle account on DataHub (`kagglehub.login()` in a Python cell); never commit a Kaggle token. Training on CPU is possible but slow. On an out-of-memory GPU, lower `--batch-size` to 8. Checkpoint resume: `python train.py --data data --out runs/histology --epochs 50 --batch-size 32 --resume runs/histology/last.pt`.

## Method and output

- Unconditional 64×64 RGB U-Net predicts Gaussian noise using 1,000-step DDPM training with a linear beta schedule. AdamW, learning rate 2e-4, gradient clipping 1.0, seed 42.
- Deterministic DDIM sampling with 50 steps; `sample.py` saves each image and `samples_grid.png`.
- Seeded 90/10 train/validation split. `evaluate.py` compares generated images with the held-out real set using the assigned [PyTorch-Ignite IS/FID tutorial](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/). Both image sets are resized with PIL bilinear interpolation to 299×299. Use the same 512 real and generated images by default. Ignite's default FID uses 1,000-dimensional Inception logits, so its values are not directly comparable to the common 2,048-dimensional FID implementation. Scores from small sets are noisy; report the sample count.
- The completed LaTeX report is `report/report.tex`: two full pages of body, with references alone on page three. Its measured logs, metrics, and figures are in `report/evidence/` and `report/figures/`. The repository includes the [official NeurIPS 2026 style file](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip). Run `cd report && pdflatex report.tex` twice, or upload the report folder to Overleaf. The report source records the 50-epoch baseline and 65-epoch EMA run from the Kaggle experiment. The baseline 100-step metrics were copied from the notebook output shared in chat and are labeled as such in the evidence file.

Before a full run, check the pipeline with `python train.py --data data --out runs/smoke --epochs 1 --batch-size 2 --max-batches 1 --workers 0`. A smoke-run metric is **not** the final result. Do not use `--max-batches` for the report.
