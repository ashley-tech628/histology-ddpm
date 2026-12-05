# Histopathology Image Generation with DDPM

An unconditional denoising diffusion model trained on the **Histopathology** class of the [dataset specified in Homework 3](https://www.kaggle.com/datasets/rushilprajapati/data-final). The project includes the training and sampling implementation, measured experiment logs, generated examples, and a NeurIPS-format [report (PDF)](report/report.pdf) with [LaTeX source](report/report.tex).

## Results

All rows use **512 generated images** and the same **512 held-out real images**. Images are resized to 299 × 299 with PIL bilinear interpolation before evaluation with PyTorch-Ignite's Inception-v3 metrics.

| Checkpoint | DDIM steps | Ignite FID ↓ | IS ↑ | Recorded metrics |
| --- | ---: | ---: | ---: | --- |
| Epoch 50, raw weights | 50 | 0.0851 | **1.7645** | [JSON](report/evidence/baseline_50_metrics.json) |
| Epoch 50, raw weights | 100 | 0.0682 | 1.6130 | [JSON](report/evidence/baseline_100_metrics.json) |
| Epoch 65, EMA weights | 100 | **0.0507** | 1.6669 | [JSON](report/evidence/ema_100_metrics.json) |

At a fixed 100 sampling steps, the EMA checkpoint reduces FID by **25.6%** and raises IS by **3.3%** relative to the epoch-50 checkpoint. The 50-step baseline has the highest IS, so the metrics do not rank all three settings identically. The 100-step baseline result was transcribed from the Kaggle notebook output; the other metric JSON files, logs, and figure assets came from the saved experiment bundle.

![Training and validation loss curves for the 50-epoch baseline and 15-epoch EMA fine-tune](report/figures/loss_curves.png)

*Noise-prediction MSE. The EMA phase evaluates averaged weights with fixed validation noise; the baseline uses raw weights and newly sampled validation noise. Their absolute loss levels are not a controlled before-and-after comparison.*

![Sixteen uncurated 64-by-64 histopathology samples from the epoch-65 EMA checkpoint](report/figures/ema_samples_grid.png)

*The first 16 generated images from the EMA checkpoint, sampled with 100 deterministic DDIM steps. No samples were selected by visual quality.*

## Experimental protocol

| Component | Configuration |
| --- | --- |
| Data | Only `Histopathology` from `rushilprajapati/data-final`; 5,179 RGB images |
| Split | Seed 42; 4,661 train / 518 held-out (90/10) |
| Preprocessing | Bicubic resize to 64 × 64, then map pixels to [-1, 1] |
| Denoiser | Three-resolution U-Net; widths 64/128/256; residual blocks, sinusoidal time embeddings, 4-head bottleneck attention |
| Forward process | 1,000 steps; linear β from 0.0001 to 0.02 |
| Base training | AdamW, 50 epochs, batch size 16, learning rate 2 × 10⁻⁴, gradient clipping at norm 1 |
| Fine-tuning | Epochs 51–65 from the base checkpoint, batch size 16, learning rate 5 × 10⁻⁵, EMA decay 0.999 |
| Generation | Deterministic DDIM, 50 or 100 steps; 64 × 64 RGB output |

The forward marginal allows a uniformly sampled timestep to be trained in one network call:

$$x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\qquad
\epsilon\sim\mathcal N(0,I),\qquad
\mathcal L=\mathbb E\|\epsilon_\theta(x_t,t)-\epsilon\|_2^2.$$

The U-Net predicts added noise, not a pathology label. Its three strided convolutions reduce the spatial grid from 64 × 64 to 8 × 8; skip connections and nearest-neighbor upsampling restore resolution. During fine-tuning, EMA parameters are updated after every optimizer step:

$$\theta_{\mathrm{EMA}}\leftarrow 0.999\,\theta_{\mathrm{EMA}}+0.001\,\theta.$$

Sampling estimates the clean image from the noise prediction, clips it to [-1, 1], then applies the deterministic DDIM update at the previous selected timestep. This lets the 50- and 100-step experiments use the same trained weights. See [`ddpm/diffusion.py`](ddpm/diffusion.py) and the [full report](report/report.pdf) for the exact update and experimental analysis.

## How to reproduce

The [Kaggle Notebook guide](KAGGLE_ZH.md) explains how to attach the assignment dataset and this repository as inputs, select a GPU, and run the pipeline. The code expects a path to the **Histopathology class directory**; it does not train on the other classes in the Kaggle collection. The experiment stages are:

1. `train.py` — train the 50-epoch DDPM and save `last.pt` and `losses.csv`.
2. `finetune_ema.py` — continue to epoch 65 with EMA, saving `ema.pt` and `ema_losses.csv`.
3. `sample.py` — generate 512 images with `--sample-steps 100` from `ema.pt`.
4. `evaluate.py` — compute IS and FID against 512 held-out images; `plot_losses.py` produces the baseline loss figure.

Python dependencies are listed in [`requirements.txt`](requirements.txt); install a compatible PyTorch/torchvision pair for the GPU runtime. The dataset and model checkpoints are excluded from Git. The compact [evidence folder](report/evidence/) contains the recorded config, CSV losses, and JSON metrics used for the report.

## Metric interpretation and limitations

The assignment's [PyTorch-Ignite evaluation procedure](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/) uses an ImageNet-trained Inception-v3 model. [Ignite's default FID](https://docs.pytorch.org/ignite/generated/ignite.metrics.FID.html) uses **1,000-dimensional output logits**, so these values must not be compared directly with the common 2,048-feature FID. With 512 images, the sample covariance in that feature space has rank at most 511, and one run does not establish a confidence interval. IS uses only generated images and ImageNet categories, which may not reflect medically meaningful morphology. The 64 × 64 samples are research outputs and are not suitable for diagnosis.

## Repository map

| Path | Purpose |
| --- | --- |
| [`ddpm/`](ddpm/) | Dataset selection, U-Net, forward diffusion, and DDIM sampler |
| [`train.py`](train.py), [`finetune_ema.py`](finetune_ema.py) | Base training and checkpoint-preserving EMA fine-tuning |
| [`sample.py`](sample.py), [`evaluate.py`](evaluate.py) | Generate images and compute Ignite FID/IS |
| [`report/`](report/) | Final PDF, LaTeX source, figures, and measured evidence |
| [`KAGGLE_ZH.md`](KAGGLE_ZH.md) | Step-by-step Kaggle Notebook instructions (Chinese) |

The implementation follows the DDPM formulation of [Ho et al. (2020)](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html) and the deterministic DDIM sampler of [Song et al. (2021)](https://arxiv.org/abs/2010.02502).
