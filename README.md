# SD-UIE: A Lightweight Style-Decoupled Colour Operator for Real-Time Underwater Image Enhancement

**A 22K-parameter network that predicts sixty parameters per image.**

<p align="center"><img src="assets/method.jpg" width="100%"></p>

Paired UIE datasets have references of differing colour style, and much of the error that remains on UIEB comes from this style rather than from limited model capacity. SD-UIE is built around this finding:

- **Small parameter set.** The network looks only at a 128 × 128 thumbnail and predicts **60 parameters per image** for two modules. **Colour cast correction (CCC)** is a 3 × 3 colour matrix with a bias, and **contrast enhancement curves (CEC)** are three monotone tone curves. Both are applied to the full-resolution image, so the network cost does not grow with image size.
- **Style-decoupled training.** The operator is conditioned on a **six-number style code** (per-channel mean and standard deviation). During training the style code is computed from the reference, and a small style head learns to predict it from the input, so at test time no reference is needed.
- **Fast and stable.** The operator is global and pointwise, so it adds no blur or artefacts and works at any resolution.

## Results

All learned methods were retrained from scratch on the same **leak-free group five-fold split** of UIEB (890 pairs; duplicate and near-duplicate scenes are never split across folds). LSUI is zero-shot (1,000 pairs with the UIEB overlap removed), averaged over the five UIEB fold models. Metrics are computed at 256 × 256 on 8-bit outputs.

| Method | Params | GMACs | UIEB PSNR ↑ | SSIM ↑ | ΔE₀₀ ↓ | LPIPS ↓ | LSUI PSNR ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SD-UIE (ours)** | 22.1K | **0.0055** | **24.05 ± 0.00** | 0.913 ± 0.000 | 7.79 ± 0.01 | **0.102 ± 0.000** | **22.18 ± 0.07** |
| NU2Net | 3.15M | 10.38 | 23.86 ± 0.01 | **0.917 ± 0.000** | **7.72 ± 0.00** | 0.109 ± 0.000 | 21.86 ± 0.06 |
| UIEC²-Net | 535.0K | 25.96 | 23.38 ± 0.09 | 0.901 ± 0.002 | 8.45 ± 0.11 | 0.116 ± 0.003 | 21.51 ± 0.14 |
| PIC-UIE | 9.5K | 0.050 | 23.01 ± 0.04 | 0.911 ± 0.000 | 8.75 ± 0.03 | 0.113 ± 0.001 | 21.06 ± 0.01 |
| FA⁺Net | 9.0K | 0.560 | 22.06 ± 0.13 | 0.896 ± 0.004 | 10.05 ± 0.15 | 0.136 ± 0.005 | 20.44 ± 0.16 |
| 3D-LUT | 593.5K | 0.073 | 19.99 ± 0.03 | 0.854 ± 0.000 | 11.42 ± 0.03 | 0.198 ± 0.000 | 19.57 ± 0.01 |
| Shallow-UWnet | 219.5K | 21.63 | 19.03 ± 0.01 | 0.863 ± 0.000 | 12.56 ± 0.02 | 0.203 ± 0.000 | 20.02 ± 0.02 |
| Zero-DCE | 79.4K | 5.19 | 18.98 ± 0.02 | 0.847 ± 0.001 | 12.41 ± 0.02 | 0.226 ± 0.001 | 20.13 ± 0.06 |
| UWCNN | 40.0K | 2.61 | 18.24 ± 0.34 | 0.824 ± 0.008 | 14.36 ± 0.46 | 0.221 ± 0.008 | 19.30 ± 0.45 |

PSNR, SSIM, ΔE₀₀ and LPIPS are the mean ± standard deviation over three training seeds (0, 1 and 2), as in the paper.

- **UIEB:**
  - SD-UIE has the highest PSNR and the lowest LPIPS. The difference to NU2Net is not significant (Wilcoxon, Holm-corrected p = 0.91), with 143× fewer parameters for SD-UIE.
  - SD-UIE is significantly better than the other seven retrained methods.
- **LSUI (zero-shot):** SD-UIE is the best method on all four metrics and significantly better than every baseline.
- **Speed (NVIDIA T4):** 6.0 ms per 1080p frame; 98 FPS in the full 1080p video pipeline.

<p align="center"><img src="assets/qualitative.png" width="100%"></p>

The result tables of the paper (Tables 1–6) are in [`results/`](results/), together with the per-image results of the released SD-UIE models (seed 0).

## Installation

```bash
git clone https://github.com/Tiaaara/SD-UIE.git
cd SD-UIE
pip install -r requirements.txt
```

Pretrained weights are included in [`weights/`](weights/): one model per fold of the group split (training seed 0), 96 KB each.

## Enhance your own images or video

```bash
python enhance.py photo.jpg                          # -> photo_sduie.png
python enhance.py my_folder/ -o enhanced/            # every image in a folder
python enhance.py dive.mp4 -o dive_sduie.mp4         # a video, frame by frame
```

Runs on CPU or GPU, at any resolution.

### Python API

```python
import torch
from sd_uie.model import load

model = load('weights/sd_uie_fold0.pth')               # 22,066 parameters
x = torch.rand(1, 3, 1080, 1920)                       # RGB in [0, 1], any size
with torch.no_grad():
    y = model(x)                                       # style code predicted by the style head
```

[`sd_uie/fast.py`](sd_uie/fast.py) is a deployment version for uint8 frames. It applies the colour matrix and stores each tone curve as a 4,096-entry lookup table. Its outputs differ from the reference implementation by at most 2/255.

## Reproducing the paper

Download [UIEB](https://li-chongyi.github.io/proj_benchmark.html) so that the folder contains `raw-890/` and `reference-890/`.

**Evaluate the released fold models.** Each image is tested once, by the model of the fold that did not see it:

```bash
python evaluate.py --uieb /path/to/UIEB
# UIEB, all 890 images: psnr 24.05, ssim 0.913, de00 7.78, lpips 0.102
```

These are the values of seed 0. The table above averages three seeds.

**Train.** Each fold takes about 2 minutes on a T4 GPU:

```bash
python train.py --uieb /path/to/UIEB --fold all --seed 0     # the five fold models; the paper uses seeds 0, 1 and 2
python train.py --uieb /path/to/UIEB --fold none             # one model on all 890 images, for deployment
```

**The split.** [`data/folds_group5.json`](data/folds_group5.json) holds the fold of every UIEB image, in sorted file-name order, plus the duplicate groups. `sd_uie.data.make_group_split` rebuilds it from the raw files.

### Training settings

| Setting | Value |
|---|---|
| Epochs | 60 |
| Optimizer | AdamW, learning rate 2 × 10⁻³, weight decay 10⁻⁴, one-cycle schedule |
| Batch | 16 images at 128 × 128 |
| Augmentation | flips, random crops, exposure jitter of ±10% |
| Weights | exponential moving average, 0.995 |

The loss trains the operator with both the reference style code and the predicted style code, and regresses the predicted style code onto the reference one:

`L = ℓ(P(x, s*), y) + ℓ(P(x, ŝ), y) + ‖ŝ − s*‖₁`, where `ℓ = L1 + 0.2 (1 − SSIM)` and `‖·‖₁` is the mean absolute difference.

At test time only the predicted style code ŝ is used; the reference is never seen.
