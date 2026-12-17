# SD-UIE: A Lightweight Style-Decoupled Colour Operator for Real-Time Underwater Image Enhancement

**A 22K-parameter network that predicts sixty numbers per image and runs on 1080p video at 98 FPS.**

<p align="center"><img src="assets/method.png" width="100%"></p>

Paired UIE datasets have references of differing colour style, and much of the error that remains on UIEB comes from this style rather than from limited model capacity. SD-UIE is built around this finding:

- **Small parameter set.** The network looks only at a 128 × 128 thumbnail and predicts **60 numbers per image**: a 3 × 3 colour matrix, a bias and three monotone tone curves. These are applied to the full-resolution image, so the network cost does not grow with image size.
- **Style-decoupled training.** The operator is conditioned on a **six-number style code** (per-channel mean and standard deviation). During training the style code is computed from the reference, and a small style head learns to predict it from the input, so at test time no reference is needed.
- **Fast and stable.** The operator is global and pointwise, so it adds no blur or artefacts and works at any resolution.

## Results

All learned methods were retrained from scratch on the same **leak-free group five-fold split** of UIEB (890 pairs; duplicate and near-duplicate scenes are never split across folds). LSUI is zero-shot (1,000 pairs with the UIEB overlap removed), averaged over the five UIEB fold models. Metrics are computed at 256 × 256 on 8-bit outputs.

| Method | Params | GMACs | UIEB PSNR ↑ | SSIM ↑ | ΔE₀₀ ↓ | LPIPS ↓ | LSUI PSNR ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SD-UIE (ours)** | **22,066** | **0.0055** | **24.05** | 0.913 | 7.78 | **0.102** | **22.26** |
| NU2Net | 3,145,923 | 10.38 | 23.86 | **0.916** | **7.72** | 0.110 | 21.89 |
| UIEC²-Net | 534,962 | 25.96 | 23.46 | 0.902 | 8.46 | 0.115 | 21.64 |
| PIC-UIE | 9,486 | 0.050 | 22.97 | 0.910 | 8.78 | 0.114 | 21.07 |
| FA⁺Net | 8,990 | 0.560 | 22.22 | 0.900 | 9.88 | 0.130 | 20.60 |
| 3D-LUT | 593,484 | 0.073 | 20.02 | 0.854 | 11.39 | 0.198 | 19.58 |
| Shallow-UWnet | 219,456 | 21.63 | 19.05 | 0.864 | 12.54 | 0.202 | 20.05 |
| Zero-DCE | 79,416 | 5.19 | 18.97 | 0.846 | 12.43 | 0.226 | 20.11 |
| UWCNN | 39,972 | 2.61 | 18.56 | 0.833 | 13.93 | 0.215 | 19.62 |

All methods are trained and evaluated with the same random seed (0), as in the paper.

- **UIEB:**
  - SD-UIE has the highest PSNR and the lowest LPIPS. The difference to NU2Net is not significant (Wilcoxon, Holm-corrected p = 0.66), with 143× fewer parameters for SD-UIE.
  - SD-UIE is significantly better than the other seven retrained methods.
- **LSUI (zero-shot):** SD-UIE is the best method on all four metrics and significantly better than every baseline.
- **Speed (NVIDIA T4):** 6.0 ms per 1080p frame; 98 FPS in the full 1080p video pipeline.

<p align="center"><img src="assets/qualitative.png" width="100%"></p>

All tables of the paper, including per-image results for the statistical tests, are in [`results/`](results/).

## Installation

```bash
git clone https://github.com/Tiaaara/SD-UIE.git
cd SD-UIE
pip install -r requirements.txt
```

Pretrained weights are included in [`weights/`](weights/): one model per fold of the group split, 96 KB each.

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

**Train.** Each fold takes about 2 minutes on a T4 GPU:

```bash
python train.py --uieb /path/to/UIEB --fold all              # the five fold models (paper protocol)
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

`L = ℓ(P(x, s*), y) + ℓ(P(x, ŝ), y) + ‖ŝ − s*‖₁`, where `ℓ = L1 + 0.2 (1 − SSIM)`.

At test time only the predicted style code ŝ is used; the reference is never seen.

## Repository layout

```
sd_uie/model.py     SD-UIE network (encoder, style head, colour operator)
sd_uie/fast.py      uint8 / lookup-table deployment implementation
sd_uie/data.py      UIEB loading and the group five-fold split
sd_uie/metrics.py   PSNR, SSIM, CIEDE2000, LPIPS as used in the paper
enhance.py          enhance images, folders or videos
evaluate.py         reproduce the UIEB results with the released weights
train.py            training
weights/            five fold models
data/               group five-fold split of UIEB
results/            result tables of the paper, per-image SD-UIE results
```

## Citation

```bibtex
@article{sduie2026,
  title   = {SD-UIE: A Lightweight Style-Decoupled Colour Operator for Real-Time Underwater Image Enhancement},
  journal = {International Journal of Intelligent Engineering and Systems},
  year    = {2026},
  note    = {under review}
}
```

## License

The code is released under the MIT License. UIEB, LSUI and DUO are subject to their own licenses and are not redistributed here.
