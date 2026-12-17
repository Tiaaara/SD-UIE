"""Reproduce the SD-UIE row of the UIEB table with the released fold models (group five-fold, 256 x 256).

    python evaluate.py --uieb /path/to/UIEB

Each image is evaluated once, by the model of the fold that did not see it during training.
Expected (seed 0): PSNR 24.05, SSIM 0.913, CIEDE2000 7.78, LPIPS 0.102.
"""
import argparse

import numpy as np
import torch

from sd_uie.data import load_uieb, load_split
from sd_uie.metrics import metrics
from sd_uie.model import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--uieb', required=True, help='folder with raw-890/ and reference-890/')
    ap.add_argument('--split', default='data/folds_group5.json')
    ap.add_argument('--weights', default='weights/sd_uie_fold{}.pth')
    ap.add_argument('--no-lpips', action='store_true')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    X, Y, _ = load_uieb(a.uieb, 256)
    fold = load_split(a.split)
    t = lambda A: torch.from_numpy(A).permute(0, 3, 1, 2).float().div(255).to(dev)
    R = {}
    for f in range(5):
        m = load(a.weights.format(f), dev); te = np.where(fold == f)[0]; Rf = {}
        with torch.no_grad():
            for i in range(0, len(te), 16):
                b = te[i:i + 16]
                for k, v in metrics(m(t(X[b])), t(Y[b]), use_lpips=not a.no_lpips).items():
                    Rf.setdefault(k, []).extend(v)
        print(f'fold {f} ({len(te)} images): ' + ', '.join(f'{k} {np.mean(v):.4f}' for k, v in Rf.items()))
        for k, v in Rf.items():
            R.setdefault(k, []).extend(v)
    print(f'UIEB, all {len(X)} images: ' + ', '.join(f'{k} {np.mean(v):.4f}' for k, v in R.items()))


if __name__ == '__main__':
    main()
