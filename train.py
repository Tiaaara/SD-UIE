"""Train SD-UIE on UIEB (paper settings: 60 epochs, AdamW 2e-3, one-cycle, batch 16, 128 x 128 crops, EMA 0.995).

    python train.py --uieb /path/to/UIEB --fold 0            # one fold of the group split (paper protocol)
    python train.py --uieb /path/to/UIEB --fold all          # all five folds
    python train.py --uieb /path/to/UIEB --fold none         # all 890 images (for deployment)

Takes about 2 minutes per fold on a T4 GPU. Each fold model is evaluated on its held-out images.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sd_uie.data import load_uieb, load_split
from sd_uie.metrics import metrics, ssim
from sd_uie.model import SDUIE, style_code


def loss_fn(P, y):
    return (P - y).abs().mean() + 0.2 * (1 - ssim(P, y)).mean()


def augment(x, y, TR):
    if np.random.rand() < .5:
        x, y = x.flip(3), y.flip(3)
    if np.random.rand() < .3:
        x, y = x.flip(2), y.flip(2)
    if np.random.rand() < .5:
        s = int(TR * np.random.uniform(.7, .95)); i, j = np.random.randint(0, TR - s + 1, 2)
        x = F.interpolate(x[:, :, i:i + s, j:j + s], size=(TR, TR), mode='bilinear', align_corners=False)
        y = F.interpolate(y[:, :, i:i + s, j:j + s], size=(TR, TR), mode='bilinear', align_corners=False)
    return x, y


def train(Xt, Yt, tr, dev, seed=0, epochs=60, bs=16, lr=2e-3, TR=128):
    torch.manual_seed(seed); np.random.seed(seed)
    rs = lambda T: torch.cat([F.interpolate(T[i:i + 64], size=(TR, TR), mode='bilinear', align_corners=False,
                                            antialias=True) for i in range(0, len(T), 64)])
    Xs, Ys = rs(Xt), rs(Yt)
    model = SDUIE().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (len(tr) // bs), pct_start=0.05)
    ema = [p.detach().clone() for p in model.parameters()]
    for e in range(epochs):
        rp = np.random.permutation(tr)
        for i in range(0, len(rp) - bs + 1, bs):
            b = rp[i:i + bs]
            x, y = augment(Xs[b], Ys[b], TR)
            x = (x * torch.empty(len(x), 1, 1, 1, device=dev).uniform_(.9, 1.1)).clamp(0, 1)   # exposure jitter
            h = model.encode(x); st = style_code(y); sp = model.predict_style(h)
            # reference style code + predicted style code (used at test time) + style code regression
            loss = loss_fn(model.apply(x, h, st), y) + loss_fn(model.apply(x, h, sp), y) + (sp - st).abs().mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            with torch.no_grad():
                for p, q in zip(model.parameters(), ema):
                    q.mul_(0.995).add_(p.detach(), alpha=0.005)
        if (e + 1) % 10 == 0:
            print(f'  epoch {e + 1}/{epochs}  loss {loss.item():.4f}', flush=True)
    with torch.no_grad():
        for p, q in zip(model.parameters(), ema):
            p.copy_(q)
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--uieb', required=True, help='folder with raw-890/ and reference-890/')
    ap.add_argument('--fold', default='0', help="0-4, 'all' or 'none'")
    ap.add_argument('--split', default='data/folds_group5.json')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--out', default='checkpoints')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    Path(a.out).mkdir(exist_ok=True)
    X, Y, _ = load_uieb(a.uieb, 256, cache=Path(a.out) / 'uieb256.npz')
    t = lambda A: torch.from_numpy(A).permute(0, 3, 1, 2).float().div(255).to(dev)
    Xt, Yt = t(X), t(Y)
    fold = load_split(a.split)
    folds = range(5) if a.fold == 'all' else [None] if a.fold == 'none' else [int(a.fold)]
    for f in folds:
        tr = np.arange(len(X)) if f is None else np.where(fold != f)[0]
        print(f'fold {f}: {len(tr)} training images, device {dev}', flush=True)
        m = train(Xt, Yt, tr, dev, a.seed, a.epochs)
        name = 'sd_uie_all.pth' if f is None else f'sd_uie_fold{f}_s{a.seed}.pth'
        torch.save(m.state_dict(), Path(a.out) / name)
        if f is not None:
            te = np.where(fold == f)[0]; R = {k: [] for k in ('psnr', 'ssim', 'de00')}
            with torch.no_grad():
                for i in range(0, len(te), 16):
                    for k, v in metrics(m(Xt[te[i:i + 16]]), Yt[te[i:i + 16]], use_lpips=False).items():
                        R[k] += v
            res = {k: float(np.mean(v)) for k, v in R.items()}
            print(f'fold {f} test ({len(te)} images): ' + ', '.join(f'{k} {v:.4f}' for k, v in res.items()), flush=True)
            json.dump(dict(fold=f, seed=a.seed, idx=te.tolist(), **R), open(Path(a.out) / f'res_fold{f}_s{a.seed}.json', 'w'))


if __name__ == '__main__':
    main()
