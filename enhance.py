"""Enhance underwater images or a video with SD-UIE (CPU or GPU, any resolution).

    python enhance.py input.jpg                              # automatic style
    python enhance.py folder/ -o out/                        # a whole folder
    python enhance.py dive.mp4 -o dive_enhanced.mp4          # a video, frame by frame

The style code is predicted from the input by the style head; no reference is needed.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from sd_uie.model import load

HERE = Path(__file__).parent
IMG = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
VID = ('.mp4', '.avi', '.mov', '.mkv')


@torch.no_grad()
def enhance(model, rgb, dev):
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(dev)
    y = model(x)
    return (y[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input')
    ap.add_argument('-o', '--output', default=None)
    ap.add_argument('-w', '--weights', default=str(HERE / 'weights' / 'sd_uie_fold0.pth'))
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    dev = 'cpu' if a.cpu or not torch.cuda.is_available() else 'cuda'
    model = load(a.weights, dev)
    src = Path(a.input)

    if src.suffix.lower() in VID:
        out = a.output or str(src.with_name(src.stem + '_sduie.mp4'))
        cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS) or 30
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        wr = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H)); n = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            wr.write(cv2.cvtColor(enhance(model, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), dev), cv2.COLOR_RGB2BGR)); n += 1
        wr.release(); print(f'{n} frames -> {out}')
        return

    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG) if src.is_dir() else [src]
    if src.is_dir() or len(files) > 1:
        od = Path(a.output or 'enhanced'); od.mkdir(parents=True, exist_ok=True)
        outs = [od / (p.stem + '.png') for p in files]
    else:
        outs = [Path(a.output or src.with_name(src.stem + '_sduie.png'))]
    for p, o in zip(files, outs):
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        cv2.imwrite(str(o), cv2.cvtColor(enhance(model, rgb, dev), cv2.COLOR_RGB2BGR))
        print(p.name, '->', o)


if __name__ == '__main__':
    main()
