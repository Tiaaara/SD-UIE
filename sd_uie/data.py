"""UIEB loading and the leak-free group five-fold split used in the paper."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

EXT = ('.png', '.jpg', '.jpeg', '.bmp')


def imread(p, size=None):
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    if size:
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_LANCZOS4)
    return im


def load_uieb(root, size=256, cache=None):
    """Returns X, Y (N,size,size,3 uint8) and the file stems, sorted by name.
    root must contain raw-890/ and reference-890/ (the official UIEB release)."""
    if cache and Path(cache).exists():
        z = np.load(cache)
        return z['X'], z['Y'], [str(s) for s in z['S']]
    X, Y, S = [], [], []
    for f in sorted(Path(root, 'raw-890').iterdir()):
        if f.suffix.lower() not in EXT:
            continue
        r = next(iter(Path(root, 'reference-890').glob(f.stem + '.*')), None)
        if r is None:
            continue
        X.append(imread(f, size)); Y.append(imread(r, size)); S.append(f.stem)
    X, Y = np.stack(X), np.stack(Y)
    if cache:
        np.savez_compressed(cache, X=X, Y=Y, S=np.array(S))
    return X, Y, S


def make_group_split(root, X, stems, k=5, seed=2024, thr=0.9):
    """Images whose raw files are byte-identical, or whose 32x32 grayscale thumbnails have a normalised
    correlation above thr, form one group; whole groups are assigned to folds (largest first, to the
    lightest fold). Reproduces data/folds_group5.json."""
    N = len(X)
    parent = list(range(N))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    md5 = {}
    for i, s in enumerate(stems):
        h = hashlib.md5(cv2.imread(str(next(Path(root, 'raw-890').glob(s + '.*')))).tobytes()).hexdigest()
        if h in md5:
            parent[find(i)] = find(md5[h])
        else:
            md5[h] = i
    g = np.stack([cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).ravel()
                  for x in X]).astype(np.float64)
    g -= g.mean(1, keepdims=True)
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
    C = g @ g.T
    np.fill_diagonal(C, 0)
    for a, b in np.argwhere(np.triu(C > thr)):
        parent[find(a)] = find(b)
    groups = {}
    for i in range(N):
        groups.setdefault(find(i), []).append(i)
    G = list(groups.values())
    np.random.default_rng(seed).shuffle(G)
    G.sort(key=len, reverse=True)
    fold, load = np.empty(N, int), [0] * k
    for gg in G:
        j = int(np.argmin(load)); fold[gg] = j; load[j] += len(gg)
    return {'fold': fold.tolist(), 'groups': [gg for gg in G if len(gg) > 1]}


def load_split(path):
    s = json.load(open(path))
    fold = np.array(s['fold'])
    for gg in s['groups']:
        assert len(set(fold[gg])) == 1, 'a duplicate group is split across folds'
    return fold
