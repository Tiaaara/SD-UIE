"""SD-UIE: a lightweight style-decoupled colour operator for underwater image enhancement.

The network looks only at a 128 x 128 thumbnail and predicts 60 parameters per image:
a 3 x 3 colour matrix with a bias (12, colour cast correction, CCC) and three monotone
16-segment tone curves (48, contrast enhancement curves, CEC).
These are applied to the full-resolution frame, so the cost of the network does not
grow with the image size. The look of the result is controlled by a six-number
style code (per-channel mean and standard deviation of the desired output), which
is predicted from the input by default and can be replaced by the user.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def priors(x):
    """Red-channel compensation followed by gray-world balance (the second input of the encoder)."""
    m = x.mean((2, 3), keepdim=True)
    r = x[:, :1] + (m[:, 1:2] - m[:, :1]) * (1 - x[:, :1]) * x[:, 1:2]
    xc = torch.cat([r.clamp(0, 1), x[:, 1:]], 1)
    return (xc * (xc.mean((1, 2, 3), keepdim=True) / (xc.mean((2, 3), keepdim=True) + 1e-4))).clamp(0, 1)


def stats(x):
    """15 global colour statistics: channel mean, std and 1/50/99 % quantiles."""
    f = x.flatten(2)
    q = torch.quantile(f, torch.tensor([0.01, 0.5, 0.99], device=x.device), dim=2).permute(1, 2, 0).flatten(1)
    return torch.cat([f.mean(2), f.std(2), q], 1)


def dsconv(i, o, s):
    return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.Conv2d(i, o, 1, bias=False),
                         nn.GroupNorm(4, o), nn.GELU())


def style_code(y, n=6):
    """Style code of an image y in [0,1]: n=6 -> channel means and channel standard deviations."""
    if n == 1:
        return y.mean((1, 2, 3))[:, None]
    if n == 3:
        return y.mean((2, 3))
    return torch.cat([y.mean((2, 3)), y.std((2, 3))], 1)


class SDUIE(nn.Module):
    """SD-UIE. Default configuration (ns=6, pred='small', width=1) has 22,066 parameters."""

    def __init__(s, ns=6, pred='small', width=1, K=16, thumb=128):
        super().__init__()
        s.ns, s.pred, s.K, s.thumb = ns, pred, K, thumb
        c = [int(v * width) for v in (16, 32, 48, 64)]
        s.enc = nn.Sequential(nn.Conv2d(6, c[0], 3, 2, 1), nn.GELU(),
                              dsconv(c[0], c[1], 2), dsconv(c[1], c[2], 2), dsconv(c[2], c[3], 2))
        nh = c[3] + 15
        s.head = nn.Sequential(nn.Linear(nh + ns, c[3]), nn.GELU(), nn.Linear(c[3], 12 + 3 * K))
        nn.init.zeros_(s.head[-1].weight)
        nn.init.zeros_(s.head[-1].bias)            # identity operator at initialisation
        if pred == 'small':
            s.sp = nn.Sequential(nn.Linear(nh, 64), nn.GELU(), nn.Linear(64, ns))

    def encode(s, x):
        th = F.interpolate(x, size=(s.thumb, s.thumb), mode='bilinear', align_corners=False, antialias=True)
        return torch.cat([s.enc(torch.cat([th, priors(th)], 1)).mean((2, 3)), stats(th)], 1)

    def predict_style(s, h, feat=None):
        return s.sp(h)

    def apply(s, x, h, sty):
        B = x.size(0)
        g = s.head(torch.cat([h, sty], 1) if s.ns else h)
        P = torch.einsum('bij,bjhw->bihw', torch.eye(3, device=x.device) + g[:, :9].view(B, 3, 3), x) \
            + g[:, 9:12].view(B, 3, 1, 1)
        inc = torch.softmax(g[:, 12:].view(B, 3, s.K), -1)
        v = torch.cat([torch.zeros(B, 3, 1, device=x.device), inc.cumsum(-1)], -1)
        Pc = P.clamp(0, 1) * s.K
        i0 = Pc.floor().clamp(max=s.K - 1)
        fr = Pc - i0
        i0 = i0.long()
        v0 = torch.gather(v, 2, i0.flatten(2)).view_as(P)
        v1 = torch.gather(v, 2, (i0 + 1).flatten(2)).view_as(P)
        return (v0 + fr * (v1 - v0)).clamp(0, 1)

    def forward(s, x, style=None):
        """x: (B,3,H,W) in [0,1], any resolution. style: optional (B,6) code; predicted when None."""
        h = s.encode(x)
        if style is None:
            style = s.predict_style(h)
        return s.apply(x, h, style)


def load(path, device='cpu'):
    m = SDUIE()
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()
