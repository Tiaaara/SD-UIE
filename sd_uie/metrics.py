"""Metrics exactly as in the paper: outputs are quantised to 8 bit first; PSNR, SSIM (11x11 Gaussian, sigma 1.5),
CIEDE2000 (scikit-image) and LPIPS (AlexNet)."""
import torch
import torch.nn.functional as F

_LP = None


def _gauss(dev):
    g = torch.exp(-((torch.arange(11, device=dev).float() - 5) ** 2) / 4.5)
    g = g / g.sum()
    return (g[:, None] * g[None]).expand(3, 1, 11, 11)


def ssim(a, b):
    w = _gauss(a.device)
    mu_a, mu_b = F.conv2d(a, w, groups=3), F.conv2d(b, w, groups=3)
    saa = F.conv2d(a * a, w, groups=3) - mu_a ** 2
    sbb = F.conv2d(b * b, w, groups=3) - mu_b ** 2
    sab = F.conv2d(a * b, w, groups=3) - mu_a * mu_b
    return (((2 * mu_a * mu_b + 1e-4) * (2 * sab + 9e-4)) /
            ((mu_a ** 2 + mu_b ** 2 + 1e-4) * (saa + sbb + 9e-4))).mean((1, 2, 3))


@torch.no_grad()
def metrics(P, Y, use_lpips=True):
    """P, Y: (B,3,H,W) in [0,1]. Returns per-image lists."""
    from skimage.color import rgb2lab, deltaE_ciede2000
    global _LP
    P = (P.clamp(0, 1) * 255).round() / 255
    out = dict(psnr=(10 * torch.log10(1 / ((P - Y) ** 2).mean((1, 2, 3)))).tolist(), ssim=ssim(P, Y).tolist())
    pn, yn = P.permute(0, 2, 3, 1).cpu().numpy(), Y.permute(0, 2, 3, 1).cpu().numpy()
    out['de00'] = [float(deltaE_ciede2000(rgb2lab(p), rgb2lab(y)).mean()) for p, y in zip(pn, yn)]
    if use_lpips:
        import lpips
        if _LP is None:
            _LP = lpips.LPIPS(net='alex', verbose=False).eval()
        _LP.to(P.device)
        out['lpips'] = _LP(P * 2 - 1, Y * 2 - 1).flatten().tolist()
    return out
