"""GPU point-cloud renderer for the fly brain.

Two colour schemes: 'classic' (blue structure, cyan spikes, red damage; used by make_video.py) and
'aurora' (indigo structure, gold spikes, magenta runaway, teal damage; used by the walkthrough and website).

Every neuron is drawn as up to 8 points at real synapse positions. Each frame the
points are projected, splatted additively into an image, blurred for glow and tone-mapped.

Colour code (the same in every panel, so brightness can be compared across panels):
    dim blue          quiet neuron (brain structure)
    cyan -> white     firing neuron, brighter = firing faster
    amber             firing far above anything seen in the healthy brain
    red               damaged neuron (silenced, or synapses weakened)
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def _gauss_kernel(sigma, device):
    r = max(1, int(3 * sigma))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return (k / k.sum()), r


def blur(img, sigma):
    """img (3, H, W) -> separable gaussian blur."""
    k, r = _gauss_kernel(sigma, img.device)
    x = img.unsqueeze(1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1))
    return x.squeeze(1)


class BrainRenderer:
    def __init__(self, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        pc = np.load(ROOT / 'work' / 'pointcloud.npz')
        xyz = pc['xyz'].astype(np.float32)
        lo, hi = np.percentile(xyz, 0.2, axis=0), np.percentile(xyz, 99.8, axis=0)
        self.center = (lo + hi) / 2
        self.extent = hi - lo                                   # micrometres (x, y, z)
        d = self.device
        self.xyz = torch.from_numpy((xyz - self.center).astype(np.float32)).to(d)
        self.neuron = torch.from_numpy(pc['neuron'].astype(np.int64)).to(d)
        self.n_points = len(xyz)
        # per-point random twinkle so the structure layer does not look flat
        g = torch.Generator(device='cpu').manual_seed(1)
        self.jit = (0.6 + 0.8 * torch.rand(self.n_points, generator=g)).to(d)
        self.set_palette('classic')

    PALETTES = {
        # name: (quiet structure, firing, firing fast, far above healthy, damaged, highlighted group)
        'classic': ([0.07, 0.17, 0.46], [0.05, 0.62, 1.00], [1.00, 1.00, 1.00], [1.00, 0.55, 0.12], [1.00, 0.06, 0.10],
                    [1.00, 0.80, 0.25]),
        'aurora': ([0.20, 0.12, 0.55], [1.00, 0.58, 0.10], [1.00, 0.97, 0.82], [1.00, 0.16, 0.60], [0.00, 0.80, 0.74],
                   [0.25, 0.95, 1.00]),
        # wine-red tissue, bone-white spikes, cyan output wiring, cold slate where the wiring is cut
        'voyage': ([0.52, 0.05, 0.09], [1.00, 0.62, 0.36], [1.00, 0.95, 0.86], [1.00, 1.00, 1.00], [0.30, 0.38, 0.52],
                   [0.10, 0.85, 1.00]),
    }

    def set_palette(self, name):
        d = self.device
        self.c_base, self.c_lo, self.c_mid, self.c_hot, self.c_dmg, self.c_hl = (
            torch.tensor(c, device=d) for c in self.PALETTES[name])

    @torch.no_grad()
    def render(self, w, h, trace=None, dmg=None, yaw=0.0, pitch=0.12, zoom=1.0, base_gain=1.0,
               act_gain=1.0, dmg_gain=1.0, exposure=1.0, t_white=3.0, t_hot=9.0, hl=None, hl_gain=1.0,
               hl_only=0.0, look=None):
        """Return (h, w, 3) float image in 0..1.

        trace : (N,) per-neuron activity trace (decayed spikes per frame), or None
        dmg   : (N,) per-neuron damage 0..1 (1 = silenced / fully weakened), or None
        hl    : (N,) 0..1 mask of a highlighted group (drawn in its own colour), or None
        hl_only : 0..1, fade everything that is not highlighted (1 = show the group alone)
        look  : (x, y, z) in micrometres from the brain's centre: the point the camera centres on, or None
        """
        d = self.device
        x, y, z = self.xyz[:, 0], self.xyz[:, 1], self.xyz[:, 2]
        if look is not None:
            x, y, z = x - float(look[0]), y - float(look[1]), z - float(look[2])
        cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
        xr = x * cy + z * sy
        zr = -x * sy + z * cy
        cp, sp_ = float(np.cos(pitch)), float(np.sin(pitch))
        yr = y * cp - zr * sp_
        zr = y * sp_ + zr * cp
        s = float(zoom) * 0.90 * min(w / float(self.extent[0] + 40), h / float(self.extent[1] + 30))
        px = (xr * s + w / 2).round().long()
        py = (yr * s + h / 2).round().long()
        ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        depth = (1.0 - 0.35 * (zr / float(self.extent[2]) + 0.5).clamp(0, 1))   # nearer = brighter
        k = (s / 0.9) ** 2                                         # keep brightness constant across panel sizes
        n = self.neuron
        wgt = (self.jit * depth * k).unsqueeze(1)
        dm = dmg[n].unsqueeze(1) if dmg is not None else 0.0
        dm1 = dm.clamp(0, 1) if dmg is not None else 0.0          # dmg may exceed 1 briefly (flash on new damage)
        col = self.c_base * (0.055 * base_gain) * (1 - dm1 * 0.85) + self.c_dmg * (0.09 * dmg_gain) * dm
        h1 = hl[n].unsqueeze(1) if hl is not None else None
        if h1 is not None:
            col = col * (1 - h1 * (1 - dm1)) * (1 - hl_only * (1 - h1)) + self.c_hl * (0.085 * hl_gain) * h1 * (1 - dm1)
        if trace is not None:
            tr = trace[n]
            u1 = (tr / t_white).clamp(0, 1).unsqueeze(1)
            u2 = ((tr - t_white) / (t_hot - t_white)).clamp(0, 1).unsqueeze(1)
            c0 = self.c_lo if h1 is None else self.c_lo + (self.c_hl - self.c_lo) * h1
            c_act = c0 + (self.c_mid - c0) * u1
            c_act = c_act + (self.c_hot - c_act) * u2
            inten = (tr.clamp(0, t_hot * 1.3) ** 0.75).unsqueeze(1) * (0.34 * act_gain)
            if h1 is not None:
                inten = inten * (1 + 0.8 * h1) * (1 - hl_only * (1 - h1))
            col = col + c_act * inten
        col = col * wgt
        img = torch.zeros((h * w, 3), device=d)
        img.index_add_(0, (py * w + px)[ok], col[ok])
        img = img.view(h, w, 3).permute(2, 0, 1)
        sg = max(s, 0.3)
        img = 0.9 * blur(img, 0.75 * sg + 0.35) + 0.50 * blur(img, 2.6 * sg + 0.6) + 0.28 * blur(img, 9.0 * sg + 1.5)
        img = 1.0 - torch.exp(-img * (1.6 * exposure))
        return img.permute(1, 2, 0).clamp(0, 1) ** 0.82


def project_points(R, pts, w, h, yaw=0.0, pitch=0.12, zoom=1.0, look=None):
    """Screen position (x, y) of points given in micrometres, using the same camera as BrainRenderer.render."""
    p = np.asarray(pts, dtype=np.float64) - R.center
    if look is not None:
        p = p - np.asarray(look, dtype=np.float64)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    cy, sy = np.cos(yaw), np.sin(yaw)
    xr, zr = x * cy + z * sy, -x * sy + z * cy
    yr = y * np.cos(pitch) - zr * np.sin(pitch)
    s = zoom * 0.90 * min(w / float(R.extent[0] + 40), h / float(R.extent[1] + 30))
    return np.stack([xr * s + w / 2, yr * s + h / 2], 1)


def trace_update(trace, frame_counts, decay=0.80):
    """Exponential afterglow: trace <- trace * decay + spikes in this frame."""
    return trace * decay + frame_counts
