import random

import numpy as np
import torch
import torch.nn.functional as F

from ipe.common.ipe_common import H, LO, RANGES, TASK_PROP, W

NB = 30
W_MIN, W_MAX = 0.2, 5.0
LABELLED = 0.5


def fit_weights(pairs):
    out = {}
    for task in sorted({t for t, _ in pairs}):
        lo, hi = RANGES[TASK_PROP[task][0]]
        y = np.clip(np.array([float(v) for t, v in pairs if t == task and v is not None], np.float64), lo, hi - 1e-9)
        if not len(y):
            continue
        edges = np.linspace(lo, hi, NB + 1)
        c, _ = np.histogram(y, edges)
        p = c / (c.sum() * (edges[1] - edges[0]))
        with np.errstate(divide="ignore"):
            wb = np.clip((1.0 / (hi - lo)) / p, W_MIN, W_MAX)
        b = np.clip(np.digitize(y, edges) - 1, 0, NB - 1)
        wb = wb / wb[b].mean()
        out[task] = (edges, wb)
    return out


def weight(table, task, v):
    if task not in table or v is None:
        return 1.0
    edges, wb = table[task]
    return float(wb[int(np.clip(np.digitize(float(v), edges) - 1, 0, NB - 1))])


def pack(unit, roles, entry, table, rng=random):
    task = entry["task"]
    lo, hi = RANGES[TASK_PROP[task][0]]
    co = entry["camera_only"]
    tv = entry["target_value"]
    tab = torch.zeros(3, 256, dtype=torch.float32)
    for k, role in roles.items():
        k = int(k)
        if k == 0 or role == "gripper":
            continue
        varied = role == "target" and not co
        if varied:
            if tv is None:
                continue
            v = float(tv)
        else:
            v = rng.uniform(lo, hi)
        tab[0, k] = LO + (1.0 - LO) * min(max((v - lo) / (hi - lo), 0.0), 1.0)
        tab[1, k] = float(varied)
    tab[2] = 1.0 if co else weight(table, task, tv)
    unit = unit if torch.is_tensor(unit) else torch.as_tensor(np.ascontiguousarray(unit))
    return unit.to(torch.uint8), tab


def _frames(m):
    return torch.cat([m[:, :1], m[:, 1:].reshape(m.shape[0], (m.shape[1] - 1) // 4, 4, *m.shape[2:]).mean(2)], 1)


@torch.no_grad()
def latent(codec, unit, tab):
    dev = codec.device
    unit = unit.to(dev).long()
    tab = tab.to(dev).float()
    B, T, h, w = unit.shape
    flat = unit.flatten(1)
    gray = torch.gather(tab[:, 0], 1, flat).view(B, T, h, w)
    vary = torch.gather(tab[:, 1], 1, flat).view(B, T, h, w)
    zs = []
    for b in range(B):
        g = gray[b:b + 1]
        if (h, w) != (H, W):
            g = g.repeat_interleave(H // h, 2).repeat_interleave(W // w, 3)
        vid = (g * 2 - 1)[:, None].expand(-1, 3, -1, -1, -1).contiguous()
        zs.append(codec.encode(vid).float())
    z = torch.cat(zs, 0)
    Hq, Wq = z.shape[-2:]
    pool = lambda m: F.adaptive_avg_pool2d(_frames(m.float()).flatten(0, 1)[:, None], (Hq, Wq)).view(B, -1, Hq, Wq)
    lab = pool(gray > 0) >= LABELLED
    var = pool(vary > 0) >= LABELLED
    M = torch.where(var, tab[:, 2, :1, None, None].expand_as(var.float()), torch.ones_like(var, dtype=torch.float32)) * lab.float()
    return z, M[:, None]
