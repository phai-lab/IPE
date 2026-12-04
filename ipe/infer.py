import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ipe import paths
from ipe.common.ipe_common import LO, MAP_TOKEN, MODEL_FRAMES, RANGES, TASK_PROP, WanCodec, decode_property, to_model_video
from ipe.likelihood.poe import PoENet, load_poe, load_transformer
from ipe.prior.regression import common, model

PROPERTIES = ("density", "friction", "stiffness")
FPS = 16
FLOOR = 1e-3
GROUPS = [[0]] + [list(range(4 * k - 3, 4 * k + 1)) for k in range(1, (MODEL_FRAMES - 1) // 4 + 1)]


def load_frames(src):
    src = str(src)
    if os.path.isdir(src):
        files = sorted(f for f in os.listdir(src) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        frames = [cv2.imread(os.path.join(src, f))[..., ::-1] for f in files[:MODEL_FRAMES]]
    else:
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        allf = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            allf.append(f[..., ::-1])
        idx = [min(int(round(t / FPS * fps)), len(allf) - 1) for t in range(MODEL_FRAMES)]
        frames = [allf[i] for i in idx]
    assert frames, f"no frames in {src}"
    frames = frames + [frames[-1]] * (MODEL_FRAMES - len(frames))
    out = [f if f.shape[:2] == (common.H, common.W) else cv2.resize(f, (common.W, common.H), interpolation=cv2.INTER_AREA) for f in frames]
    return np.ascontiguousarray(np.stack(out)).astype(np.uint8)


def class_moments():
    out = []
    for prop in PROPERTIES:
        lo, hi = RANGES[TASK_PROP[prop][0]]
        m, v = np.empty(common.C), np.empty(common.C)
        for i, c in enumerate(common.CLS):
            r = common.RANGES[str(c)][prop] or (lo, hi)
            m[i], v[i] = (r[0] + r[1]) / 2, (r[1] - r[0]) ** 2 / 12
        out.append((torch.tensor(m), torch.tensor(v)))
    return out


@torch.no_grad()
def appearance_prior(rgb, dev, bs):
    proc = model.processor()
    seg_id = proc.tokenizer.convert_tokens_to_ids(model.SEG)
    sam = model.load_sam(dev)
    nets = []
    for name in ("appearance_regression.pt", "appearance_classnet.pt"):
        net = model.AppearanceNet(seg_id, sam).to(dev)
        model.load_ck(net, paths.CHECKPOINTS / name)
        nets.append(net.eval())
    reg_net, cls_net = nets
    means, probs = [], []
    for i in range(0, len(rgb), bs):
        fl = [[f] for f in rgb[i:i + bs]]
        v = {k: t.to(dev) for k, t in model.qwen_inputs(proc, fl).items()}
        px = model.sam_pixels([f[0] for f in fl]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = model.sam_feats(sam, px)
            _, reg = reg_net(v, feats)
            logits, _ = cls_net(v, feats)
        reg = F.interpolate(reg.float(), size=(common.H, common.W), mode="bilinear", align_corners=False)
        mu = torch.stack([m for m, _ in common.split_reg6(reg)], 1)
        means.append(F.avg_pool2d(mu.flatten(0, 1), 8).view(len(fl), 3, common.H // 8, common.W // 8).double().cpu())
        p = F.interpolate(logits.float(), size=(common.H, common.W), mode="bilinear", align_corners=False).softmax(1)
        probs.append(F.avg_pool2d(p, 8).double().cpu())
    del reg_net, cls_net, nets, sam
    torch.cuda.empty_cache()
    cm, pc = torch.cat(means), torch.cat(probs)
    pc = pc / pc.sum(1, keepdim=True)
    var = []
    for q, (m_c, v_c) in enumerate(class_moments()):
        m1 = torch.einsum("fchw,c->fhw", pc, m_c)
        m2 = torch.einsum("fchw,c->fhw", pc, v_c + m_c ** 2)
        var.append((m2 - m1 ** 2).clamp_min(0))
    return cm, torch.stack(var, 1)


def latent_moments(cm, var):
    m = torch.stack([cm[g].mean(0) for g in GROUPS])
    v = torch.stack([(var[g] + cm[g] ** 2).mean(0) - cm[g].mean(0) ** 2 for g in GROUPS]).clamp_min(0)
    return m, v


def lut_slope(lut, v, still):
    vv = lut["v"].double()
    k = ((v - vv[0]) / (vv[1] - vv[0])).clamp(0, len(vv) - 1 - 1e-4)
    k0 = k.floor().long()
    g = lambda L: ((L.double()[k0 + 1] - L.double()[k0]) / (vv[1] - vv[0])).permute(3, 0, 1, 2)
    g0, g1 = g(lut["L0"]), g(lut["L1"])
    first = torch.zeros(v.shape[0], dtype=torch.bool)
    first[0] = True
    if still:
        first[:] = True
    return torch.where(first[None, :, None, None], g0, g1)


@torch.no_grad()
def prior_latent(codec, cm_prop, prop):
    lo, hi = RANGES[TASK_PROP[prop][0]]
    col = LO + (1.0 - LO) * ((cm_prop.float() - lo) / (hi - lo)).clamp(0, 1)
    col = col.repeat_interleave(8, 1).repeat_interleave(8, 2)
    vid = (col * 2 - 1)[None, None].expand(-1, 3, -1, -1, -1)
    return codec.encode(vid.to(torch.bfloat16))[0].float().cpu()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default=None)
    ap.add_argument("--props", default="density,friction,stiffness")
    ap.add_argument("--mask", default=None)
    ap.add_argument("--bs", type=int, default=9)
    a = ap.parse_args()
    dev = "cuda"
    props = a.props.split(",")
    assert all(p in PROPERTIES for p in props), props
    out = Path(a.out or paths.OUTPUTS / "read" / Path(a.video).stem)
    out.mkdir(parents=True, exist_ok=True)
    rgb = load_frames(a.video)

    cm, cvar = appearance_prior(rgb, dev, a.bs)
    pm, pv = latent_moments(cm, cvar)

    codec = WanCodec(paths.hf_snapshot(paths.WAN), device=dev, load_text=True)
    x = codec.encode(to_model_video(rgb))[0].float()
    still = bool((x - x[:, :1]).abs().amax() == 0)
    tr = load_transformer(paths.CHECKPOINTS / "likelihood" / "transformer", dev)
    net = PoENet(tr)
    load_poe(net, paths.CHECKPOINTS / "likelihood" / "poe.pt")
    net = net.to(dev, torch.bfloat16).eval()
    t = torch.zeros(1, device=dev)

    mask = None
    if a.mask:
        mk = np.load(a.mask)["mask"].astype(np.uint8)[:MODEL_FRAMES]
        mk = np.concatenate([mk, np.repeat(mk[-1:], MODEL_FRAMES - len(mk), 0)])
        mask = np.stack([cv2.resize(m, (common.W, common.H), interpolation=cv2.INTER_NEAREST) for m in mk]).astype(bool)

    decode = lambda z: decode_property(((codec.decode(z.to(dev))[0].permute(1, 2, 3, 0).float().clamp(-1, 1) + 1) / 2).cpu().numpy(), prop)[0]
    values = {}
    for prop in props:
        q = PROPERTIES.index(prop)
        ehs = codec.embed([MAP_TOKEN[prop]]).to(dev, torch.bfloat16)
        vo = net.video(x[None].to(dev, torch.bfloat16), t, ehs)
        mu_v = net.refine(vo, vo["mu"], vo["lv"]).float()
        lv_v = vo["lv"].float()

        lut = torch.load(paths.CHECKPOINTS / "lut" / f"{prop}.pt", map_location="cpu")
        g = lut_slope(lut, pm[:, q], still)
        var_a = (g ** 2 * pv[:, q][None] + FLOOR).float()[None].to(dev)
        mu_a = prior_latent(codec, cm[:, q], prop)[None].to(dev)

        p_v = torch.exp(-lv_v)
        p_a = 1.0 / var_a
        mu = (p_v * mu_v + p_a * mu_a) / (p_v + p_a)

        fused, video = decode(mu), decode(mu_v)
        np.savez_compressed(out / f"{prop}.npz", fused=fused.astype(np.float16), likelihood=video.astype(np.float16),
                            prior=cm[:, q].numpy().astype(np.float16))
        if mask is not None:
            vis = mask.reshape(len(mask), -1).any(1)
            values[prop] = float(np.median(fused[vis][mask[vis]])) if vis.any() else None
        print(prop, "->", out / f"{prop}.npz", flush=True)
    if mask is not None:
        json.dump(values, open(out / "values.json", "w"), indent=1)


if __name__ == "__main__":
    main()
