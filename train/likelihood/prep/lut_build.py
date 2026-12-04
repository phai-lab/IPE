import argparse

import numpy as np
import torch

from ipe.common.ipe_common import MODEL_FRAMES, RANGES, TASK_PROP, WanCodec, enc_channel, to_model_video
from ipe.paths import CHECKPOINTS, WAN, hf_snapshot

LUT = CHECKPOINTS / "lut"
PROPS = ("density", "friction", "stiffness")


def build(codec, name, n):
    prop = TASK_PROP[name][0]
    lo, hi = RANGES[prop]
    vs = np.linspace(lo, hi, n)
    L0, L1 = [], []
    for v in vs:
        c = float(enc_channel(np.array([v], np.float32), lo, hi)[0])
        vid = np.full((MODEL_FRAMES, 128, 128, 3), c, np.float32)
        z = codec.encode(to_model_video(vid))[0].float().cpu()
        L0.append(z[:, 0, 6:10, 6:10].mean((1, 2)))
        L1.append(z[:, 1:, 6:10, 6:10].mean((1, 2, 3)))
    return dict(v=torch.tensor(vs, dtype=torch.float32), L0=torch.stack(L0), L1=torch.stack(L1), lo=lo, hi=hi, prop=prop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=97)
    a = ap.parse_args()
    LUT.mkdir(parents=True, exist_ok=True)
    codec = WanCodec(hf_snapshot(WAN), load_text=False)
    for name in PROPS:
        torch.save(build(codec, name, a.n), LUT / f"{name}.pt")
        print(f"lut {name} -> {LUT / (name + '.pt')}", flush=True)


if __name__ == "__main__":
    main()
