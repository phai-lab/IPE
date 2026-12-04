import argparse
import os

import numpy as np
import torch

from ipe.common.ipe_common import MAP_TOKEN, MODEL_FRAMES, WanCodec, read_video, to_model_video
from ipe.paths import WAN, hf_snapshot
from train.likelihood.data import LATENTS, PROMPTS, stage_list
from train.likelihood.prep import sim_clips

UNIT_STRIDE = 4


def save(obj, path):
    torch.save(obj, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def prompts(codec):
    out = {}
    for task, p in MAP_TOKEN.items():
        e = codec.embed([p])[0]
        L = int((e.abs().sum(-1) > 0).sum())
        out[task] = e[:max(L, 1)].to(torch.bfloat16).cpu()
    return out


def encode(codec, d, k):
    x = codec.encode(to_model_video(read_video(str(d / f"rgb_cam{k}.mp4")))).to(torch.float16).cpu()[0]
    unit = np.load(d / f"labels_cam{k}.npz")["unit"][:MODEL_FRAMES]
    return x, torch.from_numpy(np.ascontiguousarray(unit[:, ::UNIT_STRIDE, ::UNIT_STRIDE])).to(torch.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    LATENTS.mkdir(parents=True, exist_ok=True)
    first = a.shard == 0 and not PROMPTS.exists()
    codec = WanCodec(hf_snapshot(WAN), load_text=first)
    if first:
        save(prompts(codec), PROMPTS)
    rows = stage_list(a.stage)[a.shard::a.nshards]
    done = 0
    for row in rows:
        cache = {}
        for c in sim_clips.clips(row):
            path = LATENTS / (c["name"] + ".pt")
            if path.exists():
                continue
            d = sim_clips.pixel_dir(row, c["sample"])
            if (d, c["k"]) in cache:
                x, unit = cache[(d, c["k"])]
            else:
                x, unit = encode(codec, d, c["k"])
                if row.get("camera_only"):
                    cache[(d, c["k"])] = (x, unit)
            save(dict(x=x, unit=unit, roles=sim_clips.roles(sim_clips.meta(row, c["sample"]))), path)
            done += 1
    print(f"stage {a.stage} shard {a.shard}/{a.nshards}: {len(rows)} groups, {done} clips written", flush=True)


if __name__ == "__main__":
    main()
