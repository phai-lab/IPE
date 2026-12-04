import argparse
import collections
import json

from train.likelihood.data import LATENTS, stage_data, stage_list
from train.likelihood.prep import sim_clips

CAMERA_ONLY_SHARE = 0.12
STIFFNESS_COUNT_SCALE = 16000.0


def entries(stage):
    out = []
    for row in stage_list(stage):
        co = bool(row.get("camera_only"))
        for c in sim_clips.clips(row):
            tv = None if co else sim_clips.target_value(sim_clips.meta(row, c["sample"]), row["task"])
            out.append(dict(name=c["name"], task=row["task"], group=row["group"], cam=c["cam"], camera_only=co,
                            impact=bool(row.get("impact")), target_value=tv, weight=float(row.get("weight", 1.0))))
    return out


def kind(e):
    if e["camera_only"]:
        return "camera_only"
    return e["task"]


def spread(es, k, total):
    sel = [e for e in es if kind(e) == k]
    for e in sel:
        e["weight"] = total / len(sel)


def shares(stage, es):
    for e in es:
        if kind(e) == "density":
            e["weight"] = 0.0
    if stage == 1:
        return 0.6
    n = collections.Counter(kind(e) for e in es)
    wf = sum(e["weight"] for e in es if kind(e) == "friction")
    if stage == 2:
        s = min(1.0 / 3.0, 4.0 * n["stiffness"] / STIFFNESS_COUNT_SCALE)
        spread(es, "stiffness", wf * 2 * s / (1 - s))
        return (1.0 - s) / 2.0
    spread(es, "stiffness", wf)
    fr = CAMERA_ONLY_SHARE / (2.0 / 3.0)
    wc = fr / (1.0 - fr) * 2.0 * wf
    for task in ("density", "friction", "stiffness"):
        sel = [e for e in es if e["camera_only"] and e["task"] == task]
        for e in sel:
            e["weight"] = wc / 3.0 / len(sel)
    return 1.0 / 3.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=(1, 2, 3))
    a = ap.parse_args()
    es = entries(a.stage)
    missing = [e["name"] for e in es if not (LATENTS / (e["name"] + ".pt")).exists()]
    if missing:
        raise SystemExit(f"stage {a.stage}: {len(missing)} clips without latents, e.g. {missing[:5]}")
    g = shares(a.stage, es)
    out = stage_data(a.stage)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(stage=a.stage, group_share=g, clips=es), open(out, "w"))
    w = collections.Counter()
    for e in es:
        w[kind(e)] += e["weight"]
    print(json.dumps(dict(stage=a.stage, clips=len(es), group_share=round(g, 6),
                          single_weight={k: round(v, 3) for k, v in w.items() if k != "density"})))


if __name__ == "__main__":
    main()
