import json
import math

from train.likelihood.data import CLIPS

TARGET = dict(friction=("mu_pair", False), density=("rho", True), stiffness=("E", True))


def clips(row):
    return [dict(name=f"{s}_cam{k}", sample=s, cam=f"cam{k}", k=int(k)) for s in row["samples"] for k in row["cams"]]


def sample_dir(row, sample):
    return CLIPS / row["dir"] / sample


def meta(row, sample):
    return json.load(open(sample_dir(row, sample) / "sample.json"))


def roles(sj):
    return {int(u): v.get("role") for u, v in sj["units"].items()}


def target_value(sj, task):
    key, log = TARGET[task]
    v = (sj.get("physics") or {}).get("target", {}).get(key)
    if v is None or not float(v) > 0:
        return None
    return math.log10(float(v)) if log else float(v)


def pixel_dir(row, sample):
    return sample_dir(row, row["samples"][0] if row.get("camera_only") else sample)
