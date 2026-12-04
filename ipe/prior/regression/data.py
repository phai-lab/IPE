import json
import math

import numpy as np

from ipe import paths
from ipe.prior.regression import common

STATIC = paths.DATA / "ipe_static"
DL3DV = STATIC / "dl3dv"
DMS = STATIC / "dms"
OPEN_IMAGES = STATIC / "open_images"
SPLITS = STATIC / "splits"
H, W = common.H, common.W
T = 81
SRC = ("dl3dv", "photo")
SHARES = (0.625, 0.375)


def reference_lut():
    ref = json.load(open(paths.CONFIGS / "reference_values.json"))
    lut = np.full((3, 256), np.nan, np.float64)
    for c in common.CLS:
        e = ref[str(c)]
        for p, (key, lg) in enumerate((("density", True), ("friction", False), ("stiffness", True))):
            if e.get(key) is not None:
                v = float(e[key])
                lut[p, c] = math.log10(v) if lg else v
    return lut


LUT = reference_lut()


def read_split(name):
    return [s for s in (SPLITS / f"{name}.txt").read_text().split() if s]


def read_image(path):
    import cv2
    rgb = cv2.imread(str(path))[:, :, ::-1]
    assert rgb.shape[:2] == (H, W), (path, rgb.shape)
    return np.ascontiguousarray(rgb)


def read_classes(path):
    import cv2
    cls = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert cls.shape == (H, W), (path, cls.shape)
    return cls.astype(np.int32)


def load_dl3dv(scene, t):
    d = DL3DV / scene
    return read_image(d / "frames" / f"{t:03d}.jpg"), read_classes(d / "classes" / f"{t:03d}.png")


def load_photo(kind, name):
    d = DMS if kind == "dms" else OPEN_IMAGES
    return read_image(d / "frames" / f"{name}.jpg"), read_classes(d / "classes" / f"{name}.png")


class Pool:
    def __init__(self):
        self.dl3dv = read_split("train_dl3dv")
        dms = read_split("train_dms")
        oi = read_split("train_open_images")
        self.photo = [("dms", n) for n in dms] + [("open_images", n) for n in oi]
        self.n_dms, self.n_oi = len(dms), len(oi)

    def describe(self):
        return dict(shares=dict(zip(SRC, SHARES)), dl3dv_scenes=len(self.dl3dv), dms_photos=self.n_dms, open_images_photos=self.n_oi)

    def draw(self, rng):
        if rng.random() < SHARES[0]:
            scene = rng.choice(self.dl3dv)
            t = rng.randrange(T)
            rgb, cls = load_dl3dv(scene, t)
            return rgb, cls, ("dl3dv", scene, t)
        kind, name = rng.choice(self.photo)
        rgb, cls = load_photo(kind, name)
        return rgb, cls, (kind, name, 0)


def augment(rgb, cls, rng):
    import cv2
    if rng.random() < 0.5:
        rgb = np.ascontiguousarray(rgb[:, ::-1]); cls = np.ascontiguousarray(cls[:, ::-1])
    if rng.random() < 0.3:
        s = rng.uniform(0.6, 1.0)
        h, w = int(H * s), int(W * s)
        y, x = rng.randint(0, H - h), rng.randint(0, W - w)
        rgb = cv2.resize(np.ascontiguousarray(rgb[y:y + h, x:x + w]), (W, H), interpolation=cv2.INTER_CUBIC)
        cls = cv2.resize(np.ascontiguousarray(cls[y:y + h, x:x + w]), (W, H), interpolation=cv2.INTER_NEAREST)
    return rgb, cls


def draw_item(pool, rng):
    rgb, cls, meta = pool.draw(rng)
    rgb, cls = augment(rgb, cls, rng)
    return rgb, cls, meta


def area_weights(cls, labelled):
    import cv2
    w = np.zeros(cls.shape, np.float32)
    for c in np.unique(cls[labelled]):
        m = ((cls == c) & labelled).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        area = st[:, cv2.CC_STAT_AREA].astype(np.float32)
        with np.errstate(divide="ignore"):
            ww = area ** -0.5
        ww[0] = 0
        w += ww[lab] * m
    if labelled.any():
        w[labelled] /= w[labelled].mean()
    return w


def property_targets(cls):
    v = LUT[:, np.clip(cls, 0, 255)]
    valid = np.isfinite(v) & (cls > 0)[None]
    return np.nan_to_num(v).astype(np.float32), valid.astype(np.float32), area_weights(cls, valid.any(0))


def class_targets(cls):
    return common.MI[np.clip(cls, 0, 255)]

