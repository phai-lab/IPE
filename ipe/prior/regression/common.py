import json

import numpy as np

from ipe import paths

RANGES = json.load(open(paths.CONFIGS / "class_ranges.json"))
CLS = sorted(int(k) for k in RANGES)
assert len(CLS) == 46, len(CLS)
C = len(CLS)
H, W = 480, 832
DENS_C, DENS_S = 2.75, 1.0
FRIC_C, FRIC_S = 0.5, 0.3
STIF_C, STIF_S = 7.5, 2.25
PROPS = ("density", "friction", "stiffness")
SCALE = ((DENS_C, DENS_S), (FRIC_C, FRIC_S), (STIF_C, STIF_S))

MI = np.full(256, -1, np.int64)
for _i, _c in enumerate(CLS):
    MI[_c] = _i


def split_reg6(reg):
    return [(c + s * reg[..., 2 * p, :, :], reg[..., 2 * p + 1, :, :]) for p, (c, s) in enumerate(SCALE)]
