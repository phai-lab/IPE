import torch.nn.functional as F

from ipe import paths
from ipe.prior.regression import data, train


def class_targets(cls):
    return dict(mat=data.class_targets(cls))


def ce_loss(out, tt, dev):
    logits, _ = out
    mat = tt["mat"].to(dev)
    ce = F.cross_entropy(train.full_res(logits), mat, ignore_index=-1, reduction="sum")
    return ce / (mat >= 0).sum().clamp_min(1), {}


def main():
    a = train.parse_args(paths.OUTPUTS / "prior" / "classnet")
    train.train(a, class_targets, ce_loss)


if __name__ == "__main__":
    main()
