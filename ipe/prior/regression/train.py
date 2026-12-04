import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from ipe import paths
from ipe.prior.regression import common, data, model


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed, bs, targets):
        self.seed, self.bs, self.targets = seed, bs, targets

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (wi.id if wi else 0))
        proc = model.processor()
        pool = data.Pool()
        while True:
            items = [data.draw_item(pool, rng) for _ in range(self.bs)]
            v = model.qwen_inputs(proc, [[x[0]] for x in items])
            px = model.sam_pixels([x[0] for x in items])
            tg = [self.targets(x[1]) for x in items]
            tt = {k: torch.from_numpy(np.stack([t[k] for t in tg])) for k in tg[0]}
            yield v, px, tt, [x[2] for x in items]


def run_model(net, sam, v, px):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        feats = model.sam_feats(sam, px)
        return net(v, feats)


def full_res(x):
    return F.interpolate(x.float(), size=(common.H, common.W), mode="bilinear", align_corners=False)


def reg_targets(cls):
    val, valid, w = data.property_targets(cls)
    return dict(val=val, valid=valid, w=w)


def reg_loss(out, tt, dev):
    _, reg = out
    val, valid, w = tt["val"].to(dev), tt["valid"].to(dev), tt["w"].to(dev)
    ch = common.split_reg6(full_res(reg))
    mu = torch.stack([m for m, _ in ch], 1)
    lv = torch.stack([l for _, l in ch], 1)
    nll = 0.5 * (mu - val) ** 2 * torch.exp(-lv) + 0.5 * lv
    ww = w[:, None] * valid
    loss = (nll * ww).sum() / valid.sum().clamp_min(1.0)
    per = {f"nll_{common.PROPS[k]}": float((nll[:, k] * ww[:, k]).sum() / valid[:, k].sum().clamp_min(1.0)) for k in range(3)}
    return loss, per


def parse_args(default_out):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(default_out))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_lora", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--ck_every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", default="")
    return ap.parse_args()


def train(a, targets, loss_fn):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        torch.distributed.init_process_group("nccl")
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    proc = model.processor()
    seg_id = proc.tokenizer.convert_tokens_to_ids(model.SEG)
    sam = model.load_sam(dev)
    net = model.AppearanceNet(seg_id, sam).to(dev)
    for n, p in net.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    named = model.trainable(net)
    plora = [p for n, p in named if "lora_" in n and "visual.blocks." not in n]
    pvis = [p for n, p in named if "lora_" in n and "visual.blocks." in n]
    pnew = [p for n, p in named if "lora_" not in n]
    params = plora + pvis + pnew
    groups = [dict(params=pnew, lr=a.lr), dict(params=plora, lr=a.lr_lora), dict(params=pvis, lr=a.lr_lora / 5)]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    f = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [f] * len(groups))
    start = 0
    if a.resume:
        d = model.load_ck(net, a.resume)
        opt.load_state_dict(d["opt"])
        sched.load_state_dict(d["sched"])
        start = int(d["step"])
    if world > 1:
        for p in params:
            torch.distributed.broadcast(p.data, 0)
    pool = data.Pool()
    dl = torch.utils.data.DataLoader(Stream(17 + rank + 7919 * start, a.bs, targets), batch_size=None,
                                     num_workers=a.workers, prefetch_factor=2)
    log = open(f"{a.out}/log.jsonl", "a") if rank == 0 else None
    if rank == 0:
        json.dump(dict(args=vars(a), world=world, global_batch=a.bs * a.accum * world, pool=pool.describe(),
                       n_trainable=sum(p.numel() for p in params), seg_id=seg_id), open(f"{a.out}/config.json", "w"), indent=1)

    def save(step):
        if rank == 0:
            model.save_ck(net, f"{a.out}/ck_{step:05d}.pt", step)
        if world > 1:
            torch.distributed.barrier()

    it = iter(dl)
    t0 = time.time()
    net.train()
    for step in range(start + 1, a.steps + 1):
        agg = 0.0
        per = {}
        srcs = []
        for _ in range(a.accum):
            v, px, tt, meta = next(it)
            v = {k: t.to(dev) for k, t in v.items()}
            loss, pl = loss_fn(run_model(net, sam, v, px.to(dev)), tt, dev)
            (loss / a.accum).backward()
            agg += float(loss) / a.accum
            for k, x in pl.items():
                per[k] = per.get(k, 0.0) + x / a.accum
            srcs += [m[0] for m in meta]
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
        if world > 1:
            flat = torch._utils._flatten_dense_tensors([g.float() for g in grads])
            torch.distributed.all_reduce(flat)
            flat /= world
            for g, s in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                g.copy_(s)
            for p, g in zip(params, grads):
                p.grad = g
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if rank == 0 and (step % 10 == 0 or step <= start + 3):
            rec = dict(step=step, loss=round(agg, 4), **{k: round(x, 4) for k, x in per.items()},
                       src={s: srcs.count(s) for s in sorted(set(srcs))}, gn=round(float(gn), 3), lr=round(sched.get_last_lr()[0], 7),
                       sec=round(time.time() - t0), mem_gb=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 1))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if rank == 0 and step % a.ck_every == 0:
            model.save_ck(net, f"{a.out}/ck_last.pt", step, opt=opt.state_dict(), sched=sched.state_dict())
        if step % a.save_every == 0 or step == a.steps:
            save(step)


def main():
    a = parse_args(paths.OUTPUTS / "prior" / "regression")
    train(a, reg_targets, reg_loss)


if __name__ == "__main__":
    main()
