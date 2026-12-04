import argparse
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, set_seed
from torch.utils.data import DataLoader

from ipe.common.ipe_common import WanCodec
from ipe.likelihood.poe import PoENet, load_poe, load_transformer, poe_loss, save_poe
from ipe.paths import WAN, hf_snapshot
from train.likelihood import labels
from train.likelihood.data import GroupMixSampler, StageSet


def lr_factor(step, start, end, warmup):
    s = step - start
    return min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / (end - start))))


def save_ckpt(acc, model, out, step):
    ck = out / f"ckpt_{step:06d}"
    if acc.is_main_process:
        from huggingface_hub import save_torch_state_dict
        um = acc.unwrap_model(model)
        (ck / "transformer").mkdir(parents=True, exist_ok=True)
        sd = {k: (v.detach().to(torch.bfloat16) if v.is_floating_point() else v.detach()).cpu().contiguous()
              for k, v in um.transformer.state_dict().items()}
        save_torch_state_dict(sd, str(ck / "transformer"), filename_pattern="diffusion_pytorch_model{suffix}.safetensors",
                              max_shard_size="10GB")
        um.transformer.save_config(str(ck / "transformer"))
        save_poe(um, ck / "poe.pt")
        (ck / "step.txt").write_text(str(step))
    acc.wait_for_everyone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--warmup", type=int, required=True)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--global_batch", type=int, default=16)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if a.global_batch % (world * a.bs):
        raise SystemExit(f"global batch {a.global_batch} not divisible by {world} processes x batch {a.bs}")
    acc = Accelerator(gradient_accumulation_steps=a.global_batch // (world * a.bs), mixed_precision="bf16",
                      kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(hours=1))])
    set_seed(a.seed)

    wan = hf_snapshot(WAN)
    if a.init:
        tr = load_transformer(Path(a.init) / "transformer", "cpu", torch.float32)
    else:
        from diffusers import WanTransformer3DModel
        tr = WanTransformer3DModel.from_pretrained(wan, subfolder="transformer", torch_dtype=torch.float32)
    tr.enable_gradient_checkpointing()
    model = PoENet(tr)
    rs = out / "resume_state"
    resuming = (rs / "step.txt").exists()
    if a.init and not resuming:
        load_poe(model, Path(a.init) / "poe.pt")
    model.train()

    train = StageSet(a.data)
    sampler = GroupMixSampler(train.entries, train.group_share, a.global_batch, a.seed + a.start)
    dl = DataLoader(train, batch_size=a.bs, sampler=sampler, num_workers=a.workers, drop_last=True, pin_memory=True)
    codec = WanCodec(wan, device=acc.device, load_text=False)
    codec.vae.requires_grad_(False)
    m_range = {t: (float(w.min()), float(w.max())) for t, (_, w) in train.m_table.items()}
    acc.print(f"clips {len(train)}, single {len(sampler.single)}, groups {len(sampler.groups)}, group share {train.group_share}, "
              f"accumulation {acc.gradient_accumulation_steps}, M range {m_range}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    model, opt, dl = acc.prepare(model, opt, dl)
    step = a.start
    if resuming:
        acc.load_state(str(rs))
        step = int((rs / "step.txt").read_text())
        acc.print(f"resumed at step {step}")
    set_seed(a.seed + step)
    sampler.generator.manual_seed(a.seed + step)

    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.jsonl", "a") if acc.is_main_process else None
    t0 = time.time()
    run_loss, run_n = torch.zeros((), device=acc.device), 0
    while step < a.end:
        for x, unit, e, tab in dl:
            y, M = labels.latent(codec, unit, tab)
            with acc.accumulate(model):
                t = torch.zeros(x.shape[0], device=x.device)
                mu, mu0, lv = model(x.to(torch.bfloat16), t, e.to(torch.bfloat16))
                loss = poe_loss(mu, mu0, lv, y, M)
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(model.parameters(), 1.0)
                    for g in opt.param_groups:
                        g["lr"] = a.lr * lr_factor(step, a.start, a.end, a.warmup)
                opt.step()
                opt.zero_grad(set_to_none=True)
            run_loss += loss.detach().float()
            run_n += 1
            if not acc.sync_gradients:
                continue
            step += 1
            if step % 10 == 0:
                mean_loss = float(acc.reduce(run_loss, reduction="mean")) / max(run_n, 1)
                run_loss.zero_()
                run_n = 0
                if acc.is_main_process:
                    rec = dict(step=step, loss=mean_loss, lr=opt.param_groups[0]["lr"], t=round(time.time() - t0))
                    logf.write(json.dumps(rec) + "\n")
                    logf.flush()
                    acc.print(rec)
            if step % a.save_every == 0 or step >= a.end:
                save_ckpt(acc, model, out, step)
                acc.save_state(str(rs))
                if acc.is_main_process:
                    (rs / "step.txt").write_text(str(step))
                acc.wait_for_everyone()
            if step >= a.end:
                break


if __name__ == "__main__":
    main()
