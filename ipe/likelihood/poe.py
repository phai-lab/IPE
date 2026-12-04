import copy
import math

import torch
import torch.nn as nn

REFINE_BLOCKS = 2
VAR_INIT = 0.03


class PoENet(nn.Module):
    def __init__(self, transformer):
        super().__init__()
        self.transformer = transformer
        tc = transformer.config
        D = tc.num_attention_heads * tc.attention_head_dim
        self.pt = tuple(tc.patch_size)
        C = tc.out_channels
        npp = C * self.pt[0] * self.pt[1] * self.pt[2]
        self.C, self.D = C, D
        self.var_head = nn.Linear(D, npp)
        nn.init.zeros_(self.var_head.weight)
        nn.init.constant_(self.var_head.bias, math.log(VAR_INIT))
        self.ref_blocks = nn.ModuleList([copy.deepcopy(b) for b in transformer.blocks[-REFINE_BLOCKS:]])
        self.ref_in = nn.Linear(2 * npp, D)
        nn.init.normal_(self.ref_in.weight, std=1e-3)
        nn.init.zeros_(self.ref_in.bias)
        self.ref_sst = nn.Parameter(transformer.scale_shift_table.detach().clone())
        self.ref_norm = copy.deepcopy(transformer.norm_out)
        self.ref_out = nn.Linear(D, npp)
        nn.init.zeros_(self.ref_out.weight)
        nn.init.zeros_(self.ref_out.bias)

    def branch_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("transformer.")}

    def unpatch(self, tok, B, Tq, Hq, Wq):
        p_t, p_h, p_w = self.pt
        h = tok.reshape(B, Tq, Hq, Wq, p_t, p_h, p_w, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
        return h.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    def patch(self, z):
        B, C, T, H, W = z.shape
        p_t, p_h, p_w = self.pt
        z = z.reshape(B, C, T // p_t, p_t, H // p_h, p_h, W // p_w, p_w).permute(0, 2, 4, 6, 3, 5, 7, 1)
        return z.reshape(B, (T // p_t) * (H // p_h) * (W // p_w), -1)

    def video(self, x, timestep, ehs):
        tr = self.transformer
        B, _, T, H, W = x.shape
        p_t, p_h, p_w = self.pt
        Tq, Hq, Wq = T // p_t, H // p_h, W // p_w
        rot = tr.rope(x)
        h = tr.patch_embedding(x).flatten(2).transpose(1, 2).contiguous()
        temb, tproj, ehs2, _ = tr.condition_embedder(timestep, ehs, None, timestep_seq_len=None)
        tproj = tproj.unflatten(1, (6, -1))
        if torch.is_grad_enabled() and tr.gradient_checkpointing:
            for blk in tr.blocks:
                h = tr._gradient_checkpointing_func(blk, h, ehs2, tproj, rot)
        else:
            for blk in tr.blocks:
                h = blk(h, ehs2, tproj, rot)
        shift, scale = (tr.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)
        hn = (tr.norm_out(h.float()) * (1 + scale) + shift).type_as(h)
        v = self.unpatch(tr.proj_out(hn), B, Tq, Hq, Wq)
        lv = self.unpatch(self.var_head(hn), B, Tq, Hq, Wq)
        return dict(mu=-v.float(), lv=lv.float(), h=h, temb=temb, tproj=tproj, ehs=ehs2, rot=rot, shape=(B, Tq, Hq, Wq))

    def refine(self, vo, mu, lv):
        B, Tq, Hq, Wq = vo["shape"]
        h = vo["h"] + self.ref_in(self.patch(torch.cat([mu, lv], 1)).to(vo["h"].dtype))
        tr = self.transformer
        for blk in self.ref_blocks:
            if torch.is_grad_enabled() and tr.gradient_checkpointing:
                h = tr._gradient_checkpointing_func(blk, h, vo["ehs"], vo["tproj"], vo["rot"])
            else:
                h = blk(h, vo["ehs"], vo["tproj"], vo["rot"])
        shift, scale = (self.ref_sst.to(vo["temb"].device) + vo["temb"].unsqueeze(1)).chunk(2, dim=1)
        hn = (self.ref_norm(h.float()) * (1 + scale) + shift).type_as(h)
        return mu + self.unpatch(self.ref_out(hn), B, Tq, Hq, Wq).float()

    def forward(self, hidden_states, timestep, encoder_hidden_states):
        vo = self.video(hidden_states, timestep, encoder_hidden_states)
        return self.refine(vo, vo["mu"], vo["lv"]), vo["mu"], vo["lv"]


def poe_loss(mu, mu0, lv, z, M, lam=0.02, beta=0.5):
    nll = 0.5 * ((mu0.detach() - z) ** 2 * torch.exp(-lv) + lv) * torch.exp(beta * lv.detach())
    per = (z - mu) ** 2 + 0.5 * (z - mu0) ** 2 + lam * nll
    n = ((M > 0).float().sum() * z.shape[1]).clamp_min(1)
    return (per * M).sum() / n


def save_poe(model, path):
    torch.save(dict(state={k: v.detach().cpu() for k, v in model.branch_state_dict().items()}), path)


def load_poe(model, path):
    d = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(d["state"], strict=False)
    bad = [k for k in missing if not k.startswith("transformer.")]
    if bad or unexpected:
        raise SystemExit(f"load_poe {path}: missing keys {bad[:10]}, unexpected keys {unexpected[:10]}")


def load_transformer(path, device, dtype=torch.bfloat16):
    from diffusers import WanTransformer3DModel
    return WanTransformer3DModel.from_pretrained(str(path), torch_dtype=dtype).to(device).eval()
