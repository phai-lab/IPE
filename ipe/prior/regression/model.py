import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ipe import paths
from ipe.prior.regression import common

PROMPT = "Segment every material in this image and estimate its density and friction."
ANSWER = "Sure, [SEG]."
SEG = "[SEG]"
HRES = 2.0
DENSE_LAYERS = (24, 36)
SAM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
SAM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def processor():
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(paths.hf_snapshot(paths.QWEN))
    proc.tokenizer.add_tokens([SEG], special_tokens=True)
    proc.tokenizer.padding_side = "right"
    return proc


def qwen_inputs(proc, frames_list):
    import cv2
    from PIL import Image
    texts, imgs = [], []
    for fr in frames_list:
        assert len(fr) == 1, len(fr)
        f = fr[0]
        up = cv2.resize(f, (int(round(f.shape[1] * HRES)), int(round(f.shape[0] * HRES))), interpolation=cv2.INTER_CUBIC)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + ANSWER)
        imgs.append(Image.fromarray(up))
    full = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
    return {k: (v.to(torch.bfloat16) if k == "pixel_values" else v) for k, v in full.items() if torch.is_tensor(v)}


def sam_pixels(frames0):
    x = torch.from_numpy(np.stack(frames0)).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False)
    return (x - SAM_MEAN) / SAM_STD


LM_RE = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
VIS_RE = r".*visual\.blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)"
MRG_RE = r".*visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)"


class QwenSeg(nn.Module):
    def __init__(self, seg_id):
        super().__init__()
        from transformers import Qwen3VLForConditionalGeneration
        from peft import LoraConfig, get_peft_model
        m = Qwen3VLForConditionalGeneration.from_pretrained(paths.hf_snapshot(paths.QWEN), dtype=torch.bfloat16, attn_implementation="sdpa")
        m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=f"({LM_RE})|({VIS_RE})|({MRG_RE})"))
        raw = m.base_model.model
        for n, p in raw.named_parameters():
            p.requires_grad = "lora_" in n
        self.raw = raw
        self.seg_id = seg_id
        self.img_tok = raw.config.image_token_id
        emb = raw.model.language_model.embed_tokens
        assert seg_id < emb.weight.shape[0], (seg_id, emb.weight.shape)
        self.seg_in = nn.Parameter(emb.weight[:151643].float().mean(0).clone())
        emb.register_forward_hook(self._emb_hook)
        self.cap = {}
        for L in DENSE_LAYERS[:-1]:
            raw.model.language_model.layers[L - 1].register_forward_hook(lambda mod, inp, out, L=L: self.cap.__setitem__(L, out[0] if isinstance(out, (tuple, list)) else out))

    def _emb_hook(self, mod, inp, out):
        ids = inp[0]
        m = (ids == self.seg_id)
        if not bool(m.any()):
            return out
        return torch.where(m[..., None], self.seg_in.to(out.dtype), out)

    def forward(self, v):
        self.cap = {}
        o = self.raw.model(**v, use_cache=False)
        h = o.last_hidden_state
        ids = v["input_ids"]
        B = ids.shape[0]
        segpos = (ids == self.seg_id)
        assert int(segpos.sum()) == B, int(segpos.sum())
        hseg = h[segpos]
        pos = ids == self.img_tok
        n = int(pos.sum()) // B
        dense = torch.cat([self.cap[DENSE_LAYERS[0]][pos].view(B, n, -1), h[pos].view(B, n, -1)], -1)
        return hseg, dense


class FF(nn.Module):
    def __init__(self, din, dh, dout, n):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(din if i == 0 else dh, dout if i == n - 1 else dh) for i in range(n)])

    def forward(self, x):
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x


def ff_from_sam(sam_ff):
    lin = [sam_ff.proj_in] + list(sam_ff.layers) + [sam_ff.proj_out]
    f = FF(lin[0].in_features, lin[0].out_features, lin[-1].out_features, len(lin))
    for a, b in zip(f.layers, lin):
        a.load_state_dict(b.state_dict())
    return f


class SamDecoder(nn.Module):
    def __init__(self, sam, dense_din=8192, nreg=6):
        super().__init__()
        md = sam.mask_decoder
        self.transformer = copy.deepcopy(md.transformer)
        self.up1 = copy.deepcopy(md.upscale_conv1); self.up2 = copy.deepcopy(md.upscale_conv2)
        self.upln = copy.deepcopy(md.upscale_layer_norm)
        self.conv_s0 = copy.deepcopy(md.conv_s0); self.conv_s1 = copy.deepcopy(md.conv_s1)
        D = md.hidden_size
        t0 = md.mask_tokens.weight[0].detach().float().cpu()
        g = torch.Generator().manual_seed(0)
        self.cls_tok = nn.Parameter(t0[None].repeat(common.C, 1) + 0.02 * torch.randn(common.C, D, generator=g))
        self.reg_tok = nn.Parameter(t0[None].repeat(nreg, 1) + 0.02 * torch.randn(nreg, D, generator=g))
        self.hyp_cls = ff_from_sam(md.output_hypernetworks_mlps[0])
        self.hyp_reg = ff_from_sam(md.output_hypernetworks_mlps[0])
        nn.init.zeros_(self.hyp_reg.layers[-1].weight); nn.init.zeros_(self.hyp_reg.layers[-1].bias)
        self.cls_bias = nn.Parameter(torch.zeros(common.C))
        self.reg_bias = nn.Parameter(torch.zeros(nreg))
        self.no_mask = nn.Parameter(sam.prompt_encoder.no_mask_embed.weight.detach().clone().view(1, D, 1, 1))
        self.no_mem = nn.Parameter(sam.no_memory_embedding.detach().clone().view(1, D, 1, 1), requires_grad=False)
        self.register_buffer("pe", sam.get_image_wide_positional_embeddings().detach().clone(), persistent=False)
        self.seg_fc = nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, D))
        self.dproj = nn.Sequential(nn.LayerNorm(dense_din), nn.Linear(dense_din, 512), nn.GELU(), nn.Linear(512, D))
        nn.init.zeros_(self.dproj[-1].weight); nn.init.zeros_(self.dproj[-1].bias)

    def forward(self, feats, hseg, dense, dense_hw):
        s0, s1, emb = feats
        B, D, h, w = emb.shape
        s0 = self.conv_s0(s0); s1 = self.conv_s1(s1)
        emb = emb + self.no_mem.to(emb.dtype)
        dp = self.no_mask.to(emb.dtype).expand(B, -1, h, w)
        dd = self.dproj(dense.float()).view(B, dense_hw[0], dense_hw[1], D).permute(0, 3, 1, 2)
        dp = dp + F.interpolate(dd, size=(h, w), mode="bilinear", align_corners=False).to(emb.dtype)
        img = emb + dp
        sp = self.seg_fc(hseg.float())[:, None, :]
        tok = torch.cat([self.cls_tok[None].expand(B, -1, -1), self.reg_tok[None].expand(B, -1, -1), sp], 1)[:, None]
        tok = tok.to(self.cls_tok.dtype)
        q, k = self.transformer(point_embeddings=tok, image_embeddings=img.float(), image_positional_embeddings=self.pe.expand(B, -1, -1, -1).float(), attention_similarity=None)
        q = q[:, 0]
        k = k[:, 0].transpose(1, 2).reshape(B, D, h, w)
        up = self.up1(k) + s1.float()
        up = F.gelu(self.upln(up))
        up = F.gelu(self.up2(up) + s0.float())
        hc = self.hyp_cls(q[:, :common.C]); hr = self.hyp_reg(q[:, common.C:common.C + self.reg_tok.shape[0]])
        U = up.flatten(2)
        Ho, Wo = up.shape[-2:]
        logits = (hc @ U).view(B, common.C, Ho, Wo) + self.cls_bias.view(1, -1, 1, 1)
        reg = (hr @ U).view(B, -1, Ho, Wo) + self.reg_bias.view(1, -1, 1, 1)
        return logits, reg


def load_sam(dev):
    from transformers import Sam2VideoModel
    sam = Sam2VideoModel.from_pretrained(paths.hf_snapshot(paths.SAM2), dtype=torch.float32)
    sam.eval().requires_grad_(False)
    return sam.to(dev)


@torch.no_grad()
def sam_feats(sam, px):
    out = sam.vision_encoder(px, return_dict=True)
    f = out.fpn_hidden_states
    return f[0], f[1], f[2]


class AppearanceNet(nn.Module):
    def __init__(self, seg_id, sam):
        super().__init__()
        self.q = QwenSeg(seg_id)
        self.dec = SamDecoder(sam)

    def forward(self, v, feats):
        hseg, dense = self.q(v)
        _, gh, gw = [int(u) for u in v["image_grid_thw"][0]]
        return self.dec(feats, hseg, dense, (gh // 2, gw // 2))


def trainable(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def save_ck(model, path, step, **extra):
    sd = {n: p.detach().cpu() for n, p in trainable(model)}
    torch.save(dict(state=sd, step=step, **extra), path)


def load_ck(model, path):
    d = torch.load(path, map_location="cpu")
    own = dict(model.named_parameters())
    missing = [n for n, _ in trainable(model) if n not in d["state"]]
    extra = [n for n in d["state"] if n not in own]
    assert not missing and not extra, (missing[:5], extra[:5])
    with torch.no_grad():
        for n, t in d["state"].items():
            own[n].copy_(t.to(own[n].dtype))
    return d
