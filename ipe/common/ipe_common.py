import imageio.v2 as imageio
import numpy as np
import torch

LO = 0.1
RANGES = dict(mu=(0.0, 1.2), logrho=(1.0, 4.5), logE=(3.0, 12.0))
TASK_PROP = dict(friction=("mu", 0), density=("logrho", 1), stiffness=("logE", 2))
MAP_TOKEN = dict(friction="frictionmap", density="densitymap", stiffness="stiffnessmap")
MODEL_FRAMES, H, W = 81, 480, 832


def enc_channel(x, lo, hi):
    return LO + (1.0 - LO) * np.clip((np.asarray(x, np.float64) - lo) / (hi - lo), 0, 1)


def dec_channel(c, lo, hi):
    return lo + (hi - lo) * np.clip((np.asarray(c, np.float64) - LO) / (1.0 - LO), 0, 1)


def decode_property(rgb, task):
    prop, _ = TASK_PROP[task]
    c = np.asarray(rgb, np.float64).mean(-1)
    return dec_channel(c, *RANGES[prop]), c >= LO / 2


def read_video(path, n=MODEL_FRAMES):
    fr = [f for f in imageio.get_reader(path)][:n]
    v = np.stack(fr)
    if v.shape[0] < n:
        v = np.concatenate([v, np.repeat(v[-1:], n - v.shape[0], 0)])
    return v


def to_model_video(v_uint8_or_float01):
    v = np.asarray(v_uint8_or_float01)
    v = v.astype(np.float32) / 255.0 if v.dtype == np.uint8 else v.astype(np.float32)
    return torch.from_numpy(v).permute(3, 0, 1, 2)[None] * 2 - 1


class WanCodec:
    def __init__(self, model_path, device="cuda", dtype=torch.bfloat16, load_text=True):
        from diffusers import AutoencoderKLWan
        from transformers import AutoTokenizer, UMT5EncoderModel
        self.device, self.dtype = device, dtype
        self.vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32).to(device).eval()
        self.mean = torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(device)
        self.std = torch.tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1).to(device)
        if load_text:
            self.tok = AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer")
            self.text = UMT5EncoderModel.from_pretrained(model_path, subfolder="text_encoder", torch_dtype=dtype).to(device).eval()

    @torch.no_grad()
    def encode(self, video):
        z = self.vae.encode(video.to(self.device, torch.float32)).latent_dist.mode()
        return (z - self.mean) / self.std

    @torch.no_grad()
    def decode(self, z):
        return self.vae.decode((z.to(self.device, torch.float32) * self.std) + self.mean, return_dict=False)[0]

    @torch.no_grad()
    def embed(self, prompts, max_len=512):
        ti = self.tok(prompts, padding="max_length", max_length=max_len, truncation=True, add_special_tokens=True,
                      return_attention_mask=True, return_tensors="pt")
        lens = ti.attention_mask.gt(0).sum(1).long()
        e = self.text(ti.input_ids.to(self.device), ti.attention_mask.to(self.device)).last_hidden_state
        out = torch.zeros_like(e)
        for i, L in enumerate(lens):
            out[i, :L] = e[i, :L]
        return out
