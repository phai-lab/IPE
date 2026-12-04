import bisect
import json
import random

import torch
from torch.utils.data import Dataset, Sampler

from ipe.paths import DATA, OUTPUTS
from train.likelihood import labels

SIM = DATA / "ipe_sim"
CLIPS = SIM / "clips"
LISTS = SIM / "lists"
LATENTS = SIM / "latents"
PROMPTS = LATENTS / "prompts.pt"
RUNS = OUTPUTS / "likelihood"
MAX_LEN = 512
GROUP_SIZE = 3
IMPACT_WEIGHT = 3.0


def stage_list(stage):
    return [json.loads(l) for l in open(LISTS / f"stage{stage}.jsonl") if l.strip()]


def stage_data(stage):
    return RUNS / f"stage{stage}" / "data.json"


def is_density_group(e):
    return e["task"] == "density" and not e["camera_only"]


class StageSet(Dataset):
    def __init__(self, path):
        st = json.load(open(path))
        self.entries = st["clips"]
        self.group_share = float(st["group_share"])
        pe = torch.load(PROMPTS)
        self.emb = {}
        for t, e in pe.items():
            z = torch.zeros(MAX_LEN, e.shape[-1])
            z[:e.shape[0]] = e.float()
            self.emb[t] = z
        self.m_table = labels.fit_weights([(e["task"], e["target_value"]) for e in self.entries
                                           if not e["camera_only"] and (is_density_group(e) or e["weight"] > 0)])

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e = self.entries[i]
        d = torch.load(LATENTS / (e["name"] + ".pt"))
        unit, tab = labels.pack(d["unit"], d["roles"], e, self.m_table)
        return d["x"].float(), unit, self.emb[e["task"]].clone(), tab


class GroupMixSampler(Sampler):
    def __init__(self, entries, group_share, P, seed=0):
        self.share, self.P, self.G = group_share, P, min(GROUP_SIZE, P)
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)
        self.single, self.single_cum, c = [], [], 0.0
        for i, e in enumerate(entries):
            if not is_density_group(e) and e["weight"] > 0:
                c += e["weight"]
                self.single.append(i)
                self.single_cum.append(c)
        by = {}
        for i, e in enumerate(entries):
            if is_density_group(e):
                by.setdefault((e["group"], e["cam"]), []).append(i)
        self.groups, self.group_cum, c = [], [], 0.0
        for k in sorted(by):
            members = sorted(by[k], key=lambda j: entries[j]["target_value"])
            if len(members) < 2:
                continue
            c += IMPACT_WEIGHT if all(entries[j]["impact"] for j in members) else 1.0
            self.groups.append(members)
            self.group_cum.append(c)
        if not self.single or (self.share > 0 and not self.groups):
            raise SystemExit("stage data: no single clips or no counterfactual groups")
        self.blocks = max(len(entries) // P, 1)

    def __len__(self):
        return self.blocks * self.P

    def __iter__(self):
        rng = random.Random(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=self.generator)))
        for _ in range(self.blocks):
            yield from self.block(rng)

    @staticmethod
    def draw(cum, rng):
        return min(bisect.bisect_right(cum, rng.random() * cum[-1]), len(cum) - 1)

    def block(self, rng):
        P, G = self.P, self.G
        x = self.share * P / G
        K = min(int(x) + (rng.random() < x - int(x)), P // G)
        pos = list(range(P))
        rng.shuffle(pos)
        out = [0] * P
        spare = []
        for k in range(K):
            ps = pos[k * G:(k + 1) * G]
            members = self.groups[self.draw(self.group_cum, rng)]
            vis = rng.sample(range(len(members)), min(G, len(members)))
            for p, vi in zip(ps, vis):
                out[p] = members[vi]
            spare += ps[len(vis):]
        for p in pos[K * G:] + spare:
            out[p] = self.single[self.draw(self.single_cum, rng)]
        return out
