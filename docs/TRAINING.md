# Training

This page describes how to train IPE from scratch. All commands are run from the repository root. Follow [Installation](../README.md#installation) first.

## Datasets

IPE-Sim and IPE-Real are coming soon. The appearance prior trains on IPE-Static, built from DL3DV and DMS, plus Open Images photos, as described in the [paper](https://arxiv.org/abs/2612.06280). Place the training data under `data/` in the repository root:

```
data/
├── ipe_static/   # appearance prior
└── ipe_sim/      # kinematic likelihood
```

## 1. Appearance prior

Train the two networks of the appearance prior, the regression network and the material class network, 6,000 steps each. The argument is the number of GPUs and must divide 16:

```bash
bash train/prior/regression/train_regression.sh 8
bash train/prior/classnet/train_classnet.sh 8
```

The final weights are copied to `checkpoints/appearance_regression.pt` and `checkpoints/appearance_classnet.pt`.

## 2. Kinematic likelihood

Train the likelihood for 8,000 steps in three stages, starting from [Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers). Each stage runs on all visible GPUs, or on the GPUs listed in `GPUS` (for example `GPUS=0,1,2,3`), and starts from the end of the previous stage. The number of GPUs must divide 16:

```bash
bash train/likelihood/stage1.sh   # steps 0-4,000
bash train/likelihood/stage2.sh   # steps 4,000-6,000
bash train/likelihood/stage3.sh   # steps 6,000-8,000
```

The final weights are copied to `checkpoints/likelihood/` (`transformer/` and `poe.pt`).

## 3. Lookup tables

Build the lookup tables used by the posterior:

```bash
python -m train.likelihood.prep.lut_build
```

The tables are written to `checkpoints/lut/` (`density.pt`, `friction.pt` and `stiffness.pt`). After this step, run IPE on a video as described in [Run IPE on a video](../README.md#run-ipe-on-a-video).
