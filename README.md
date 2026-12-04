<div align="center">
  <h1>IPE: Inverse Physics Engine for Video</h1>

  <hr>

  <p>
    <a href="https://inverse-physics-engine.github.io/"><img src='https://img.shields.io/badge/Project_Page-Website-green?logo=googlechrome&logoColor=white' alt='Project Page'></a>
    <a href="https://arxiv.org/abs/2612.06280"><img src='https://img.shields.io/badge/arXiv-2612.06280-b31b1b?logo=arxiv&logoColor=white' alt='arXiv'></a>
    <a href="https://huggingface.co/nnuochen/IPE"><img src='https://img.shields.io/badge/Hugging_Face-Model-yellow?logo=huggingface&logoColor=white' alt='Hugging Face Model'></a>
  </p>

  <p>
    <a href="https://nuochen1203.github.io/">Nuo Chen</a><sup>1</sup> &middot;
    <a href="https://neutrinoliu.github.io/">Bangya Liu</a><sup>2</sup> &middot;
    <a href="https://jzh15.github.io/">Jian Zhang</a><sup>1</sup> &middot;
    <a href="https://www.guandaoyang.com/">Guandao Yang</a><sup>3</sup> &middot;
    <a href="https://delta-lab-ai.github.io/">Wuyang Chen</a><sup>4</sup>
    <br>
    <a href="https://vita-group.space/pi/">Atlas Wang</a><sup>3</sup> &middot;
    <a href="https://geometry.stanford.edu/members/guibas/">Leonidas Guibas</a><sup>5</sup> &middot;
    <a href="https://profiles.stanford.edu/gordon-wetzstein">Gordon Wetzstein</a><sup>5</sup> &middot;
    <a href="https://zhiwenfan.github.io/">Zhiwen Fan</a><sup>1</sup>
  </p>

  <p>
    <sup>1</sup><a href="https://phai-lab.github.io/">PHAI Lab</a>, TAMU &middot;
    <sup>2</sup>2077AI &middot;
    <sup>3</sup>UT Austin &middot;
    <sup>4</sup>SFU &middot;
    <sup>5</sup>Stanford
  </p>

  <img src="assets/teaser.jpg" alt="IPE teaser" width="100%"/>
</div>

## Overview

<p align="center">
  <img src="assets/method.jpg" alt="IPE architecture" width="100%"/>
</p>

<p align="justify">
<strong>IPE</strong> is a feed-forward network that recovers pixel-aligned dense maps of density, friction and stiffness directly from real videos, without fitting a simulator to each scene. It computes the per-cell product of an appearance prior and a kinematic likelihood in a shared latent space, which gives a dense posterior. The kinematic likelihood is a pretrained video generator adapted by counterfactual mid-training on groups of simulated clips that share the first frame and vary a single property. Because both branches predict their own variance, the posterior weights each cue by its precision, in scenes with and without physical interaction.
</p>

## Quick Start

### Installation

```bash
git clone https://github.com/phai-lab/IPE.git
cd IPE

pip install -r requirements.txt
hf download nnuochen/IPE --local-dir checkpoints
```

The requirements use Python 3.12 or newer and PyTorch built for CUDA 13. The last command downloads the [IPE model weights](https://huggingface.co/nnuochen/IPE) into `checkpoints/` in the repository root: `appearance_regression.pt`, `appearance_classnet.pt`, `likelihood/` (with `transformer/` and `poe.pt`) and `lut/` (with `density.pt`, `friction.pt` and `stiffness.pt`). [Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers), [Qwen3-VL 8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) and [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large) are downloaded from Hugging Face on first use.

### Run IPE on a video

The following command reads density, friction and stiffness from a video on one GPU:

```bash
bash scripts/read_video.sh my_clip.mp4
```

This is the same as:

```bash
python -m ipe.infer my_clip.mp4 [--out DIR] [--props density,friction,stiffness] [--mask MASK.npz]
```

The input is a video file or a directory of frames. A video file is resampled to 16 fps, a directory is read as frames at 16 fps, and the first 81 frames are resized to 832&times;480. With `--mask` (an `.npz` file with a per-frame object mask under the key `mask`), IPE also writes the value of the masked object to `values.json`, as the median of the posterior map over the mask pixels of all frames where the object is visible. Density is given as log10 of kg/m&sup3;, friction as the friction coefficient and stiffness as log10 of Young's modulus in Pa.

The appearance prior holds two Qwen3-VL 8B networks in bf16 and SAM 2.1 on the GPU, about 36 GB of weights before activations, and frees them before Wan 2.1 1.3B is loaded.

## Training

Please refer to **[`docs/TRAINING.md`](docs/TRAINING.md)** for training the appearance prior and the kinematic likelihood.

## Evaluation

Please refer to **[`docs/EVALUATION.md`](docs/EVALUATION.md)**.

## Citation

```bibtex
@misc{chen2026ipeinversephysicsengine,
      title={IPE: Inverse Physics Engine for Video}, 
      author={Nuo Chen and Bangya Liu and Jian Zhang and Guandao Yang and Wuyang Chen and Atlas Wang and Leonidas Guibas and Gordon Wetzstein and Zhiwen Fan},
      year={2026},
      eprint={2612.06280},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.06280}, 
}
```

## Acknowledgements

This codebase builds on [Wan 2.1](https://github.com/Wan-Video/Wan2.1), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and [SAM 2.1](https://github.com/facebookresearch/sam2), loaded through Hugging Face [Diffusers](https://github.com/huggingface/diffusers), [Transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft). We thank the authors for their great work!

## License

This code is licensed under the [Apache License 2.0](LICENSE).
