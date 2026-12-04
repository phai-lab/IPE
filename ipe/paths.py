from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
CHECKPOINTS = ROOT / "checkpoints"
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

WAN = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
QWEN = "Qwen/Qwen3-VL-8B-Instruct"
SAM2 = "facebook/sam2.1-hiera-large"
REVISIONS = {
    WAN: "0fad780a534b6463e45facd96134c9f345acfa5b",
    QWEN: "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    SAM2: "665f8e2ad61cf5f53d65644ff27c8ee525124610",
}


def hf_snapshot(repo_id):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id, revision=REVISIONS[repo_id])
