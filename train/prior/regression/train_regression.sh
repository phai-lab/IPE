#!/bin/bash
set -e
CARDS=${1:-8}
[ $((16 % CARDS)) -eq 0 ] || { echo "CARDS must divide 16"; exit 2; }
cd "$(dirname "$0")/../../.."
O=outputs/prior/regression
mkdir -p $O checkpoints
RESUME=""
[ -f $O/ck_last.pt ] && RESUME="--resume $O/ck_last.pt"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m torch.distributed.run --standalone --nproc_per_node $CARDS -m ipe.prior.regression.train \
  --out $O --steps 6000 --bs 2 --accum $((16 / CARDS)) $RESUME
cp $O/ck_06000.pt checkpoints/appearance_regression.pt
