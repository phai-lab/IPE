#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
GPUS=${GPUS:-$(python -c "import torch; print(','.join(str(i) for i in range(torch.cuda.device_count())))")}
IFS=, read -ra G <<< "$GPUS"
NW=${#G[@]}
OUT=outputs/likelihood/stage1
pids=()
for i in "${!G[@]}"; do
  CUDA_VISIBLE_DEVICES=${G[$i]} python -m train.likelihood.prep.precompute --stage 1 --shard $i --nshards $NW & pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
python -m train.likelihood.prep.assemble --stage 1
MG=""; [ "$NW" -gt 1 ] && MG=--multi_gpu
CUDA_VISIBLE_DEVICES=$GPUS accelerate launch --num_machines 1 --num_processes $NW $MG --mixed_precision bf16 \
  -m train.likelihood.train --data $OUT/data.json --out $OUT --start 0 --end 4000 --warmup 500 --save_every 1000
