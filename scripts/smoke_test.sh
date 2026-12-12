#!/usr/bin/env bash
# End-to-end check on a tiny fake dataset (CPU, about a minute).
# It proves the code runs; the numbers it prints mean nothing.
set -euo pipefail
cd "$(dirname "$0")/.."

SYN=data/raw/synthetic
OUT=data/prepared/synthetic
SMOKE="seed=0 device=cpu data.crop_size=64 data.seq_len=4 data.min_frames=4
       data.prepared=[$OUT] model.pretrained=false model.hidden=32
       train.epochs=2 train.batch_size=4 train.num_workers=0 train.freeze_backbone_epochs=1
       train.out_dir=runs_smoke"

python scripts/make_synthetic.py --out $SYN
python scripts/prepare_data.py --out $OUT --set \
  data.annotations=$SYN/annotation data.videos=$SYN/video data.split_file=$SYN/data_split.csv \
  data.frame_index_base=1 data.crop_size=64 data.min_frames=4

for M in frame_cnn cnn_lstm cnn_gru r3d; do
  echo "=== $M ==="
  python scripts/train.py --set $SMOKE model.name=$M
  python scripts/evaluate.py --ckpt runs_smoke/$M/best.pt --split test
done
python scripts/compare.py --runs runs_smoke --tag test
echo "SMOKE TEST PASSED"
