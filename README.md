# HelmetWatch-KH

![Methodology](docs/methodology-diagram.png)

Track-level helmet use recognition for motorcycle riders with CNN + RNN models.
Deep Learning course project, Group 7 (ITC, M2-ECS). The pipeline is drawn in
[`docs/methodology-diagram.png`](docs/methodology-diagram.png) (also as PDF and SVG).

**Task.** For each tracked motorcycle in a 10 s clip, take T crops of it over time and predict
whether every rider on it wears a helmet (`y_all`, the primary task) or, as an extra, whether the driver does (`y_driver`).

## Models

| Name in config | Model | Temporal part |
|---|---|---|
| `frame_cnn` | M0 ResNet-18 per frame, scores averaged | none (baseline) |
| `cnn_lstm` | M1 ResNet-18 + bidirectional LSTM | LSTM |
| `cnn_gru` | M2 ResNet-18 + bidirectional GRU | GRU |
| `r3d` | M3 3D ResNet-18 (optional) | 3D convolutions |

## Layout

```
configs/default.yaml       every setting, with comments
helmetwatch/               the package (labels, annotations, prepare, dataset, models, metrics)
scripts/prepare_data.py    1. cut tracks out of the videos into 112x112 crop sequences
scripts/train.py           2. train one model, keep the best checkpoint by val macro F1
scripts/evaluate.py        3. metrics + per-track predictions on a split
scripts/compare.py         4. one comparison table for the report
scripts/run_tracker.py     own clips: YOLO + ByteTrack tracks and a labelling sheet (needs ultralytics)
scripts/merge_labels.py    own clips: filled sheet -> HELMET-style annotation CSV
scripts/make_synthetic.py  tiny fake dataset for the smoke test
scripts/smoke_test.sh      runs everything end to end on the fake data
```

## Quick start

```bash
pip install -r requirements.txt
bash scripts/smoke_test.sh        # about 1 minute on CPU, ends with "SMOKE TEST PASSED"
```

The smoke test was run on 12 Dec 2026 (CPU, torch 2.15) and passed for all four models,
including fine-tuning from a checkpoint. Its numbers come from fake data and mean nothing.

## Real data: Myanmar HELMET

1. Download from https://osf.io/4pwj8/ (CC BY 4.0, about 27 GB). Unzip into `data/raw/HELMET/`.
2. **Check the file format first.** The code assumes the annotation CSVs have the columns
   `video_id, frame_id, track_id, x, y, w, h, label`, that frames are counted from 1, that clips
   are named `<video_id>.mp4`, and that `data_split.csv` has `video_id` and `split` columns.
   These are guesses. If anything differs, change `data.columns`, `data.frame_index_base`,
   `data.video_pattern` and `data.split_columns` in the config; no code changes should be needed.
3. Prepare crops once (then share `data/prepared/helmet`, a few GB, with the group):
   ```bash
   python scripts/prepare_data.py --out data/prepared/helmet
   ```
4. Train and evaluate each model:
   ```bash
   for M in frame_cnn cnn_lstm cnn_gru; do
     python scripts/train.py --set model.name=$M
     python scripts/evaluate.py --ckpt runs/$M/best.pt --split test
   done
   python scripts/compare.py --runs runs --tag test
   ```
   On Colab or Kaggle, a T4 GPU with batch size 16 and T = 16 should be enough. Lower
   `train.batch_size` if you run out of memory.

## Own data: Phnom Penh clips (Cambodia bonus)

1. Film at 1080p, cut into 10 s clips at 10 fps, e.g.
   `ffmpeg -i in.mp4 -vf fps=10 -f segment -segment_time 10 -reset_timestamps 1 clips/pp_j1_%03d.mp4`
2. Track motorcycles and make the labelling sheet:
   `pip install ultralytics && python scripts/run_tracker.py --videos data/raw/kh/clips --out data/raw/kh`
   (not covered by the smoke test).
3. Fill `labels_todo.csv` by looking at each preview: `driver` = h or n, `passengers` like `P1:h`,
   `skip` = y for bad tracks. Then `python scripts/merge_labels.py --dir data/raw/kh`.
4. Write `data/raw/kh/split.csv` (`video_id,split`) so that **each junction is in one split only**.
5. Prepare, then test zero-shot and after fine-tuning:
   ```bash
   python scripts/prepare_data.py --out data/prepared/kh --source kh --set \
     data.annotations=data/raw/kh/annotations.csv data.videos=data/raw/kh/clips \
     data.split_file=data/raw/kh/split.csv data.frame_index_base=0
   python scripts/evaluate.py --ckpt runs/cnn_lstm/best.pt --split test \
     --set "data.prepared=[data/prepared/kh]" --tag kh_zero_shot
   python scripts/train.py --init runs/cnn_lstm/best.pt --set model.name=cnn_lstm \
     "data.prepared=[data/prepared/kh]" train.epochs=10 train.lr=1e-4 train.out_dir=runs_kh
   python scripts/evaluate.py --ckpt runs_kh/cnn_lstm/best.pt --split test --tag kh_finetuned
   ```

**Privacy:** keep raw footage private. Blur faces and number plates in any image or video you show
in the report or presentation.

## Metrics

Macro F1 is the main metric (classes are imbalanced). We also report recall and precision for
`no_helmet`, accuracy, the confusion matrix, parameters and time per track.

## Credit

F. W. Siebert and H. Lin, "Detecting motorcycle helmet use with deep learning," *Accident Analysis
and Prevention*, vol. 134, 105319, 2020. HELMET dataset, DOI 10.17605/OSF.IO/4PWJ8 (CC BY 4.0).
