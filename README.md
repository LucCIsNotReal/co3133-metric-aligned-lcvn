# Metric-Aligned Open-Loop Visual Navigation

Code, artifacts, and LaTeX sources for the CO3133 Deep Learning course project:

> **Metric-Aligned Open-Loop Visual Navigation: Parallel Trajectory Regression,
> Cross-Scale Adaptation, and Out-of-Fold Gated Ensembling for Multi-Embodiment Robots**

This directory contains the Springer LNCS manuscript (`paper.tex`, `sections/`,
`references.bib`) plus this reproduction guide for the original `worldnav/`
Python package implemented for the project. The full technical description is
in the paper; this README is the practical “how do I run it?” companion.

> **Scope.** The verified results in the paper come from Phases G, H, I, and I2.
> Phase J is the packaging/audit phase. All numbers below are copied from the
> committed artifact reports under `artifacts/` and are **not** re-estimated here.

---

## 1. Headline results

Evaluated with the official LCVN metric (ATE, RPE, FRF, HTF, Success Rate, and
the composite `Score`). The headline unseen-transfer result is Phase H
`cross_scale` with the six-model pooled ensemble; the best seen-source
composites come from Phase G per-source tuning. The `cross_scale` gain is
measured against the non-scaled 7B TTA baseline.

| Split / Source | Baseline (Phase G) | Final verified | Notes |
|---|---:|---:|---|
| `val_unseen` / `tartan_drive` (unseen) | 56.2285 | **60.3181** | SR 0.2400 → **0.4300**, HTF **0.9733** |
| `scand` | — | **52.5844** | best seen-source composite |
| `recon` | — | **46.7063** | peak with Phase G tuning |
| `sacson` | — | **40.0690** | |
| `stanford` | — | **39.7662** | |
| 5-source mean `cross_scale` gain | — | **+0.5280** | wins on 5/5 sources |

Phase I2 is intentionally reported as a **negative result**: every per-source
out-of-fold delta was between −0.3437 and −1.8436, so the OOF gate rejected all
I2 candidates and kept the accepted Phase I configuration.

Exact per-source tables are in `artifacts/phase_h/phase_h_metrics_table.tsv`,
`artifacts/phase_h/phase_i_metrics_table.tsv`, and
`artifacts/phase_h/phase_i2_metrics_table.tsv`.

---

## 2. Repository layout

```
robot-graduated-openVLA/
├── worldnav/                    # original project package (this work)
│   ├── data/                    # LCVN streaming extraction, geometry, manifests, datasets
│   ├── baselines/               # heuristic / retrieval / text-only lower bounds
│   ├── models/                  # Qwen2.5-VL wrapper, OFT Head B, LoRA, prompt/parser
│   ├── train/                   # Head A / Head B / source-classifier training + losses
│   ├── infer/                   # prediction caching and single-model inference
│   ├── eval/                    # official-metric parity, post-processing, MBR, submission I/O
│   ├── scripts/                 # phase drivers, per-source tuners, ZIP validation
│   ├── configs/                 # frozen source statistics and post-processing configs
│   └── tests/                   # CPU-first regression suite for Phases A–K
├── data/                        # generated manifests, triplets, prediction caches (not source)
├── artifacts/                   # verified phase reports, configs, ZIP checks, logs
├── reports/BTL_DL/lcvn_paper/   # this LNCS paper (source + PDF)
├── tools/                       # local orchestration / OOF cross-validation helpers
└── LCVN/                        # upstream LCVN dataset/reference code (external)
```

### `worldnav/` subpackages

| Package | Responsibility |
|---|---|
| `worldnav.data` | Stream-extract LCVN `.tar` shards, convert global poses to local metric poses, unwrap yaw, detect source from episode ID, build grouped manifests. |
| `worldnav.baselines` | Heuristic, image/text retrieval, and text-only VLM lower bounds. |
| `worldnav.models` | `Qwen2.5-VL` loading, in-place LoRA injection, `TrajectoryRegressionHead` (OFT Head B, `Q=32`), prompts, action parser. |
| `worldnav.train` | Head A autoregressive training, Head B parallel-regression training, metric-aware losses, source classifier. |
| `worldnav.infer` | Cached inference (`cache_predictions.py`), Head A/Head B inference, end-to-end pipeline. |
| `worldnav.eval` | Metric parity with the official scorer, coordinate-search post-processing, pooled MBR, Mirror TTA merge, submission generation/repair. |
| `worldnav.scripts` | Phase drivers and per-source tuners (Phases G/H/I), ZIP validator, PEFT/torchao patch. |
| `worldnav.configs` | `source_stats_train.json` (train-only statistics), `postprocess_phase_i.json`, `postprocess_phase_i2.json`, etc. |
| `worldnav.tests` | Phase A–K regression tests: geometry parity, reflection invariance, cache serialization, OOF gate, runtime checks. |

---

## 3. Environment

The pipeline is designed for Linux/Colab with an NVIDIA GPU. Training was run on
**A100-40GB** and **L4-24GB** at `bfloat16`; evaluation and post-processing are
CPU-friendly once prediction caches exist.

### Core requirements

- Python **3.10+** (the official runs used Colab Python 3.13)
- PyTorch **2.x** with CUDA (the legacy top-level `pyproject.toml` pins
  `torch==2.2.0` for OpenVLA; Qwen2.5-VL needs a newer stack)
- `transformers >= 4.49` (for `Qwen2_5_VLForConditionalGeneration`)
- `peft`, `accelerate`, `torchvision`, `numpy`, `scipy`, `Pillow`
- Optional for Phase J depth: `transformers` depth heads
  (`depth-anything/Depth-Anything-V2-Small-hf`)

A minimal install for the project code:

```bash
pip install "torch>=2.4" torchvision --index-url https://download.pytorch.org/whl/cu121
pip install "transformers>=4.49" peft accelerate numpy scipy Pillow
pip install pytest
```

### Known Colab / PEFT issue

Colab images may ship a `torchao` version below PEFT’s minimum gate, which makes
`peft/import_utils.py` raise an `ImportError` during LoRA injection even when
`torchao` is unused. The project patches this deterministically:

```bash
python worldnav/scripts/patch_peft_torchao.py
```

Run this once at the start of any fresh GPU session (the phase drivers already
call it). The patch is idempotent.

### Paths

The cloud drivers assume:

```
/content/worldnav                 # repository root
/content/drive/MyDrive/RoboWorld  # caches, checkpoints, submissions
```

Set `WORLDNAV_ROOT` (where supported) or edit the `ROOT`/`DRIVE` variables in
the shell drivers for a local layout. Local examples below assume you run from
the repository root.

---

## 4. Data access

The benchmark is **`fly1113/LCVN`** on Hugging Face:

- Dataset: <https://huggingface.co/datasets/fly1113/LCVN>
- Reference code / task description: <https://github.com/F1y1113/LCVN>

The public release provides `train.tar`, `val_seen.tar`, and `val_unseen.tar`;
the challenge test archive is distributed separately by the RoboWorld/WorldNav
track. Follow the dataset card and the competition terms for access. We do not
redistribute raw LCVN data in this repository; only derived manifests,
prediction caches, and aggregate metrics are included.

### Stream-extraction (no full 85 GB materialization)

```bash
# One split at a time; keep only I0 plus normalized pose arrays.
python worldnav/data/prepare_lcvn.py \
  --tar data/lcvn/train.tar --split train \
  --output-root data/extracted \
  --manifest data/manifests/train.jsonl \
  --source-stats worldnav/configs/source_stats.json

python worldnav/data/prepare_lcvn.py \
  --tar data/lcvn/val_seen.tar --split val_seen \
  --output-root data/extracted \
  --manifest data/manifests/val_seen.jsonl \
  --source-stats worldnav/configs/source_stats.json

python worldnav/data/prepare_lcvn.py \
  --tar data/lcvn/val_unseen.tar --split val_unseen \
  --output-root data/extracted \
  --manifest data/manifests/val_unseen.jsonl \
  --source-stats worldnav/configs/source_stats.json
```

### Grouped validation subsets (leakage-safe)

All three instruction styles of a trajectory share the same `I0`. Grouping keeps
them together so the scene never crosses a split boundary:

```bash
python worldnav/data/make_grouped_subset.py \
  --manifest data/manifests/val_seen.jsonl \
  --output data/manifests/val_seen_groups100.jsonl \
  --groups 100 --seed 0

python worldnav/data/make_grouped_subset.py \
  --manifest data/manifests/val_unseen.jsonl \
  --output data/manifests/val_unseen_groups100.jsonl \
  --groups 100 --seed 0
```

If you received the test archive as a ZIP:

```bash
python worldnav/data/prepare_test.py \
  --zip /path/to/test.zip --split test \
  --output-root data/extracted \
  --manifest data/manifests/test.jsonl
```

Source labels for the test split can be assigned deterministically from episode
IDs (`detect_source_from_id`) or with the trained classifier
(`worldnav/infer/source_cls_infer.py`), producing
`data/manifests/test_with_source.jsonl`.

---

## 5. Reproducing the phases (A–J)

Each phase is idempotent and checkpointed. The shell drivers skip finished steps
via `.done` markers or existing cache files, so a preempted session can be
restarted safely.

### Phase A — Geometry and metric parity

Implemented in `worldnav/data/geometry.py`, `worldnav/eval/metric.py`, and
`worldnav/eval/local_scorer.py`. Verify parity before any training:

```bash
python -m pytest worldnav/tests/test_phase_a.py -q
```

### Phase B — Lower-bound baselines

```bash
python -m worldnav.baselines.run_baselines \
  --manifest data/manifests/val_seen_groups100.jsonl \
  --method mixed \
  --output artifacts/phase_b/val_seen_baselines.jsonl
```

### Phase C — Autoregressive Head A (diagnostic)

```bash
python worldnav/train/train_head_a.py \
  --train-manifest data/manifests/train.jsonl \
  --val-manifest data/manifests/val_seen_groups100.jsonl \
  --output-dir /path/to/checkpoints/head_a
```

Head A exposes the step-index drift, latency, and format-drift problems that
motivate the parallel Head B.

### Phases D–E — 3B Head B training (parallel regression)

The full 3B pipeline is in `worldnav/scripts/run_phase_d.sh`. The core training
call is:

```bash
python worldnav/train/train_head_b.py \
  --model-name Qwen/Qwen2.5-VL-3B-Instruct \
  --train-manifest data/manifests/train.jsonl \
  --val-manifest data/manifests/val_seen_groups100.jsonl \
  --output-dir /path/to/checkpoints/head_b_merged24k \
  --source-stats worldnav/configs/source_stats_train.json \
  --image-size 392 --max-poses 32 --max-seq-len 1024 \
  --train-lora --lora-r 16 --lora-alpha 32 \
  --metric-loss --action-loss --frf-loss --frf-weight 0.5 \
  --mirror-prob 0.5 \
  --epochs 1 --batch-size 4 --grad-accum 4 --lr 1e-4 \
  --save-steps 500
```

The paper’s 3B branches are `merged24k`, `e2e`, and `v2_392` (the last uses
`--image-size 392` for landmark-sensitive scenes).

### Phase F — Multi-checkpoint blending

```bash
python worldnav/scripts/tune_phase_f_blend.py --help
python worldnav/scripts/tune_phase_f_3way.py --help
python worldnav/scripts/finalize_phase_f.py --help
```

Blending reduces variance before Mirror TTA and the 7B branch are introduced.

### Phase G — Mirror TTA and per-source tuning

Generate horizontally flipped predictions, then run the per-source coordinate
search over `stop_threshold`, `step_mult`, `shrink_factor`, and related
post-processing knobs:

```bash
python worldnav/scripts/generate_mirror_tta_cache.py \
  --manifest data/manifests/val_seen_groups100.jsonl \
  --checkpoint-dir /path/to/checkpoints/head_b_merged24k \
  --source-stats worldnav/configs/source_stats_train.json \
  --output-cache data/cache_preds/head_b_merged24k_mirror_val_seen_392.npz \
  --image-size 392

python worldnav/scripts/tune_phase_g_per_source.py \
  --val-seen data/manifests/val_seen_groups100.jsonl \
  --val-unseen data/manifests/val_unseen_groups100.jsonl \
  --cache-dir data/cache_preds \
  --train-manifest data/manifests/train.jsonl \
  --source-stats worldnav/configs/source_stats_train.json \
  --output-config worldnav/configs/postprocess_phase_g.json \
  --output-report artifacts/phase_g/phase_g_tune_report.json
```

Submission generation and safety repair (Phase G):

```bash
python worldnav/scripts/generate_phase_g_submission.py \
  --manifest data/manifests/test_with_source.jsonl \
  --cache-dir data/cache_preds \
  --train-manifest data/manifests/train.jsonl \
  --source-stats worldnav/configs/source_stats_train.json \
  --config worldnav/configs/postprocess_phase_g.json \
  --output-dir artifacts/phase_g/zips \
  --prefix test_phase_g_per_source_optimal \
  --triplet-cache data/triplets/phase_g_test_triplets.json

python worldnav/eval/repair_submission.py \
  --input-zip artifacts/phase_g/zips/test_phase_g_per_source_optimal.zip \
  --output-zip artifacts/phase_g/zips/test_phase_g_per_source_optimal_fixed.zip \
  --member test.json --max-hypot 2.45 --max-yaw 6.28
```

### Phase H — 7B FRF head and `cross_scale`

Train the 7B branch with the same metric-aware objective. In the recorded run,
an A100 session saved `head_b_step2000.pt` after 2,000 optimizer steps
(32,000 samples), then training resumed on an L4 with the **same epoch
permutation**:

```bash
python worldnav/train/train_head_b.py \
  --model-name Qwen/Qwen2.5-VL-7B-Instruct \
  --train-manifest data/manifests/train.jsonl \
  --output-dir /path/to/checkpoints/head_b_qwen7b_frf \
  --source-stats worldnav/configs/source_stats_train.json \
  --image-size 392 --max-poses 32 --max-seq-len 1024 \
  --train-lora --lora-r 32 --lora-alpha 64 --grad-checkpoint \
  --metric-loss --action-loss --frf-loss --frf-weight 0.5 --frf-beta 4.0 \
  --mirror-prob 0.5 \
  --epochs 1 --batch-size 2 --grad-accum 8 --lr 1e-4 \
  --save-steps 250

# Resume example (A100 step 2000 → L4 continuation):
python worldnav/train/train_head_b.py ... \
  --init-checkpoint /path/to/checkpoints/head_b_qwen7b_frf/head_b_step2000.pt \
  --skip-samples 32000 --seed 42
```

`--skip-samples 32000` skips the already-consumed prefix of the seed-42
shuffled epoch; for a later reset use
`--skip-samples $((32000 + 16 * saved_step))`. This reproduces the exact
remaining 3,403 optimizer steps with zero duplication.

After caching 7B and mirror predictions, tune per source and evaluate the two
aggregation modes:

```bash
python worldnav/scripts/tune_phase_h_per_source.py \
  --val-seen data/manifests/val_seen_groups100.jsonl \
  --val-unseen data/manifests/val_unseen_groups100.jsonl \
  --cache-dir data/cache_preds \
  --train-manifest data/manifests/train.jsonl \
  --source-stats worldnav/configs/source_stats_train.json \
  --output-config worldnav/configs/postprocess_phase_h.json \
  --output-report artifacts/phase_h/phase_h_tune_report.json

python worldnav/scripts/evaluate_phase_h.py \
  --val-seen data/manifests/val_seen_groups100.jsonl \
  --val-unseen data/manifests/val_unseen_groups100.jsonl \
  --cache-dir data/cache_preds \
  --train-manifest data/manifests/train.jsonl \
  --source-stats worldnav/configs/source_stats_train.json \
  --config worldnav/configs/postprocess_phase_h.json \
  --mode-override none \
  --output artifacts/phase_h/phase_h_metrics_cross_scale.json
```

`--mode-override none` is the `cross_scale` path; `--mode-override tta_support`
is the 7B-TTA comparison. The full driver (`run_phase_h_full.sh`) generates both
submissions, repairs them, and runs the ZIP audit.

### Phase I — Out-of-fold tuning (no test leakage)

Phase I adds grouped OOF selection for `yaw_shrink`, `smooth_xy`,
`tangent_blend`, `shrink_factor`, and `deadband_deg`. Tuning only sees
validation triplets; the test split is never inspected.

```bash
python worldnav/scripts/tune_phase_h_per_source.py \
  --val-seen data/manifests/val_seen_groups100.jsonl \
  --val-unseen data/manifests/val_unseen_groups100.jsonl \
  --val-seen-triplets data/triplets/val_seen_triplets.json \
  --val-unseen-triplets data/triplets/val_unseen_triplets.json \
  --cache-dir data/cache_preds \
  --train-manifest data/manifests/train.jsonl \
  --source-stats worldnav/configs/source_stats_train.json \
  --output-config worldnav/configs/postprocess_phase_i.json \
  --output-report artifacts/phase_h/phase_i_tune_report.json \
  --output-metrics artifacts/phase_h/phase_i_tune_metrics.json \
  --workers 16 --fast-top-k 5 --rounds 2

python worldnav/scripts/evaluate_phase_h.py \
  --val-seen data/manifests/val_seen_groups100.jsonl \
  --val-unseen data/manifests/val_unseen_groups100.jsonl \
  --val-seen-triplets data/triplets/val_seen_triplets.json \
  --val-unseen-triplets data/triplets/val_unseen_triplets.json \
  --cache-dir data/cache_preds \
  --train-manifest data/manifests/train.jsonl \
  --source-stats worldnav/configs/source_stats_train.json \
  --config worldnav/configs/postprocess_phase_i.json \
  --output artifacts/phase_h/phase_i_metrics_eval.json
```

The Windows wrapper `tools/run_phase_i_local.ps1` reproduces the same flow,
including submission generation and ZIP validation.

### Phase I2 — 5-fold OOF acceptance gate

`tools/cv_phase_i2.py` runs per-source grouped 5-fold cross-validation. For each
fold it tunes on the other four folds and scores the held-out fold. A candidate
update is written to `postprocess_phase_i2.json` **only if** its weighted OOF
score beats the Phase I baseline:

```bash
python tools/cv_phase_i2.py \
  --init-config worldnav/configs/postprocess_phase_i.json \
  --workers 16 --folds 5 --seed 42
```

The verified outcome was `accepted=false` for all five sources, with OOF deltas
from −0.3437 to −1.8436; the accepted Phase I config was retained. This is the
paper’s main evidence against post-processing overfitting.

### Phase J — Packaging, dependency smoke test, and ZIP audit

```bash
python worldnav/scripts/patch_peft_torchao.py

python worldnav/scripts/generate_depth_maps.py \
  --manifests data/manifests/train.jsonl \
  --output-dir data/depth_224 \
  --depth-size 224 --batch-size 64 --num-workers 4

python worldnav/scripts/validate_phase_h_zips.py \
  --zip artifacts/phase_h/zips/test_phase_i_frf_htf_fixed.zip \
  --output artifacts/phase_h/phase_i_zip_check.json
```

`validate_phase_h_zips.py` enforces exactly 15,303 episodes, the `test.json`
member, non-empty action lists, finite values, and the server bounds
(`||Δp||₂ ≤ 2.45 m`, `|Δψ| ≤ 6.28 rad`).

The full cloud driver for the RGB-D temporal variant is
`worldnav/scripts/run_phase_j_colab.sh`.

### Quick local smoke test

If `data/cache_preds/` and `artifacts/phase_h/postprocess_phase_h.json` are
present, evaluation runs without a GPU:

```bash
python worldnav/scripts/evaluate_phase_h.py \
  --val-seen data/manifests/val_seen_groups100.jsonl \
  --val-unseen data/manifests/val_unseen_groups100.jsonl \
  --cache-dir data/cache_preds \
  --train-manifest data/manifests/train.jsonl \
  --source-stats worldnav/configs/source_stats_train.json \
  --config artifacts/phase_h/postprocess_phase_h.json \
  --output /tmp/phase_h_check.json
```

---

## 6. Checkpoints and cached predictions

Checkpoints are not stored in git due to file size; trained model checkpoints and artifacts are hosted on Google Drive:
- **Model Checkpoints (Google Drive):** <https://drive.google.com/drive/folders/1dEcBwfauR8XLdAO3dfnaZrdJiKTZ8Xwu?usp=drive_link>

Each checkpoint directory contains
`head_b.pt` (Head B weights + `lora_state_dict`) and the saved processor
configuration. The recorded model pool is:

| Cache tag | Backbone | Resolution | Role |
|---|---|---:|---|
| `head_b_merged24k` | Qwen2.5-VL-3B | 256 | 3B merged 24k branch |
| `head_b_e2e` | Qwen2.5-VL-3B | 256 | 3B end-to-end branch |
| `head_b_e2e_v2_392` | Qwen2.5-VL-3B | 392 | landmark-sensitive 3B branch |
| `head_b_e2e_v2_392_mirror` | Qwen2.5-VL-3B | 392 | Mirror TTA of the 3B v2 branch |
| `head_b_qwen7b` | Qwen2.5-VL-7B | 392 | 7B FRF head |
| `head_b_qwen7b_mirror` | Qwen2.5-VL-7B | 392 | Mirror TTA of the 7B head |

`cache_predictions.py` writes one `.npz` per manifest/split and supports
`--checkpoint-file` (for example `best_seen.pt`) and `--mirror-tta`.
Cached predictions let the tuning/evaluation stages be reproduced on CPU.

---

## 7. Tests

The regression suite is CPU-first and skips PyTorch-dependent tests when the
stack is unavailable:

```bash
python -m pytest worldnav/tests -q
# or a specific phase
python -m pytest worldnav/tests/test_phase_g.py -q
```

Coverage highlights:
- `test_phase_a.py`: local-frame transforms, unwrapped yaw, official-metric parity.
- `test_phase_b.py`, `test_phase_c.py`: baselines and action parsing.
- `test_phase_e.py`: Head B shapes, LoRA filtering, loss differentiability.
- `test_phase_g.py`: left–right reflection invariance and MBR consistency.
- `test_phase_i2.py`: OOF acceptance gate.
- `test_phase_j.py`, `test_prediction_cache.py`: runtime checks and cache
  serialization.
- `test_phase_k_*.py`: Phase K data/model/integration scaffolding.

Additional audits:

```bash
python tools/verify_phase_h_config.py
python tools/verify_phase_h_offline.py
python tools/verify_phase_j_caches.py
```

---

## 8. Reused vs. original components

### Reused open-source components

- **LCVN dataset and official metric definition** — Dong et al., *Language-
  Conditioned World Modeling for Visual Navigation* (NeurIPS 2026). The
  `worldnav.eval.metric` / `local_scorer` implementations follow the official
  evaluator’s ATE, RPE, FRF, HTF, and composite-score definitions.
- **Qwen2.5-VL** — Alibaba Qwen team; used as the frozen vision–language
  backbone for both the 3B and 7B branches.
- **LoRA** — Hu et al.; implemented through Hugging Face PEFT (`r=16, α=32` for
  3B; `r=32, α=64` for 7B).
- **OpenVLA-OFT-style parallel action head** — Kim et al.; the design of the
  `Q=32` query-token regression head is inspired by OpenVLA-OFT, reimplemented
  for continuous 3-DoF trajectory regression in `worldnav.models`.
- **Minimum Bayes Risk decoding** — Kumar & Byrne; used for pooled ensemble
  consensus in `worldnav.eval.mbr`.
- **Baseline repositories** — the surrounding workspace vendors upstream
  OpenVLA / QVLA / LCVN reference code for comparison; those directories retain
  their original licenses.

### Original to this project

- The complete `worldnav/` package: streaming LCVN extraction, cross-embodiment
  geometry and normalization (`source_stats_train.json`, `cross_scale`), Head B
  regression head and metric-aware losses, Mirror TTA pipeline, per-source
  coordinate search, pooled MBR weighting with enforced mirror symmetry, the
  grouped OOF acceptance gate, phase drivers, regression tests, and submission
  repair/audit tooling.
- The experimental design, verification protocol, and every reported metric in
  the paper (Phases G, H, I, I2, J).

---

## 9. Licensing and data-use notes

- The project code in `worldnav/` is provided for coursework and research
  reproduction. Check the repository-level license before redistribution.
- **LCVN data is not redistributed here.** Access and use are governed by the
  dataset card at <https://huggingface.co/datasets/fly1113/LCVN> and the
  RoboWorld/WorldNav challenge terms. Do not upload raw frames or trajectories.
- Reused upstream projects remain under their respective licenses; see the
  vendored directories and their `LICENSE` files.
- The paper cites the LCVN dataset, Qwen2.5-VL, LoRA, OpenVLA-OFT, MBR, and the
  navigation baselines used for comparison.

---

## 10. Paper sources

Compile the LNCS manuscript from `reports/BTL_DL/lcvn_paper/`:

```bash
pdflatex paper.tex
bibtex paper
pdflatex paper.tex
pdflatex paper.tex
```

Requirements: a TeX distribution with `llncs.cls` (Springer LNCS) and
`splncs04.bst`. `paper.pdf` is included for convenience; regenerate it after
editing the sources.

Key files:

- `paper.tex` — LNCS front matter, packages, abstract/keywords, section inputs.
- `sections/sec1_introduction.tex` … `sec7_conclusion.tex` — manuscript body.
- `references.bib` — bibliography (`splncs04` style).
- `PAPER_OUTLINE_AND_PROMPTS.md` — original writing plan and prompts.
