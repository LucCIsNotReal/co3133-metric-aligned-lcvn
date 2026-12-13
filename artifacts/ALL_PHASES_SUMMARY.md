# WorldNav (LCVN) — Tổng hợp Log & Kết quả các Phase cũ (Phase G → Phase J)

## 1. Bảng điểm chính thức trên CodaBench Test (Phase 2 — 15,303 episodes)

| Phase | Mô tả ngắn | File ZIP đã nộp | Score | SR | ATE (m) | RPE (m) | FRF | HTF |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase G.1** | 3B RGB Ensemble + Hybrid Blend | `test_phase_f_3way_ensemble_fixed.zip` / `phase_g` | 48.963426 | 0.4374 | ~1.78 | 0.2599 | ~0.583 | 0.8575 |
| **Phase H** | Cross-Scale 7B + 3B + Soft-Fréchet + Fix Step-1 | `test_phase_h_cross_scale_fixed.zip` | 49.046189 | 0.457623 | 1.742069 | 0.223683 | 0.583416 | 0.854791 |
| **Phase I** *(Kỷ lục)* | Mở khóa FRF/HTF (`shrink`, `yaw_shrink=0.75`) + `pooled_mbr` | `test_phase_i_frf_htf_fixed.zip` | **49.518144** | 0.485395 | **1.737185** | **0.222091** | **0.585450** | 0.857319 |
| **Phase I.2** | 5-Fold Group CV + `smooth_xy` + `tangent_blend` (Fallback -> Phase I) | `test_phase_i2_kinematic_fixed.zip` *(trùng SHA-256 Phase I)* | *(49.518144)* | — | — | — | — | — |
| **Phase J** | 8-Model Cross-Modal (`+3B RGB-D Temporal`) | `test_phase_j_8model_fixed.zip` | 49.463768 | **0.485591** | 1.739863 | 0.222095 | 0.584701 | **0.857343** |

---

## 2. Bảng điểm Exact Fréchet theo từng Source trên Validation (`val_seen_groups100` & `val_unseen_groups100`)

| Source | Split | Phase G (tuned) | Phase H (`cross_scale`) | Phase I (`frf_htf`) | Phase J (`3B RGB-D` standalone) | Phase J (`8-model` ensemble) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `tartan_drive` | `val_unseen` (300) | 60.1978 | 60.3131 | 60.3181 | 56.38 *(sm=1.25)* | **60.4077** |
| `scand` | `val_seen` (75) | 50.3645 | 52.4841 | 52.5844 | 51.06 *(+2.83 vs 3B RGB)* | **52.7568** |
| `recon` | `val_seen` (75) | **46.7063** | 46.0130 | 46.0300 | 45.44 *(+0.68 vs 3B RGB)* | 46.1511 |
| `stanford` | `val_seen` (75) | **39.7662** | 39.1767 | 39.5320 | 36.39 | 39.5320 |
| `sacson` | `val_seen` (75) | **40.0690** | 38.6484 | 38.7296 | 37.50 *(+0.81 vs 7B RGB)* | 38.7296 |

---

## 3. Tóm tắt Training Logs (Colab L4)

### Phase H — `Qwen/Qwen2.5-VL-7B-Instruct` (RGB 392 + LoRA + Soft-Fréchet)
- **Steps:** 3,403 / 3,403 (resumed from step 2,000 A100 checkpoint, total 1.0 epoch on 86,439 samples, eff batch = 16).
- **Runtime:** ~11h 38m on L4 (finished `2026-11-20T17:42:48Z`).
- **Final Train Loss:** ~4.866.
- **Peak VRAM:** ~18.7 / 22.5 GB.
- **Checkpoint Drive:** `/content/drive/MyDrive/RoboWorld/checkpoints/head_b_qwen7b_frf/head_b.pt` (302 MB).
- **Raw Log:** `tmp/logs/phase_h/phase_h_train.log` & `tmp/logs/phase_h/phase_h_full.log`.

### Phase J — `Qwen/Qwen2.5-VL-3B-Instruct` (Dual-Image RGB 392 + Depth 224 + 2-Layer Temporal Head)
- **Depth Maps:** 102,342 files generated with `Depth-Anything-V2-Small-hf` on local Colab SSD (`/content/worldnav/data/depth_224`).
- **Steps:** 5,403 / 5,403 (1.0 epoch on 86,439 samples, batch 4 × grad_accum 4 = 16).
- **Finished:** `2026-11-22T18:21:33Z` (`PHASE_J_DONE`).
- **Train Loss:** ~4.675 (at step 5,180) / ~5.47 final logged batch.
- **Peak VRAM:** 20,778 MiB (~20.3 / 22.5 GB).
- **Checkpoint Drive:** `/content/drive/MyDrive/RoboWorld/checkpoints/head_b_qwen3b_rgbd_temporal/head_b.pt` (380 MB).
- **Caches (local `data/cache_preds/`):** 6 `.npz` files (SHA-256 verified: 15,303 test episodes, 300 val_seen, 300 val_unseen).

---

## 4. Danh sách file log gốc đã gom trong `tmp/logs/`
- `phase_g/`: `phase_g2_mirror_cache.log`, `phase_g2_tune.log`, `phase_g_final.log`, `phase_g_metrics.json`, `phase_g_tune_report.json`, `postprocess_phase_g.json`
- `phase_h/`: `phase_h_train.log`, `phase_h_full.log`, `phase_h_metrics_table.tsv`, `phase_h_metrics_cross_scale.json`, `phase_h_metrics_tta_support.json`, `phase_h_tune_report.json`, `postprocess_phase_h.json`, `TRAINING_STATE.md`
- `phase_i/`: `phase_i_metrics_table.tsv`, `phase_i_tune_report.json`, `phase_i_metrics_eval.json`, `postprocess_phase_i.json`, `phase_i2_oof_report.json`, `phase_i2_metrics_table.tsv`
- `phase_j/`: `phase_j_zip_check.json` (và chi tiết tổng hợp ở mục 1–3 trong file này)
