# Phase H 7B training state

- Runtime: L4 (`bore.pub:14469`; tunnel restarted 2026-11-20T09:59Z, training process survived)
- Started: 2026-11-20T06:03:30Z
- Checkpoint source: `/content/drive/MyDrive/RoboWorld/checkpoints/head_b_qwen7b_frf/head_b_step2000.pt` (step 2000 from prior A100 run)
- Resume method: new `--init-checkpoint` + `--skip-samples 32000` (exact remaining shuffled epoch order reproduced from seed 42)
- Effective batch: 4 x 4 = 16
- Remaining steps: 3403 (`ceil(54439 / 16)`)
- Save interval: 250 optimizer steps
- If runtime resets, resume from latest `head_b.pt` with `--skip-samples = 32000 + saved_step * 16`.
- Training finished: 2026-11-20T17:42:48Z (3403/3403 steps).
- Full cache/tune/eval/ZIP pipeline finished: 2026-11-20T19:44:25Z.
- Final artifacts are copied locally by `tools/copy_phase_h_artifacts.ps1`.
- Local verification: `tools/verify_phase_h_config.py` and `worldnav/scripts/validate_phase_h_zips.py` both pass.
