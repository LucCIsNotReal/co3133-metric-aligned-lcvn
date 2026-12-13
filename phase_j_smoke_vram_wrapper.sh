#!/usr/bin/env bash
rm -rf /tmp/smoke_phase_j /tmp/smoke_vram.txt /content/phase_j_smoke_vram.status
(
  while true; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null
    sleep 0.5
  done > /tmp/smoke_vram.txt
) &
sampler=$!
bash /content/phase_j_smoke_train.sh > /content/phase_j_smoke_vram.log 2>&1
code=$?
kill "$sampler" 2>/dev/null || true
printf '%s\n' "$code" > /content/phase_j_smoke_vram.status
sort -n /tmp/smoke_vram.txt | tail -1 > /content/phase_j_smoke_peak_vram_mib
printf 'PEAK_VRAM_MIB=%s\n' "$(cat /content/phase_j_smoke_peak_vram_mib)"
rm -rf /tmp/smoke_phase_j
