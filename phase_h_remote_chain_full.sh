#!/usr/bin/env bash
set -euo pipefail
TRAIN_STATUS=/content/worldnav/logs/phase_h_train.status
while true; do
  status="$(cat "$TRAIN_STATUS" 2>/dev/null || true)"
  if [ "$status" = "done" ]; then
    break
  fi
  sleep 30
done
bash /content/worldnav/worldnav/scripts/run_phase_h_full.sh
echo AUTO_FULL_DONE > /content/phase_h_auto_full.status
