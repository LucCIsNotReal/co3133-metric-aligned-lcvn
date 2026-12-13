#!/usr/bin/env bash
set -euo pipefail
while [ ! -f /content/logs_download.status ]; do
  sleep 10
done
grep -q '^ALL_DONE$' /content/logs_download.status
bash /content/worldnav/worldnav/scripts/run_phase_h_prep.sh
echo CHAIN_PREP_DONE > /content/chain_prep.status
