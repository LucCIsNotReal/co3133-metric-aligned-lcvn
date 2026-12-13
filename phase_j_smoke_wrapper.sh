#!/usr/bin/env bash
rm -f /content/phase_j_smoke.status
bash /content/phase_j_smoke_train.sh > /content/phase_j_smoke.log 2>&1
printf '%s\n' "$?" > /content/phase_j_smoke.status
