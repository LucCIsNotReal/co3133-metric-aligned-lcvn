#!/usr/bin/env bash
set -uo pipefail
while true; do
    status="$(cat /content/logs_download.status 2>/dev/null || true)"
    if [ "$status" = "ALL_DONE" ]; then
        break
    fi
    if [ "$status" = "DOWNLOAD_FAILED" ]; then
        echo DOWNLOAD_FAILED > /content/phase_j_prep_chain.status
        exit 1
    fi
    sleep 30
done
echo PREP_LAUNCHED > /content/phase_j_prep_chain.status
cd /content/worldnav
setsid nohup bash worldnav/scripts/run_phase_h_prep.sh >/dev/null 2>&1 < /dev/null &
while true; do
    if grep -q '^done$' /content/worldnav/logs/phase_h_prep.status 2>/dev/null; then
        echo PREP_DONE > /content/phase_j_prep_chain.status
        exit 0
    fi
    if grep -q PREP_DONE /content/worldnav/logs/phase_h_prep.log 2>/dev/null; then
        echo PREP_DONE > /content/phase_j_prep_chain.status
        exit 0
    fi
    if grep -q 'Traceback' /content/worldnav/logs/phase_h_prep.log 2>/dev/null; then
        echo PREP_ERROR > /content/phase_j_prep_chain.status
        exit 1
    fi
    sleep 30
done
