#!/usr/bin/env bash
set -uo pipefail
cd /content
rm -f logs_download.status logs_download.log
{
  for split in train val_seen val_unseen; do
    echo "START ${split} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    wget -c -O "/content/${split}.tar" \
      "https://huggingface.co/datasets/fly1113/LCVN/resolve/main/${split}.tar"
    code=$?
    echo "DONE ${split} code=${code} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if [ "$code" -ne 0 ]; then
      echo "DOWNLOAD_FAILED" > /content/logs_download.status
      exit "$code"
    fi
  done
  echo ALL_DONE > /content/logs_download.status
} > /content/logs_download.log 2>&1
