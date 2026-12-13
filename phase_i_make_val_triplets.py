"""Create lightweight validation triplet caches on Colab."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/content/worldnav")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldnav.data.lcvn_dataset import load_manifest_rows
from worldnav.scripts.phase_h_core import build_triplets

DRIVE = Path("/content/drive/MyDrive/RoboWorld")
PAIRS = (
    ("data/manifests/val_seen_groups100.jsonl", DRIVE / "val_seen_triplets.json"),
    ("data/manifests/val_unseen_groups100.jsonl", DRIVE / "val_unseen_triplets.json"),
)

for manifest_rel, output in PAIRS:
    manifest = ROOT / manifest_rel
    rows = load_manifest_rows(
        manifest, limit=0, require_actions=False, require_image=True
    )
    triplets = build_triplets(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(triplets), encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest": str(manifest),
                "rows": len(rows),
                "triplets": len(triplets),
                "output": str(output),
            }
        ),
        flush=True,
    )

test_triplets = DRIVE / "phase_g_test_triplets.json"
print(
    json.dumps(
        {"test_triplets": str(test_triplets), "exists": test_triplets.is_file()}
    ),
    flush=True,
)
if not test_triplets.is_file():
    raise SystemExit("missing phase_g_test_triplets.json")
