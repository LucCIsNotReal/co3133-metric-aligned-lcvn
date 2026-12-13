"""Cache raw Head B pose/stop predictions with resumable chunks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.data.lcvn_dataset import load_manifest_rows
from worldnav.infer.head_b_infer import load_model
from worldnav.infer.prediction_cache import save_cache
from worldnav.infer.run_pipeline import _forward_batch
from worldnav.models.prompt import load_source_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument(
        "--checkpoint-file",
        type=Path,
        default=None,
        help="Load a specific checkpoint (e.g. best_seen.pt) instead of "
        "<checkpoint-dir>/head_b.pt.",
    )
    parser.add_argument("--lora-adapter", type=Path, default=None)
    parser.add_argument("--source-stats", type=Path, default=None)
    parser.add_argument("--output-npz", required=True, type=Path)
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--depth-root", type=Path, default=None)
    parser.add_argument("--depth-image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument(
        "--flow-samples",
        type=int,
        default=8,
        help="Number of flow-refiner samples to average when the checkpoint "
        "was trained with --use-flow-refiner.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--mirror-tta",
        action="store_true",
        help="Run mirrored-image TTA and map poses back before caching.",
    )
    parser.add_argument("--no-bf16", action="store_true")
    return parser.parse_args()


def _chunk_path(chunk_dir: Path, start: int) -> Path:
    return chunk_dir / f"{start:06d}.jsonl"


def _read_chunk(path: Path, expected_ids: list[str]) -> list[dict] | None:
    if not path.exists():
        return None
    try:
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError):
        return None
    if len(records) != len(expected_ids):
        return None
    if [str(item.get("episode_id")) for item in records] != expected_ids:
        return None
    return records


def _write_chunk(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    tmp.replace(path)


def main() -> None:
    args = parse_args()
    start_time = time.time()
    source_stats = load_source_stats(args.source_stats)
    rows = load_manifest_rows(
        args.manifest, limit=0, require_actions=False, require_image=True
    )
    if args.limit:
        rows = rows[: args.limit]
    episode_ids = [str(row.get("episode_id")) for row in rows]
    if len(set(episode_ids)) != len(episode_ids):
        raise ValueError("manifest contains duplicate episode_id values")

    chunk_dir = args.output_npz.parent / f"{args.output_npz.stem}_chunks"
    chunks = [
        (start, rows[start : start + args.chunk_size])
        for start in range(0, len(rows), args.chunk_size)
    ]
    completed: dict[int, list[dict]] = {}
    missing = []
    for start, chunk_rows in chunks:
        expected_ids = [str(row.get("episode_id")) for row in chunk_rows]
        records = _read_chunk(_chunk_path(chunk_dir, start), expected_ids)
        if records is None:
            missing.append((start, chunk_rows))
        else:
            completed[start] = records
    print(
        json.dumps(
            {
                "rows": len(rows),
                "chunks": len(chunks),
                "completed_chunks": len(completed),
                "missing_chunks": len(missing),
            }
        ),
        flush=True,
    )

    if missing:
        model, processor = load_model(args)
        try:
            for chunk_index, (start, chunk_rows) in enumerate(missing, 1):
                records = []
                for offset in range(0, len(chunk_rows), args.batch_size):
                    batch_rows = chunk_rows[offset : offset + args.batch_size]
                    raw = _forward_batch(
                        model, processor, batch_rows, source_stats, args
                    )
                    for row, item in zip(batch_rows, raw):
                        records.append(
                            {
                                "episode_id": str(row.get("episode_id")),
                                "source": item["source"],
                                "poses": item["poses"].tolist(),
                                "stops": item["stops"].tolist(),
                            }
                        )
                _write_chunk(_chunk_path(chunk_dir, start), records)
                completed[start] = records
                print(
                    json.dumps(
                        {
                            "saved_chunk": start,
                            "chunk": chunk_index,
                            "missing": len(missing),
                            "processed": min(start + len(chunk_rows), len(rows)),
                            "elapsed_s": round(time.time() - start_time, 1),
                        }
                    ),
                    flush=True,
                )
        finally:
            del model, processor
            torch.cuda.empty_cache()

    ordered = [record for start, _ in chunks for record in completed[start]]
    save_cache(
        args.output_npz,
        [str(item["episode_id"]) for item in ordered],
        [str(item["source"]) for item in ordered],
        ordered,
    )
    print(
        json.dumps(
            {
                "cache": str(args.output_npz),
                "episodes": len(ordered),
                "elapsed_s": round(time.time() - start_time, 1),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
