"""Generate heuristic, retrieval, or mixed baseline predictions."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.baselines.heuristic import heuristic_actions
from worldnav.baselines.retrieval import RetrievalIndex
from worldnav.data.geometry import DEFAULT_SOURCE_STEP_SCALE


def load_manifest(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def select_rows(rows: list[dict], style: str | None = None) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    order: list[str] = []
    for row in rows:
        episode_id = row.get("episode_id")
        if not episode_id:
            continue
        if episode_id not in grouped:
            order.append(episode_id)
        grouped[episode_id].append(row)

    selected = []
    for episode_id in order:
        candidates = grouped[episode_id]
        chosen = None
        if style is not None:
            for candidate in candidates:
                if candidate.get("style") == style:
                    chosen = candidate
                    break
        selected.append(chosen or candidates[0])
    return selected


def predict_row(
    row: dict,
    method: str,
    retrieval_index: RetrievalIndex | None,
    top_m: int,
    threshold: float,
    max_steps: int,
) -> tuple[list[list[float]], str, float | None]:
    source = row.get("source", "lcvn")
    step_scale = row.get("step_scale")
    if step_scale is None:
        step_scale = DEFAULT_SOURCE_STEP_SCALE.get(
            source, DEFAULT_SOURCE_STEP_SCALE["lcvn"]
        )
    instruction = str(row.get("instruction", ""))

    def _heuristic() -> list[list[float]]:
        return heuristic_actions(
            instruction,
            source=source,
            step_scale=float(step_scale),
            max_steps=max_steps,
        )

    if method == "heuristic":
        return _heuristic(), "heuristic", None

    if retrieval_index is None:
        raise ValueError("retrieval index is required for retrieval/mixed")

    results = retrieval_index.query(
        instruction, source=source, top_m=max(1, top_m)
    )
    best = results[0] if results else None
    if method == "retrieval":
        if best is not None and best.get("actions"):
            return best["actions"], "retrieval", float(best["score"])
        return _heuristic(), "heuristic", None

    if best is not None and best.get("actions") and float(best["score"]) >= threshold:
        return best["actions"], "retrieval", float(best["score"])
    return _heuristic(), "heuristic", None


def run_baselines(
    manifest_path: Path,
    method: str,
    output_path: Path,
    retrieval_manifest: Path | None = None,
    style: str | None = None,
    limit: int = 0,
    top_m: int = 1,
    threshold: float = 0.0,
    max_steps: int = 26,
) -> dict:
    rows = load_manifest(manifest_path)
    selected = select_rows(rows, style=style)
    if limit:
        selected = selected[:limit]

    retrieval_index = None
    if method in ("retrieval", "mixed"):
        retrieval_index = RetrievalIndex.from_manifest(
            retrieval_manifest or manifest_path
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = defaultdict(int)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in selected:
            actions, used_method, score = predict_row(
                row,
                method,
                retrieval_index,
                top_m=top_m,
                threshold=threshold,
                max_steps=max_steps,
            )
            counts[used_method] += 1
            output = {
                "episode_id": row.get("episode_id"),
                "source": row.get("source"),
                "style": row.get("style"),
                "instruction": row.get("instruction", ""),
                "method": used_method,
                "retrieval_score": score,
                "actions": actions,
            }
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")

    return {
        "manifest": str(manifest_path),
        "retrieval_manifest": (
            str(retrieval_manifest) if retrieval_manifest is not None else None
        ),
        "output": str(output_path),
        "method": method,
        "episodes": len(selected),
        "methods_used": dict(counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--method", choices=("heuristic", "retrieval", "mixed"), default="mixed"
    )
    parser.add_argument("--retrieval-manifest", type=Path, default=None)
    parser.add_argument("--style", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--top-m", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=26)
    args = parser.parse_args()

    output = args.output or (
        Path("worldnav/data/predictions")
        / f"{args.manifest.stem}_{args.method}.jsonl"
    )
    summary = run_baselines(
        args.manifest,
        args.method,
        output,
        retrieval_manifest=args.retrieval_manifest,
        style=args.style,
        limit=args.limit,
        top_m=args.top_m,
        threshold=args.threshold,
        max_steps=args.max_steps,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
