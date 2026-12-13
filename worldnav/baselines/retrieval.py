"""Pure-numpy BM25 retrieval baseline over LCVN manifests."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:  # pragma: no cover - exercised when scipy is available
    from scipy.sparse import csr_matrix
except ImportError:  # pragma: no cover
    csr_matrix = None

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "into", "is", "it", "of", "on", "or", "the", "to", "with",
    "your", "you", "then", "while", "towards", "toward",
}


def tokenize(text: str) -> list[str]:
    """Lowercase and tokenize an instruction."""
    return [
        token
        for token in _TOKEN_RE.findall(str(text).lower())
        if token not in _STOPWORDS
    ]


class RetrievalIndex:
    """BM25 index over manifest instruction rows."""

    def __init__(self, rows: list[dict], k1: float = 1.5, b: float = 0.75):
        self.rows = rows
        self.k1 = float(k1)
        self.b = float(b)
        self.tokenized = [tokenize(row.get("instruction", "")) for row in rows]
        self.doc_lengths = np.asarray(
            [len(tokens) for tokens in self.tokenized], dtype=float
        )
        self.average_length = (
            float(self.doc_lengths.mean()) if self.doc_lengths.size else 0.0
        )
        self.source_indices: dict[str, np.ndarray] = {}
        grouped: dict[str, list[int]] = defaultdict(list)
        self.row_sources = [
            str(row.get("source") or "lcvn") for row in rows
        ]
        for index, source in enumerate(self.row_sources):
            grouped[source].append(index)
        self.source_indices = {
            source: np.asarray(indices, dtype=np.int64)
            for source, indices in grouped.items()
        }
        self.inverted: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._source_inverted: dict[
            str, dict[str, tuple[np.ndarray, np.ndarray]]
        ] = {}
        document_frequency: Counter[str] = Counter()
        for index, tokens in enumerate(self.tokenized):
            counts = Counter(tokens)
            for term, frequency in counts.items():
                self.inverted[term].append((index, frequency))
                document_frequency[term] += 1
        total = max(1, len(rows))
        self.idf = {
            term: math.log(
                1.0 + (total - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in document_frequency.items()
        }
        self._matrix = None
        self._vocab: dict[str, int] = {}
        self._source_matrices = {}
        if csr_matrix is not None and self.inverted:
            self._build_sparse_matrix()

    def _source_postings(
        self, source: str
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        postings = self._source_inverted.get(source)
        if postings is None:
            postings = {}
            indices = self.source_indices[source]
            positions = {int(index): offset for offset, index in enumerate(indices)}
            for term, entries in self.inverted.items():
                selected = [
                    (index, frequency)
                    for index, frequency in entries
                    if self.row_sources[index] == source
                ]
                if not selected:
                    continue
                global_indices = np.fromiter(
                    (index for index, _ in selected), dtype=np.int64
                )
                offsets = np.fromiter(
                    (positions[index] for index, _ in selected),
                    dtype=np.intp,
                )
                frequencies = np.fromiter(
                    (frequency for _, frequency in selected), dtype=float
                )
                lengths = self.doc_lengths[global_indices]
                denominator = frequencies + self.k1 * (
                    1.0
                    - self.b
                    + self.b * lengths / max(self.average_length, 1e-9)
                )
                scores = (
                    self.idf[term]
                    * frequencies
                    * (self.k1 + 1.0)
                    / denominator
                )
                postings[term] = (offsets, scores)
            self._source_inverted[source] = postings
        return postings

    def _build_sparse_matrix(self) -> None:
        """Build a CSR matrix of per-document BM25 term weights."""
        vocab: dict[str, int] = {}
        row_indices: list[int] = []
        col_indices: list[int] = []
        values: list[float] = []
        for term, postings in self.inverted.items():
            column = vocab.setdefault(term, len(vocab))
            idf = self.idf[term]
            for index, frequency in postings:
                length = self.doc_lengths[index]
                denominator = frequency + self.k1 * (
                    1.0
                    - self.b
                    + self.b * length / max(self.average_length, 1e-9)
                )
                row_indices.append(index)
                col_indices.append(column)
                values.append(
                    idf * frequency * (self.k1 + 1.0) / denominator
                )
        matrix = csr_matrix(
            (values, (row_indices, col_indices)),
            shape=(len(self.rows), len(vocab)),
            dtype=np.float64,
        )
        self._matrix = matrix
        self._vocab = vocab
        self._source_matrices = {
            source: matrix[indices]
            for source, indices in self.source_indices.items()
        }

    def _query_sparse(
        self,
        query_tokens: list[str],
        source: str | None,
        top_m: int,
        source_bonus: float,
        source_filter: bool,
    ) -> list[dict]:
        query_terms = sorted(
            {term for term in query_tokens if term in self._vocab}
        )
        if not query_terms:
            return []
        query_vector = np.zeros(len(self._vocab), dtype=np.float64)
        query_vector[[self._vocab[term] for term in query_terms]] = 1.0
        if source_filter and source in self._source_matrices:
            scores = np.asarray(
                self._source_matrices[source] @ query_vector
            ).ravel()
            candidate_indices = self.source_indices[source]
        else:
            scores = np.asarray(self._matrix @ query_vector).ravel()
            candidate_indices = np.arange(len(self.rows), dtype=np.int64)
            if (
                source is not None
                and source in self.source_indices
                and scores.size
                and float(scores.max()) > 0.0
            ):
                scores[self.source_indices[source]] += source_bonus
        if scores.size == 0 or float(scores.max()) <= 0.0:
            return []
        order = np.argsort(-scores)[: min(top_m, scores.size)]
        results = []
        for offset in order:
            score = float(scores[int(offset)])
            if score <= 0.0:
                continue
            row = self.rows[int(candidate_indices[int(offset)])]
            results.append(
                {
                    "score": score,
                    "episode_id": row.get("episode_id"),
                    "source": row.get("source"),
                    "style": row.get("style"),
                    "instruction": row.get("instruction", ""),
                    "actions": row.get("actions", []),
                }
            )
        return results

    @classmethod
    def from_manifest(cls, path: Path, limit: int = 0) -> "RetrievalIndex":
        rows: list[dict] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not row.get("actions"):
                    continue
                rows.append(row)
                if limit and len(rows) >= limit:
                    break
        return cls(rows)

    def query(
        self,
        instruction: str,
        source: str | None = None,
        top_m: int = 3,
        source_bonus: float = 0.1,
        source_filter: bool = False,
    ) -> list[dict]:
        """Return the top-M most similar manifest rows."""
        if not self.rows or top_m <= 0:
            return []
        query_tokens = tokenize(instruction)
        if not query_tokens:
            return []
        if self._matrix is not None:
            return self._query_sparse(
                query_tokens,
                source=source,
                top_m=top_m,
                source_bonus=source_bonus,
                source_filter=source_filter,
            )
        if source_filter and source in self.source_indices:
            source_postings = self._source_postings(source)
            candidate_indices = self.source_indices[source]
            candidate_scores = np.zeros(len(candidate_indices), dtype=float)
        else:
            source_postings = self.inverted
            candidate_indices = np.arange(len(self.rows), dtype=np.int64)
            candidate_scores = np.zeros(len(self.rows), dtype=float)
        for term in set(query_tokens):
            postings = source_postings.get(term)
            if not postings:
                continue
            if source_filter and source in self.source_indices:
                offsets, scores = postings
                candidate_scores[offsets] += scores
            else:
                idf = self.idf.get(term, 0.0)
                for index, frequency in postings:
                    length = self.doc_lengths[index]
                    denominator = frequency + self.k1 * (
                        1.0
                        - self.b
                        + self.b * length / max(self.average_length, 1e-9)
                    )
                    candidate_scores[index] += (
                        idf * frequency * (self.k1 + 1.0) / denominator
                    )
        if (
            source is not None
            and not source_filter
            and candidate_scores.size
            and float(candidate_scores.max()) > 0.0
        ):
            for index, row_source in enumerate(self.row_sources):
                if row_source == source:
                    candidate_scores[index] += source_bonus
        if candidate_scores.size == 0 or float(candidate_scores.max()) <= 0.0:
            return []
        order = np.argsort(-candidate_scores)[
            : min(top_m, candidate_scores.size)
        ]
        results = []
        for offset in order:
            score = float(candidate_scores[int(offset)])
            if score <= 0.0:
                continue
            row = self.rows[int(candidate_indices[int(offset)])]
            results.append(
                {
                    "score": score,
                    "episode_id": row.get("episode_id"),
                    "source": row.get("source"),
                    "style": row.get("style"),
                    "instruction": row.get("instruction", ""),
                    "actions": row.get("actions", []),
                }
            )
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--source", default=None)
    parser.add_argument("--top-m", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    index = RetrievalIndex.from_manifest(args.manifest, limit=args.limit)
    results = index.query(
        args.instruction, source=args.source, top_m=args.top_m
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
