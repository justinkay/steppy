"""Local taxonomy vocabulary and serialization."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path

import torch


TAXONOMY_RANKS = ("kingdom", "phylum", "class", "order", "family", "genus", "species")

# The raw AMT Deer trajectories use this common-name placeholder.
NAME_OVERRIDES = {"deer": "Cervus elaphus"}


@dataclass(frozen=True)
class TaxonomyVocabulary:
    rows: list[dict[str, str]]
    by_input: dict[str, dict[str, str]]
    node_to_id: dict[tuple[str, str], int]
    csv_sha256: str

    @property
    def num_nodes(self) -> int:
        return max(self.node_to_id.values(), default=0) + 1

    def encode(self, name: str):
        return encode_taxon_prefix(self.by_input[name], self.node_to_id)

    def to_dict(self) -> dict[str, object]:
        return {
            "rows": self.rows,
            "node_to_id": [
                [rank, name, idx] for (rank, name), idx in self.node_to_id.items()
            ],
            "csv_sha256": self.csv_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "TaxonomyVocabulary":
        rows = list(data["rows"])
        by_input = {row["input_name"].strip(): row for row in rows}
        node_to_id = {(rank, name): int(idx) for rank, name, idx in data["node_to_id"]}
        return cls(
            rows=rows,
            by_input=by_input,
            node_to_id=node_to_id,
            csv_sha256=str(data.get("csv_sha256", "")),
        )


def load_taxonomy_vocabulary(path: str | Path) -> TaxonomyVocabulary:
    path = Path(path)
    rows = read_taxonomy_rows(path)
    by_input = {row["input_name"].strip(): row for row in rows}

    node_to_id = {}
    for row in rows:
        for rank in TAXONOMY_RANKS:
            name = row.get(rank, "").strip()
            if not name:
                break
            node_to_id.setdefault((rank, name), len(node_to_id) + 1)

    return TaxonomyVocabulary(
        rows=rows,
        by_input=by_input,
        node_to_id=node_to_id,
        csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def read_taxonomy_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def encode_taxon_prefix(row, node_to_id, *, max_depth=None, stop_at_unseen=True):
    if max_depth is None:
        max_depth = len(TAXONOMY_RANKS) - 1

    node_ids = [0] * len(TAXONOMY_RANKS)
    rank_ids = list(range(len(TAXONOMY_RANKS)))
    known = [False] * len(TAXONOMY_RANKS)

    for depth, rank in enumerate(TAXONOMY_RANKS):
        if depth > max_depth:
            break
        name = row.get(rank, "").strip()
        if not name:
            break

        key = (rank, name)
        if key not in node_to_id:
            if stop_at_unseen:
                break
            continue

        node_ids[depth] = node_to_id[key]
        known[depth] = True

    return (
        torch.tensor(node_ids, dtype=torch.long),
        torch.tensor(rank_ids, dtype=torch.long),
        torch.tensor(known, dtype=torch.bool),
    )
