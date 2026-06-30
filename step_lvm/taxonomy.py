"""Taxonomy CSV loading, encoding, and Catalogue of Life lookup helpers."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import torch


COL_DATASET_KEY = "315192"
TAXONOMY_RANKS = ("kingdom", "phylum", "class", "order", "family", "genus", "species")
RANK_TO_ID = {rank: idx for idx, rank in enumerate(TAXONOMY_RANKS)}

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
            "node_to_id": [[rank, name, idx] for (rank, name), idx in self.node_to_id.items()],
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
    next_node_id = 1
    for row in rows:
        for rank in TAXONOMY_RANKS:
            name = row.get(rank, "").strip()
            if not name:
                break
            key = (rank, name)
            if key not in node_to_id:
                node_to_id[key] = next_node_id
                next_node_id += 1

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


def taxonomy_for_name(name: str) -> list[str]:
    """Return [kingdom, phylum, class, order, family, genus, species]."""
    return resolve_taxonomy(name)["taxonomy"]


def resolve_taxonomy(name: str, dataset_key: str = COL_DATASET_KEY) -> dict[str, object]:
    raw_name = name.strip()
    if not raw_name:
        raise ValueError("name must be non-empty")

    query_name = NAME_OVERRIDES.get(raw_name, raw_name)
    data = _col_search(query_name, dataset_key=dataset_key)
    result = _exact_result(query_name, data.get("result", []))
    if result is None:
        raise LookupError(f"Catalogue of Life did not return an exact match for {query_name!r}")

    usage = result.get("usage") or {}
    usage_name = usage.get("name") or {}
    taxonomy = _accepted_taxonomy(result)
    if not any(taxonomy):
        raise LookupError(f"Catalogue of Life match for {query_name!r} had no taxonomy")

    return {
        "input_name": raw_name,
        "query_name": query_name,
        "matched_name": usage_name.get("scientificName", ""),
        "status": usage.get("status", ""),
        "rank": usage_name.get("rank", ""),
        "taxonomy": taxonomy,
    }


def write_taxonomy_csv(names: list[str], output_path: str | Path) -> None:
    fields = ["input_name", "query_name", "matched_name", "status", "rank", *TAXONOMY_RANKS]
    rows = []
    for name in sorted(set(names)):
        resolved = resolve_taxonomy(name)
        rows.append(
            {
                "input_name": resolved["input_name"],
                "query_name": resolved["query_name"],
                "matched_name": resolved["matched_name"],
                "status": resolved["status"],
                "rank": resolved["rank"],
                **dict(zip(TAXONOMY_RANKS, resolved["taxonomy"])),
            }
        )

    with Path(output_path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _col_search(name: str, dataset_key: str = COL_DATASET_KEY) -> dict[str, object]:
    params = urlencode({"q": name, "limit": 10})
    url = f"https://api.checklistbank.org/dataset/{dataset_key}/nameusage/search?{params}"
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def _exact_result(name: str, results: list[dict[str, object]]) -> dict[str, object] | None:
    lower_name = name.lower()
    for result in results:
        usage = result.get("usage") or {}
        usage_name = usage.get("name") or {}
        if str(usage_name.get("scientificName", "")).lower() == lower_name:
            return result
    return None


def _accepted_taxonomy(result: dict[str, object]) -> list[str]:
    by_rank = {}
    for node in result.get("classification") or []:
        rank = node.get("rank")
        name = node.get("name")
        if rank in TAXONOMY_RANKS and rank not in by_rank and name:
            by_rank[rank] = name

    usage = result.get("usage") or {}
    usage_name = usage.get("name") or {}
    rank = usage_name.get("rank")
    if usage.get("status") == "accepted" and rank in TAXONOMY_RANKS and rank not in by_rank:
        by_rank[rank] = usage_name.get("scientificName", "")

    return [by_rank.get(rank, "") for rank in TAXONOMY_RANKS]
