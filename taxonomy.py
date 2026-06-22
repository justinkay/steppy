"""Small helpers for resolving MoveBench taxon names to Linnaean ranks."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

COL_DATASET_KEY = "315192"
TAXONOMY_RANKS = ("kingdom", "phylum", "class", "order", "family", "genus", "species")

# The raw AMT Deer trajectories use this common-name placeholder.
NAME_OVERRIDES = {"deer": "Cervus elaphus"}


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
