from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
from movebench import Study
from movebench.study import resolve_study_selection
from movebench.trajectories import (
    INDIVIDUAL_COL,
    LAT_COL,
    LON_COL,
    OUTLIER_COL,
    POINT_ID_COL,
    SET_COL,
    TIME_COL,
    canonicalize_split_key,
    fit_interval_gap_cutoffs,
    fit_interval_step_length_cutoff_m,
    prepare_interval_step_starts,
)

from reference.preparation.compiled_data import (
    ARRAY_NAMES,
    COMPILED_DATASET_VERSION,
    COMPILED_STUDY_VERSION,
)
from reference.preparation.data import (
    HOUR_NS,
    TAXON_COL,
    _continuous_predecessor,
    _continuous_record,
    _past_index,
    time_features,
)
from reference.preparation.defaults import MOVEBENCH_DATA_ROOT
from reference.preparation.timescales import (
    MOVEMENT_TIMESCALES,
    continuous_support_horizons,
    resolve_movement_timescale,
)


os.environ.setdefault("MOVEBENCH_DATA_ROOT", str(MOVEBENCH_DATA_ROOT))

EVALUATION_SPLITS = ("test_temporal", "test_individual")
EVALUATION_CONTEXT_LENGTHS = {
    timescale: 256 for timescale in MOVEMENT_TIMESCALES
}
ARRAY_DTYPES = {
    "point_ids": np.dtype("int64"),
    "timestamps_ns": np.dtype("int64"),
    "latitudes": np.dtype("float64"),
    "longitudes": np.dtype("float64"),
    "time_features": np.dtype("float32"),
    "taxon_codes": np.dtype("uint32"),
    "individual_starts": np.dtype("uint32"),
    "burst_starts": np.dtype("uint32"),
    "burst_ends": np.dtype("uint32"),
}


def _json_bytes(payload) -> bytes:
    return (
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compiler_sha256() -> str:
    digest = hashlib.sha256()
    for name in (
        "compile_dataset.py",
        "compiled_data.py",
        "data.py",
        "timescales.py",
    ):
        digest.update(name.encode())
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def _source_identity(path: Path) -> dict:
    return {
        "name": path.name,
        "size": path.stat().st_size,
        "sha256": _file_sha256(path),
    }


def _array_descriptor(path: Path, relative_path: Path) -> dict:
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    return {
        "path": relative_path.as_posix(),
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "size": path.stat().st_size,
        "sha256": _file_sha256(path),
    }


def _write_array(path: Path, relative_path: Path, values) -> dict:
    values = np.asarray(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(
        path, mode="w+", dtype=values.dtype, shape=values.shape
    )
    output[...] = values
    output.flush()
    del output
    return _array_descriptor(path, relative_path)


def _row_bounds(changes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(changes):
        empty = np.empty(0, dtype=np.uint32)
        return empty, empty
    starts = np.flatnonzero(changes)
    ends = np.r_[starts[1:], len(changes)]
    lengths = ends - starts
    return (
        np.repeat(starts, lengths).astype(np.uint32),
        np.repeat(ends, lengths).astype(np.uint32),
    )


def _fit_supports(trajectories, horizons) -> tuple[list[float], list[float], object]:
    spec = resolve_movement_timescale("1h")
    gap_cutoffs = fit_interval_gap_cutoffs(trajectories, gap_q=spec.gap_q)
    fitted_horizons = []
    support_meters = []
    for horizon in horizons:
        try:
            support = fit_interval_step_length_cutoff_m(
                trajectories,
                step_time_s=round(float(horizon) * 3600),
                gap_q=spec.gap_q,
                gap_cutoffs=gap_cutoffs,
                step_q=spec.step_q,
                max_step_q=spec.max_step_q,
                step_multiplier=spec.step_multiplier,
            )
        except ValueError as exc:
            if "No valid interval step lengths computed" not in str(exc):
                raise
            continue
        fitted_horizons.append(float(horizon))
        support_meters.append(float(support))
    return fitted_horizons, support_meters, gap_cutoffs


def _prepared_arrays(trajectories, gap_cutoffs) -> tuple[dict, dict]:
    spec = resolve_movement_timescale("1h")
    prepared = prepare_interval_step_starts(
        trajectories,
        step_time_s=3600,
        gap_q=spec.gap_q,
        gap_cutoffs=gap_cutoffs,
    )
    prepared = prepared.sort_values(
        [INDIVIDUAL_COL, TIME_COL, POINT_ID_COL]
    ).reset_index(drop=True)
    if len(prepared) > np.iinfo(np.uint32).max:
        raise ValueError("study exceeds uint32 row indexing capacity")

    individuals = prepared[INDIVIDUAL_COL].astype(str).to_numpy(copy=True)
    taxa = prepared[TAXON_COL].astype(str).str.strip().to_numpy(copy=True)
    taxon_codes, taxon_dictionary = pd.factorize(taxa, sort=True)
    individual_changes = np.ones(len(prepared), dtype=bool)
    if len(prepared) > 1:
        individual_changes[1:] = individuals[1:] != individuals[:-1]
    burst_ids = prepared["burst_id"].to_numpy(dtype=np.int64, copy=False)
    burst_changes = individual_changes.copy()
    if len(prepared) > 1:
        burst_changes[1:] |= burst_ids[1:] != burst_ids[:-1]
    individual_starts, _ = _row_bounds(individual_changes)
    burst_starts, burst_ends = _row_bounds(burst_changes)
    boundary_starts = np.flatnonzero(individual_changes)

    arrays = {
        "point_ids": prepared[POINT_ID_COL].to_numpy(dtype=np.int64, copy=True),
        "timestamps_ns": prepared[TIME_COL]
        .to_numpy(dtype="datetime64[ns]", copy=False)
        .astype(np.int64, copy=True),
        "latitudes": prepared[LAT_COL].to_numpy(dtype=np.float64, copy=True),
        "longitudes": prepared[LON_COL].to_numpy(dtype=np.float64, copy=True),
        "time_features": time_features(
            prepared[TIME_COL], prepared[LON_COL]
        ).numpy(),
        "taxon_codes": taxon_codes.astype(np.uint32),
        "individual_starts": individual_starts,
        "burst_starts": burst_starts,
        "burst_ends": burst_ends,
    }
    metadata = {
        "taxon_dictionary": [str(value) for value in taxon_dictionary],
        "individual_boundary_starts": boundary_starts.tolist(),
        "individual_names": [str(individuals[index]) for index in boundary_starts],
        "sets": prepared[SET_COL].astype(str).to_numpy(copy=True),
    }
    return arrays, metadata


def _load_columns(path: Path, required):
    columns = pd.read_csv(path, nrows=0).columns
    missing = [column for column in required if column not in columns]
    if missing:
        raise ValueError(f"csv missing columns {missing}: {path}")
    usecols = list(required)
    for column in (POINT_ID_COL, SET_COL):
        if column in columns and column not in usecols:
            usecols.append(column)
    if OUTLIER_COL in columns and OUTLIER_COL not in usecols:
        usecols.append(OUTLIER_COL)
    trajectories = pd.read_csv(path, usecols=usecols)
    if SET_COL in trajectories:
        present = trajectories[SET_COL].notna()
        trajectories.loc[present, SET_COL] = trajectories.loc[
            present, SET_COL
        ].map(canonicalize_split_key)
    if OUTLIER_COL in trajectories:
        outliers = (
            trajectories[OUTLIER_COL]
            .astype("string")
            .str.strip()
            .str.lower()
            .isin({"true", "1", "t", "yes", "y"})
        )
        trajectories = trajectories.loc[~outliers].copy()
    trajectories[TIME_COL] = pd.to_datetime(
        trajectories[TIME_COL], errors="coerce"
    )
    return trajectories.dropna(subset=[TIME_COL])


def _load_training(path: Path):
    required = (TIME_COL, LAT_COL, LON_COL, INDIVIDUAL_COL, TAXON_COL)
    trajectories = _load_columns(path, required)
    if SET_COL in trajectories:
        trajectories = trajectories.dropna(
            subset=(*required, POINT_ID_COL, SET_COL)
        ).copy()
        trajectories = trajectories.loc[trajectories[SET_COL] == "train"].copy()
        trajectories = trajectories.sort_values(
            [INDIVIDUAL_COL, TIME_COL, POINT_ID_COL], kind="stable"
        ).reset_index(drop=True)
    else:
        trajectories = trajectories.dropna(subset=required).copy()
        trajectories[SET_COL] = "train"
        trajectories = trajectories.sort_values(
            [INDIVIDUAL_COL, TIME_COL], kind="stable"
        ).reset_index(drop=True)
        trajectories[POINT_ID_COL] = np.arange(len(trajectories), dtype=np.int64)
    return trajectories, trajectories


def _load_evaluation(path: Path):
    required = (
        TIME_COL,
        LAT_COL,
        LON_COL,
        INDIVIDUAL_COL,
        TAXON_COL,
        POINT_ID_COL,
        SET_COL,
    )
    trajectories = _load_columns(path, required)
    context = trajectories.loc[
        trajectories[SET_COL].isin(("train", *EVALUATION_SPLITS))
    ].copy()
    if context[list(required)].isna().any().any():
        raise ValueError(f"evaluation csv has missing required values: {path}")
    fit = context.loc[context[SET_COL] == "train"]
    return context, fit


def _evaluation_indexes(arrays, sets, fitted_horizons, support_meters) -> dict:
    source = SimpleNamespace(meta_idx=0, **arrays)
    indexes = {}
    support_by_horizon = dict(zip(fitted_horizons, support_meters))
    candidates_by_split = {
        split: np.flatnonzero(sets == split) for split in EVALUATION_SPLITS
    }
    for split, candidates in candidates_by_split.items():
        point_ids = arrays["point_ids"][candidates]
        if len(np.unique(point_ids)) != len(point_ids):
            raise ValueError(f"duplicate evaluation identities: {split}")
    for timescale in MOVEMENT_TIMESCALES:
        horizon_ns = (
            resolve_movement_timescale(timescale).step_time_s * 1_000_000_000
        )
        horizon_hours = horizon_ns / HOUR_NS
        support = support_by_horizon.get(horizon_hours)
        for split, candidates in candidates_by_split.items():
            if support is None:
                rows = np.empty(0, dtype=np.uint32)
            else:
                rows = np.fromiter(
                    (
                        row
                        for row in candidates
                        if _continuous_record(source, row, horizon_ns, support)
                        is not None
                    ),
                    dtype=np.uint32,
                )
            indexes[f"{split}:{timescale}"] = rows
    return indexes


def _prune_evaluation_context(
    arrays, metadata, indexes, fitted_horizons, support_meters
):
    source = SimpleNamespace(meta_idx=0, **arrays)
    supports = dict(zip(fitted_horizons, support_meters))
    keep = metadata["sets"] != "train"
    for key, rows in indexes.items():
        if not len(rows):
            continue
        _, timescale = key.split(":")
        horizon_ns = (
            resolve_movement_timescale(timescale).step_time_s * 1_000_000_000
        )
        support = supports[horizon_ns / HOUR_NS]
        individual_starts = source.individual_starts[rows]
        first_rows = rows[
            np.r_[True, individual_starts[1:] != individual_starts[:-1]]
        ]
        for target_row in first_rows:
            record = _continuous_record(
                source, int(target_row), horizon_ns, support
            )
            earliest = int(target_row)
            for _ in range(EVALUATION_CONTEXT_LENGTHS[timescale]):
                if record is None:
                    break
                earliest = min(earliest, record.row_idx - 1)
                past = _past_index(source, record.row_idx, horizon_ns)
                if past >= 0:
                    earliest = min(earliest, past)
                record = _continuous_predecessor(
                    source, record, horizon_ns, support
                )
            keep[earliest : int(target_row)] = True

    selected = np.flatnonzero(keep)
    compact = {
        name: np.ascontiguousarray(arrays[name][selected])
        for name in ARRAY_NAMES[:6]
    }
    old_individual_starts = arrays["individual_starts"][selected]
    individual_changes = np.ones(len(selected), dtype=bool)
    if len(selected) > 1:
        individual_changes[1:] = (
            old_individual_starts[1:] != old_individual_starts[:-1]
        )
    old_burst_starts = arrays["burst_starts"][selected]
    burst_changes = individual_changes.copy()
    if len(selected) > 1:
        burst_changes[1:] |= old_burst_starts[1:] != old_burst_starts[:-1]
    compact["individual_starts"], _ = _row_bounds(individual_changes)
    compact["burst_starts"], compact["burst_ends"] = _row_bounds(burst_changes)

    names = dict(
        zip(metadata["individual_boundary_starts"], metadata["individual_names"])
    )
    boundaries = np.flatnonzero(individual_changes)
    compact_metadata = {
        "taxon_dictionary": metadata["taxon_dictionary"],
        "individual_boundary_starts": boundaries.tolist(),
        "individual_names": [
            names[int(old_individual_starts[index])] for index in boundaries
        ],
        "sets": metadata["sets"][selected],
    }
    old_to_new = np.full(len(keep), -1, dtype=np.int64)
    old_to_new[selected] = np.arange(len(selected))
    compact_indexes = {
        key: old_to_new[rows].astype(np.uint32) for key, rows in indexes.items()
    }
    return compact, compact_metadata, compact_indexes


def _validate_array(path: Path, descriptor: dict, expected_dtype=None) -> np.memmap:
    if path.stat().st_size != descriptor["size"]:
        raise ValueError(f"array size mismatch: {path}")
    if _file_sha256(path) != descriptor["sha256"]:
        raise ValueError(f"array checksum mismatch: {path}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        array.dtype != np.dtype(descriptor["dtype"])
        or list(array.shape) != descriptor["shape"]
    ):
        raise ValueError(f"array schema mismatch: {path}")
    if expected_dtype is not None and array.dtype != expected_dtype:
        raise ValueError(f"unexpected array dtype: {path}")
    return array


def _validate_study(root: Path, payload: dict, study_dir: Path | None = None) -> None:
    if payload["version"] != COMPILED_STUDY_VERSION:
        raise ValueError("unsupported compiled study version")
    prefix = Path("studies") / payload["study_id"]

    def physical_path(descriptor):
        relative = Path(descriptor["path"])
        if study_dir is None:
            return root / relative
        return study_dir / relative.relative_to(prefix)

    row_count = int(payload["row_count"])
    for name in ARRAY_NAMES:
        descriptor = payload["arrays"][name]
        expected_shape = [row_count, 4] if name == "time_features" else [row_count]
        if descriptor["shape"] != expected_shape:
            raise ValueError(f"array shape mismatch: {name}")
        _validate_array(physical_path(descriptor), descriptor, ARRAY_DTYPES[name])
    for descriptor in payload["evaluation_indexes"].values():
        rows = _validate_array(
            physical_path(descriptor), descriptor, np.dtype("uint32")
        )
        if len(rows) and int(rows.max()) >= row_count:
            raise ValueError("evaluation index outside study")


def _existing_study(
    root: Path,
    study_id: str,
    *,
    kind: str,
    source_identity: dict,
    requested_horizons: tuple[float, ...],
    compiler_sha256: str,
):
    manifest_path = root / "studies" / study_id / "study.json"
    if not manifest_path.exists():
        return None
    data = manifest_path.read_bytes()
    payload = json.loads(data)
    expected = {
        "kind": kind,
        "source_identity": source_identity,
        "requested_support_horizons": list(requested_horizons),
        "compiler_sha256": compiler_sha256,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise FileExistsError(
            f"compiled study has a different identity: {manifest_path}"
        )
    _validate_study(root, payload)
    return {
        "manifest": manifest_path.relative_to(root).as_posix(),
        "row_count": payload["row_count"],
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
    }


def compile_study(
    source_path: str | Path,
    output_root: str | Path,
    *,
    study_id: str,
    kind: str,
    support_horizons,
) -> dict:
    source_path = Path(source_path)
    root = Path(output_root)
    if Path(study_id).name != study_id or study_id in ("", ".", ".."):
        raise ValueError(f"invalid study identifier: {study_id!r}")
    requested_horizons = tuple(sorted({float(value) for value in support_horizons}))
    if not requested_horizons or not all(
        np.isfinite(value) and value > 0 for value in requested_horizons
    ):
        raise ValueError("support horizons must be finite and positive")
    source_identity = _source_identity(source_path)
    compiler_sha256 = _compiler_sha256()
    existing = _existing_study(
        root,
        study_id,
        kind=kind,
        source_identity=source_identity,
        requested_horizons=requested_horizons,
        compiler_sha256=compiler_sha256,
    )
    if existing is not None:
        return existing
    if (root / "manifest.json").exists():
        raise FileExistsError(f"compiled dataset is already published: {root}")

    if kind == "training":
        context, fit = _load_training(source_path)
    elif kind == "evaluation":
        context, fit = _load_evaluation(source_path)
    else:
        raise ValueError(f"unknown dataset kind: {kind}")
    fitted_horizons, support_meters, gap_cutoffs = _fit_supports(
        fit, requested_horizons
    )
    arrays, metadata = _prepared_arrays(context, gap_cutoffs)
    if kind == "evaluation":
        evaluation_indexes = _evaluation_indexes(
            arrays, metadata["sets"], fitted_horizons, support_meters
        )
        arrays, metadata, evaluation_indexes = _prune_evaluation_context(
            arrays,
            metadata,
            evaluation_indexes,
            fitted_horizons,
            support_meters,
        )
    else:
        evaluation_indexes = {}
    metadata.pop("sets")

    studies_root = root / "studies"
    studies_root.mkdir(parents=True, exist_ok=True)
    final_dir = studies_root / study_id
    temporary_dir = Path(tempfile.mkdtemp(prefix=f".{study_id}-", dir=studies_root))
    prefix = Path("studies") / study_id
    try:
        array_descriptors = {
            name: _write_array(
                temporary_dir / f"{name}.npy",
                prefix / f"{name}.npy",
                arrays[name],
            )
            for name in ARRAY_NAMES
        }
        index_descriptors = {
            key: _write_array(
                temporary_dir / "evaluation" / f"{key.replace(':', '-')}.npy",
                prefix / "evaluation" / f"{key.replace(':', '-')}.npy",
                rows,
            )
            for key, rows in evaluation_indexes.items()
        }
        payload = {
            "version": COMPILED_STUDY_VERSION,
            "study_id": study_id,
            "kind": kind,
            "row_count": len(arrays["point_ids"]),
            "source_identity": source_identity,
            "compiler_sha256": compiler_sha256,
            "requested_support_horizons": list(requested_horizons),
            "context_sequence_lengths": (
                EVALUATION_CONTEXT_LENGTHS if kind == "evaluation" else {}
            ),
            "support_horizons": fitted_horizons,
            "support_meters": support_meters,
            "taxon_dictionary": metadata["taxon_dictionary"],
            "individual_boundary_starts": metadata["individual_boundary_starts"],
            "individual_names": metadata["individual_names"],
            "arrays": array_descriptors,
            "evaluation_indexes": index_descriptors,
        }
        data = _json_bytes(payload)
        (temporary_dir / "study.json").write_bytes(data)
        _validate_study(root, payload, temporary_dir)
        temporary_dir.replace(final_dir)
    except Exception:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise
    return {
        "manifest": (prefix / "study.json").as_posix(),
        "row_count": payload["row_count"],
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
    }


def _training_sources(csv_dir: str | Path) -> dict[str, Path]:
    csv_dir = Path(csv_dir)
    if not csv_dir.is_dir():
        raise ValueError(f"training csv directory not found: {csv_dir}")
    sources = {path.stem: path for path in sorted(csv_dir.glob("*.csv"))}
    if not sources:
        raise ValueError(f"no training csvs found in: {csv_dir}")
    return sources


def _movebench_sources(studies) -> dict[str, Path]:
    study_ids = resolve_study_selection(studies)
    return {study_id: Study(study_id).trajectories_path for study_id in study_ids}


def _selected_sources(sources: dict[str, Path], selection) -> dict[str, Path]:
    if selection in (None, "", "all"):
        return sources
    values = (selection,) if isinstance(selection, str) else selection
    tokens = [
        token
        for value in values
        for token in str(value).replace(",", " ").split()
    ]
    if "all" in {token.lower() for token in tokens}:
        return sources
    missing = sorted(set(tokens) - set(sources))
    if missing:
        raise ValueError(f"unknown studies: {missing}")
    wanted = set(tokens)
    return {key: value for key, value in sources.items() if key in wanted}


def _publish_manifest(
    root: Path,
    *,
    kind: str,
    study_ids,
    support_horizons,
) -> str:
    support_horizons = tuple(sorted({float(value) for value in support_horizons}))
    compiler_sha256 = _compiler_sha256()
    studies = {}
    for study_id in study_ids:
        path = root / "studies" / study_id / "study.json"
        data = path.read_bytes()
        payload = json.loads(data)
        if (
            payload["study_id"] != study_id
            or payload["kind"] != kind
            or payload["requested_support_horizons"] != list(support_horizons)
            or payload["context_sequence_lengths"]
            != (EVALUATION_CONTEXT_LENGTHS if kind == "evaluation" else {})
            or payload["compiler_sha256"] != compiler_sha256
        ):
            raise ValueError(f"compiled study identity mismatch: {study_id}")
        _validate_study(root, payload)
        studies[study_id] = {
            "manifest": path.relative_to(root).as_posix(),
            "row_count": payload["row_count"],
            "manifest_sha256": hashlib.sha256(data).hexdigest(),
        }
    payload = {
        "version": COMPILED_DATASET_VERSION,
        "kind": kind,
        "study_order": list(study_ids),
        "studies": studies,
        "compiler_sha256": compiler_sha256,
        "compiler_config": {
            "support_horizons": [float(value) for value in support_horizons],
            "context_sequence_lengths": (
                EVALUATION_CONTEXT_LENGTHS if kind == "evaluation" else {}
            ),
            **({"training_split": "train"} if kind == "training" else {}),
        },
    }
    data = _json_bytes(payload)
    path = root / "manifest.json"
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"compiled dataset already published: {path}")
    else:
        root.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".manifest-", dir=root)
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            temporary.write_bytes(data)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def compile_dataset(
    *,
    kind: str,
    output_root: str | Path,
    csv_dir: str | Path | None = None,
    studies="all",
    study: str | None = None,
    finalize_only: bool = False,
    support_horizons=None,
) -> str | None:
    if kind == "training":
        sources = (
            _movebench_sources(studies)
            if csv_dir is None
            else _selected_sources(_training_sources(csv_dir), studies)
        )
        horizons = tuple(
            sorted(
                {
                    float(value)
                    for value in (
                        support_horizons or continuous_support_horizons()
                    )
                }
            )
        )
    elif kind == "evaluation":
        sources = _movebench_sources(studies)
        horizons = tuple(
            resolve_movement_timescale(value).step_time_s / 3600
            for value in MOVEMENT_TIMESCALES
        )
    else:
        raise ValueError(f"unknown dataset kind: {kind}")

    if study is not None:
        if study not in sources:
            raise ValueError(f"study not selected: {study}")
        sources = {study: sources[study]}
    if not finalize_only:
        for study_id, source_path in sources.items():
            compile_study(
                source_path,
                output_root,
                study_id=study_id,
                kind=kind,
                support_horizons=horizons,
            )
    if study is not None:
        return None
    return _publish_manifest(
        Path(output_root),
        kind=kind,
        study_ids=sources,
        support_horizons=horizons,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compile a memory-mapped Steppy dataset."
    )
    subparsers = parser.add_subparsers(dest="kind", required=True)
    for kind in ("training", "evaluation"):
        current = subparsers.add_parser(kind)
        current.add_argument("--output", type=Path, required=True)
        current.add_argument("--studies", default="all")
        action = current.add_mutually_exclusive_group()
        action.add_argument("--study")
        action.add_argument("--finalize", action="store_true")
        if kind == "training":
            current.add_argument("--csv-dir", type=Path)
            current.add_argument("--support-horizons", nargs="+", type=float)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    digest = compile_dataset(
        kind=args.kind,
        output_root=args.output,
        csv_dir=getattr(args, "csv_dir", None),
        studies=args.studies,
        study=args.study,
        finalize_only=args.finalize,
        support_horizons=getattr(args, "support_horizons", None),
    )
    if digest is not None:
        print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
