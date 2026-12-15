"""Audit compiled training data against all MoveBench test animals and fixes."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from scripts.prepare_dataset import (
    LAT, LON, SET_COL, TIME, benchmark_sources, read_tracks,
)
from steppy.artifacts import sha256, write_json
from steppy.compiled_data import CompiledDataset
from steppy.taxonomy import load_taxonomy_vocabulary


def copied_coordinates(left, right):
    """Allow literal copies and deterministic export rounding, not nearby revisits."""
    same = np.max(np.abs(left - right), axis=1) <= 1e-7
    for decimals in (5, 6):
        same |= np.max(np.abs(left - right.round(decimals)), axis=1) <= 1e-8
        same |= np.max(np.abs(right - left.round(decimals)), axis=1) <= 1e-8
    return same


class LeakageAudit:
    """Spatial lookup is independent of the preparer's timestamp fingerprinting."""

    def __init__(self, studies):
        self.tracks, self.inputs = [], []
        for source in benchmark_sources(studies):
            self.tracks.extend(t for t in read_tracks(source, True, Counter(), Counter())
                               if t.cutoff < pd.Timestamp.max)
            self.inputs.append(dict(path=str(source.path), sha256=sha256(source.path),
                                    manifest_sha256=sha256(source.path.with_name("manifest.json"))))
        if not self.tracks:
            raise ValueError("No MoveBench test animals")
        self.identities = {(t.study, t.name): t for t in self.tracks}
        points = pd.concat([t.fixes.assign(reference=i)
                            for i, t in enumerate(self.tracks)], ignore_index=True)
        self.xy = points[[LON, LAT]].to_numpy()
        self.times = points[TIME].to_numpy("datetime64[ns]").view("int64")
        self.reference = points.reference.to_numpy()
        self.test = points[SET_COL].isin(["test_individual", "test_temporal"]).to_numpy()
        self.tree = cKDTree(self.xy)
        self.track_seconds = [t.fixes[TIME].to_numpy("datetime64[s]").astype(np.int64)
                              for t in self.tracks]
        self.track_xy = [t.fixes[[LON, LAT]].to_numpy() for t in self.tracks]

    def check(self, study, individual, rows, origins):
        times = rows[TIME].to_numpy("datetime64[ns]").view("int64")
        xy = rows[[LON, LAT]].to_numpy()
        flagged = np.zeros(len(rows), dtype=bool)
        findings = []

        def record(reason, mask, **evidence):
            flagged[:] |= mask
            findings.append(dict(study=study, individual=individual, reason=reason,
                                 points=int(np.sum(mask)), **evidence))

        # Provenance preserves direct study/animal identities after merging/renaming.
        for origin in origins:
            reference = self.identities.get((origin["study"], origin["individual"]))
            if reference is not None:
                bad = times >= reference.cutoff.value
                if bad.any():
                    record("held_out_identity", bad, benchmark_study=reference.study,
                           benchmark_individual=reference.name)

        hits, exact = [], np.zeros(len(rows), dtype=bool)
        for start in range(0, len(rows), 20_000):
            nearby = self.tree.query_ball_point(xy[start:start + 20_000], 1e-5, p=np.inf)
            lengths = np.fromiter((len(v) for v in nearby), dtype=np.int64)
            if not lengths.sum():
                continue
            left = np.repeat(np.arange(start, start + len(nearby)), lengths)
            right = np.concatenate([v for v in nearby if len(v)]).astype(np.int64)
            offsets = times[left] // 1_000_000_000 - self.times[right] // 1_000_000_000
            same = (offsets == 0) & self.test[right] & (
                np.max(np.abs(xy[left] - self.xy[right]), axis=1) <= 1e-8
            )
            exact[left[same]] = True
            # Whole-second offsets find copies with shifted/rounded source clocks.
            precise = copied_coordinates(xy[left], self.xy[right])
            pairs = pd.MultiIndex.from_arrays([left, self.reference[right]])
            explained = pairs.isin(pairs[(offsets == 0) & precise])
            # An observation already recorded at this time is a legitimate revisit,
            # not evidence that another occurrence of its location shifted clocks.
            keep = (offsets == 0) | (precise & ~explained)
            hits.append(pd.DataFrame(dict(row=left[keep], reference=self.reference[right[keep]],
                                          offset=offsets[keep])))
        if exact.any():
            record("protected_gps", exact)
        if hits:
            hits = pd.concat(hits, ignore_index=True).drop_duplicates()
            # Discard singleton coincidences in bulk before inspecting trajectories.
            enough = hits.groupby(["reference", "offset"]).row.transform("size") >= 5
            hits = hits.loc[enough]
            for (reference_id, offset), matches in hits.groupby(["reference", "offset"], sort=False):
                reference = self.tracks[reference_id]
                indices = np.unique(matches.row.to_numpy())
                named = any(o["individual"] == reference.name for o in origins)
                if (len(indices) < (5 if named else 20)
                        or np.ptp(times[indices]) < 3_600_000_000_000
                        or len(np.unique(xy[indices].round(5), axis=0)) < 3):
                    continue
                _, left, right = np.intersect1d(
                    times // 1_000_000_000 - offset, self.track_seconds[reference_id],
                    return_indices=True,
                )
                same = (copied_coordinates(xy[left], self.track_xy[reference_id][right]) if offset
                        else np.max(np.abs(xy[left] - self.track_xy[reference_id][right]), axis=1) <= 1e-5)
                matching = np.flatnonzero(same)
                runs = np.split(matching, np.flatnonzero(np.diff(matching) > 1) + 1)
                copied_section = any(len(run) >= 20
                                     and np.ptp(times[left[run]]) >= 3_600_000_000_000
                                     and len(np.unique(xy[left[run]].round(5), axis=0)) >= 3
                                     for run in runs)
                if not len(same) or (same.mean() < .9 and not copied_section):
                    continue
                if offset:
                    if not np.any(times - int(offset) * 1_000_000_000 >= reference.cutoff.value):
                        continue  # Even the shifted history is entirely before the test.
                    bad, reason = np.ones(len(rows), dtype=bool), "uncertain_clock_copy"
                else:
                    bad, reason = times >= reference.cutoff.value, "matched_test_animal"
                if bad.any():
                    record(reason, bad, benchmark_study=reference.study,
                           benchmark_individual=reference.name,
                           matching_points=len(indices), clock_offset_seconds=int(offset))
        return findings, int(flagged.sum())


def audit_dataset(dataset, studies):
    taxonomy = load_taxonomy_vocabulary(dataset / "taxonomy_mappings.csv")
    compiled = CompiledDataset(dataset, taxonomy)
    manifest = json.loads((dataset / "manifest.json").read_text())
    if manifest["taxonomy_sha256"] != taxonomy.csv_sha256:
        raise ValueError("Taxonomy checksum mismatch")
    audit = LeakageAudit(studies)
    findings, checked, flagged = [], 0, 0
    for study_id in compiled.manifest.study_order:
        metadata = json.loads(compiled.manifest.study_manifest_path(study_id).read_text())
        for descriptor in metadata["arrays"].values():
            if sha256(dataset / descriptor["path"]) != descriptor["sha256"]:
                raise ValueError(f"Array checksum mismatch: {descriptor['path']}")
        source = compiled.study(study_id)
        if not len(source.support_horizons):
            raise ValueError(f"Unsupported study was published: {study_id}")
        if (not np.isfinite(source.longitudes).all() or not np.isfinite(source.latitudes).all()
                or np.any(np.abs(source.longitudes) > 180) or np.any(np.abs(source.latitudes) > 90)):
            raise ValueError(f"Invalid coordinates in {study_id}")
        if len(set(source.individual_names)) != len(source.individual_names):
            raise ValueError(f"Duplicate animal identifiers in {study_id}")
        ends = np.append(source.individual_boundary_starts, source.row_count)
        for name, start, end in zip(source.individual_names, ends, ends[1:]):
            times = source.timestamps_ns[start:end]
            if np.any(np.diff(times) <= 0):
                raise ValueError(f"Unsorted/repeated timestamps in {study_id}/{name}")
            rows = pd.DataFrame({TIME: times.view("datetime64[ns]"),
                                 LON: source.longitudes[start:end], LAT: source.latitudes[start:end]})
            origins = metadata.get("individual_sources", {}).get(
                name, [dict(study=study_id, individual=name)])
            issues, count = audit.check(study_id, name, rows, origins)
            findings.extend(issues)
            flagged += count
            checked += len(rows)
    return dict(passed=not findings, checked_points=checked, flagged_points=flagged,
                findings=findings, benchmark=audit.inputs,
                release_sha256=sha256(studies.parent / "release.yaml"),
                dataset_sha256=compiled.manifest.manifest_sha256,
                audit_sha256=sha256(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--studies", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = audit_dataset(args.dataset, args.studies)
    write_json(args.report, report)
    print(json.dumps({k: report[k] for k in ("passed", "checked_points", "flagged_points")}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
