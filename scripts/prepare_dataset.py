import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import csv
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml
from movebench.trajectories import (
    INDIVIDUAL_COL as ID,
    LAT_COL as LAT,
    LON_COL as LON,
    OUTLIER_COL,
    POINT_ID_COL,
    SET_COL,
    TIME_COL as TIME,
    compute_step_length_extent_m,
    fit_interval_gap_cutoffs,
    load_trajectories_csv,
    prepare_interval_step_starts,
)
from scipy import sparse
from scipy.spatial import cKDTree

from steppy.artifacts import sha256, write_json
from steppy.compiled_data import (
    ARRAY_NAMES,
    CompiledDataset,
    COMPILED_DATASET_VERSION,
    COMPILED_STUDY_VERSION,
)
from steppy.config import ROOT
from steppy.data import HORIZONS, HOUR_NS
from steppy.taxonomy import load_taxonomy_vocabulary

TAXON = "individual-taxon-canonical-name"
GPS = [TIME, LON, LAT]
UNKNOWN = "Unknown taxon"
EXCLUDED_IDENTITIES = [("Chynoweth_161b478c_raw_merged", "F2")]
STEP_NS = HOUR_NS // 3
RATIO = (168 * 3) ** (1 / 16)
SUPPORT_HOURS = sorted({(1 / 3) * RATIO**i for i in range(16)} | set(HORIZONS.values()))


@dataclass(frozen=True)
class Source:
    path: Path
    priority: int = 0
    encoding: str = "utf-8"
    metadata: tuple[Path, ...] = ()


@dataclass
class Track:
    study: str
    name: str
    fixes: pd.DataFrame
    benchmark: bool
    cutoff: pd.Timestamp | None = pd.Timestamp.max
    priority: int = 0
    minute_clock: bool = False


def minute_clock(rows):
    return bool(len(rows) and not (rows[TIME].to_numpy("datetime64[ns]").view("int64")
                                   % 60_000_000_000).any())


def source_minute_clock(rows, origins):
    precision = [o["minute_clock"] for o in origins if "minute_clock" in o]
    return any(precision) if precision else minute_clock(rows)


def training_sources(directory):
    paths = sorted(directory.glob("*.csv"))
    if not paths:
        raise ValueError(f"No training CSVs in {directory}")
    return [Source(path) for path in paths]


def benchmark_sources(studies):
    release = studies.parent / "release.yaml"
    definition = yaml.safe_load(release.read_text())
    if definition["release"] != "1.0.0":
        raise ValueError("Expected MoveBench release 1.0.0")
    expected = set(definition["studies"])
    paths = sorted(studies.glob("*/trajectories.csv"))
    if not expected or {p.parent.name for p in paths} != expected:
        raise ValueError("Incomplete MoveBench study directory")
    return [Source(path) for path in paths]


def correct_longitudes(study, rows, changes):
    # These eight documented elephant-seal observations cross the date line.
    # Do not wrap arbitrary invalid coordinates from other animals/sources.
    if study != "costa2024_elephant_seals":
        return
    fixes = [
        ("U448", "2014-10-16 15:45:00", 180.0299),
        ("U448", "2014-10-16 21:19:00", 180.2371),
        ("U448", "2014-10-16 22:42:00", 180.3124),
        ("U448", "2014-10-16 23:43:00", 180.3676),
        ("U448", "2014-10-17 00:47:00", 180.425),
        ("2193", "2015-08-02 03:46:53", -180.396),
        ("2193", "2015-08-02 04:50:33", -180.44535),
        ("2193", "2015-09-21 22:51:53", -180.01952),
    ]
    for name, time, old in fixes:
        mask = rows[ID].eq(name) & rows[TIME].eq(pd.Timestamp(time))
        new = (old + 180) % 360 - 180
        values = rows.loc[mask, LON]
        if not (np.isclose(values, old, rtol=0, atol=1e-9)
                | np.isclose(values, new, rtol=0, atol=1e-9)).all():
            raise ValueError(f"Changed coordinate correction source: {study}/{name}/{time}")
        change = mask & np.isclose(rows[LON], old, rtol=0, atol=1e-9)
        changes["longitude_corrected"] += int(change.sum())
        rows.loc[change, LON] = new


def read_tracks(source, benchmark, counts, changes, transform=None):
    path = source.path
    study = path.stem
    if benchmark:
        study = path.parent.name
        # Published study names can differ from the original expansion filenames.
        manifest = path.with_name("manifest.json")
        if manifest.exists():
            study = Path(json.loads(manifest.read_text()).get("source_csv") or study).stem

    columns = [ID, *GPS, TAXON, SET_COL, OUTLIER_COL, "individual-id"]
    if transform is not None:
        columns += ["tag-id", "deployment-id"]
    df = pd.read_csv(
        path, usecols=lambda col: col in columns, encoding=source.encoding,
        dtype=str, keep_default_na=False, float_precision="round_trip",
    )
    missing = set([ID, *GPS]) - set(df)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    df[ID] = df[ID].str.strip()
    df[TIME] = pd.to_datetime(df[TIME], format="mixed", utc=True, errors="coerce").dt.tz_localize(None)
    for col in (LAT, LON):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    if TAXON not in df:
        df[TAXON] = ""
    df[TAXON] = df[TAXON].str.strip()
    if not benchmark:
        counts["input"] += len(df)
        if transform is not None:
            df = transform(source, df, counts, changes)
        correct_longitudes(study, df, changes)
    valid = (
        df[ID].ne("") & df[TIME].notna()
        & df[LAT].between(-90, 90) & df[LON].between(-180, 180)
    )
    if benchmark and SET_COL not in df:
        raise ValueError(f"Missing MoveBench split column in {path}")
    if SET_COL in df:
        split = df[SET_COL].str.strip().str.replace("-", "_", regex=False)
        if not split.isin(["train", "unused", "test_temporal", "test_individual"]).all():
            raise ValueError(f"Unrecognized split in {path}")
        if benchmark:
            test = split.isin(["test_temporal", "test_individual"])
            if (test & ~valid).any():
                raise ValueError(f"Invalid held-out observation in {path}")
            df[SET_COL] = split
        else:
            valid &= split.eq("train")
    if not benchmark:
        def discard(mask, reason):
            nonlocal valid
            counts[reason] += int((valid & mask).sum())
            valid &= ~mask

        counts["invalid"] += int((~valid).sum())
        if OUTLIER_COL in df:
            discard(df[OUTLIER_COL].str.lower().str.strip().isin(
                ["true", "1", "t", "yes", "y"]), "outlier")
        discard(df[TAXON].str.lower().isin(["test", "calibration"]), "equipment")
        # F2 contains a copied section of F1, but its remaining identity is unclear.
        for excluded_study, name in EXCLUDED_IDENTITIES:
            if study == excluded_study:
                discard(df[ID].eq(name), "uncertain_identity")

    changes["unknown_taxon"] += int((valid & df[TAXON].eq("")).sum())
    df[TAXON] = df[TAXON].replace("", UNKNOWN)

    df = df.loc[valid].sort_values([ID, TIME], kind="stable")
    minutes = minute_clock(df)
    for name, rows in df.groupby(ID, sort=False):
        cutoff = pd.Timestamp.max
        if benchmark:
            if rows[SET_COL].eq("test_individual").any():
                cutoff = pd.Timestamp.min
            elif rows[SET_COL].eq("test_temporal").any():
                cutoff = rows.loc[rows[SET_COL].eq("test_temporal"), TIME].min()
        yield Track(study, name, rows[[*GPS, TAXON, *([SET_COL] if benchmark else [])]],
                    benchmark, cutoff, source.priority, minutes)


def candidates(tracks):
    # Sparse track-by-fix incidence avoids comparing every pair of animals.
    # Rounded hashes nominate candidates only. Verify the actual coordinates below.
    def fingerprints(track, dx, dy):
        frame = track.fixes[GPS].copy()
        frame[LON] = np.floor(frame[LON] / 2e-5 + dx).astype(np.int64)
        frame[LAT] = np.floor(frame[LAT] / 2e-5 + dy).astype(np.int64)
        frame[TIME] = frame[TIME].dt.floor("min")
        return pd.util.hash_pandas_object(frame, index=False).to_numpy()

    offsets = np.cumsum([0] + [len(t.fixes) for t in tracks])
    shared = sparse.csr_matrix((len(tracks), len(tracks)), dtype=np.int32)
    # Shifted grids avoid missing copies on opposite sides of a rounding boundary.
    for dx, dy in ((0, 0), (0, .5), (.5, 0), (.5, .5)):
        keys = np.concatenate([fingerprints(t, dx, dy) for t in tracks])
        codes, unique = pd.factorize(keys)
        matrix = sparse.csr_matrix(
            (np.ones(len(codes), dtype=np.int32), codes, offsets),
            shape=(len(tracks), len(unique)),
        )
        del keys, codes, unique
        matrix.sum_duplicates()
        matrix.data.fill(1)
        shared += sparse.triu(matrix @ matrix.T, k=1, format="csr")
    shared = shared.tocoo()
    return zip(shared.row[shared.data >= 5], shared.col[shared.data >= 5])


def match(a, b):
    left, right = a.fixes, b.fixes
    unit = "datetime64[m]" if a.minute_clock or b.minute_clock else "datetime64[s]"
    times, i, j = np.intersect1d(
        left[TIME].to_numpy(unit),
        right[TIME].to_numpy(unit),
        return_indices=True,
    )
    xy = left[[LAT, LON]].to_numpy()[i]
    near = np.all(np.abs(xy - right[[LAT, LON]].to_numpy()[j]) <= 1e-5, axis=1)
    hits = np.flatnonzero(near)
    named = a.benchmark != b.benchmark and a.name == b.name
    if len(hits) < (5 if named else 20):
        return None

    def moving(indices):
        return (
            times[indices[-1]] - times[indices[0]] >= np.timedelta64(1, "h")
            and len(np.unique(xy[indices].round(5), axis=0)) >= 3
        )

    if len(hits) >= 0.9 * len(times) and moving(hits):
        return "same"
    # Scattered shared locations do not establish a copied section. Require
    # consecutive copied observations among the timestamps shared by both tracks.
    precise = copied_coordinates(xy, right[[LAT, LON]].to_numpy()[j])
    matching = np.flatnonzero(precise)
    runs = np.split(matching, np.flatnonzero(np.diff(matching) > 1) + 1)
    if any(len(run) >= 20 and moving(run) for run in runs):
        return "partial"
    return None


def group_tracks(tracks, taxonomy):
    # Propagate exclusions even when conflicting species prevent a merge.
    ids = {}
    links, merges, partial = [], [], []
    for i, track in enumerate(tracks):
        key = track.study, track.name
        if track.benchmark:
            ids[key] = i
        elif key in ids:
            links.append((ids[key], i))

    def species(t):
        return {taxonomy.by_input.get(n, {}).get("species", "") for n in t.fixes[TAXON].unique()} - {""}

    taxa = [species(t) for t in tracks]
    for i, j in candidates(tracks):
        result = match(tracks[i], tracks[j])
        if result == "same":
            links.append((i, j))
            if not (taxa[i] and taxa[j] and taxa[i].isdisjoint(taxa[j])):
                merges.append((i, j))
        elif result == "partial":
            partial.append((i, j))

    def components(edges):
        n = len(tracks)
        rows, cols = zip(*edges) if edges else ([], [])
        graph = sparse.csr_matrix((np.ones(len(edges)), (rows, cols)), shape=(n, n))
        return sparse.csgraph.connected_components(graph, directed=False)[1]

    protected = components(links)
    # An unknown-label copy must not bridge two conflicting known species.
    animals = list(range(len(tracks)))
    group_taxa = [set(t) for t in taxa]

    def parent(i):
        while animals[i] != i:
            animals[i] = animals[animals[i]]
            i = animals[i]
        return i

    for i, j in merges:
        a, b = parent(i), parent(j)
        if a != b and len(group_taxa[a] | group_taxa[b]) <= 1:
            animals[b] = a
            group_taxa[a].update(group_taxa[b])
    animals = [parent(i) for i in range(len(tracks))]
    cutoffs = defaultdict(lambda: pd.Timestamp.max)
    for group, track in zip(protected, tracks):
        if track.cutoff < pd.Timestamp.max:
            cutoffs[group] = min(cutoffs[group], track.cutoff)
    for group, track in zip(protected, tracks):
        if (track.minute_clock and group in cutoffs
                and pd.Timestamp.min < cutoffs[group] < pd.Timestamp.max):
            cutoffs[group] = cutoffs[group].floor("min")
    # Quarantine the unrecognized copy, retaining the benchmark animal's history.
    quarantine = set()
    for i, j in partial:
        a, b = protected[i], protected[j]
        if a != b:
            if a in cutoffs and b not in cutoffs:
                quarantine.add(b)
            if b in cutoffs and a not in cutoffs:
                quarantine.add(a)

    groups = defaultdict(list)
    for i, track in enumerate(tracks):
        if not track.benchmark:
            group = protected[i]
            track.cutoff = None if group in quarantine else cutoffs[group]
            groups[animals[i]].append(track)
    return [sorted(group, key=lambda t: (t.priority, t.study, t.name))
            for group in groups.values()]


def protected_mask(rows, test, minutes=None):
    """Independent time/coordinate join, including documented minute clocks."""
    # Restrict the large reference table before copying/joining it for an animal.
    # The margins include every possible match, even when seconds were omitted.
    relevant = test[TIME].ge(rows[TIME].min().floor("min")) & test[TIME].lt(
        rows[TIME].max().floor("min") + pd.Timedelta(minutes=1))
    for coordinate in (LON, LAT):
        relevant &= test[coordinate].between(rows[coordinate].min() - 1e-7,
                                             rows[coordinate].max() + 1e-7)
    test = test.loc[relevant]
    left, right = rows[GPS].copy(), test[GPS].copy()
    left["second"], right["second"] = left[TIME].dt.floor("s"), right[TIME].dt.floor("s")
    right["minute_clock"] = test.get("minute_clock", False)
    left[TIME], right[TIME] = left[TIME].dt.floor("min"), right[TIME].dt.floor("min")
    matched = left.reset_index(drop=True).rename_axis("row").reset_index().merge(
        right.drop_duplicates(), on=TIME, suffixes=("", "_test"))
    near = ((matched[LON] - matched[LON + "_test"]).abs() <= 1e-8) & (
        (matched[LAT] - matched[LAT + "_test"]).abs() <= 1e-8
    )
    minutes = minute_clock(rows) if minutes is None else minutes
    near &= matched["second"].eq(matched["second_test"]) | matched["minute_clock"] | minutes
    mask = np.zeros(len(rows), dtype=bool)
    mask[matched.loc[near, "row"].to_numpy(dtype=np.int64)] = True
    return mask


def thin_indices(times):
    """Keep the point nearest 20 minutes in each 10–30 minute window."""
    if not len(times):
        return np.array([], dtype=np.int64)
    kept, i = [0], 1
    while i < len(times):
        last = times[kept[-1]]
        lo = max(i, int(np.searchsorted(times, last + STEP_NS // 2)))
        hi = int(np.searchsorted(times, last + 3 * STEP_NS // 2, side="right"))
        if lo < hi:
            # argmin picks the earlier timestamp on a tie. Skip the whole window.
            kept.append(lo + int(np.argmin(np.abs(times[lo:hi] - last - STEP_NS))))
            i = hi
        elif lo < len(times):
            kept.append(lo)
            i = lo + 1
        else:
            break
    return np.asarray(kept, dtype=np.int64)


def read_source(source, transform=None):
    removed, changes = Counter(), Counter()
    tracks = list(read_tracks(source, False, removed, changes, transform))
    return tracks, removed, changes


def merge_studies(sources, studies, taxonomy, counts, report, transform=None):
    tracks = []
    changes_total = report.setdefault("changes", Counter())
    report["release_sha256"] = sha256(studies.parent / "release.yaml")
    for source in benchmark_sources(studies):
        tracks.extend(read_tracks(source, True, Counter(), Counter()))
        report["benchmark"].append(dict(path=str(source.path), sha256=sha256(source.path),
                                        manifest_sha256=sha256(source.path.with_name("manifest.json"))))
    protected = [t.fixes.loc[t.fixes[SET_COL].isin(
        ["test_temporal", "test_individual"]), GPS].assign(minute_clock=t.minute_clock) for t in tracks]
    test = pd.concat(protected, ignore_index=True).drop_duplicates()
    if not len(test):
        raise ValueError(f"No held-out MoveBench observations under {studies}")
    # map returns results in input order, preserving deterministic source ownership.
    with ProcessPoolExecutor(max_workers=min(4, len(sources))) as pool:
        loaded = pool.map(partial(read_source, transform=transform), sources)
        for source_index, (source, (animals, removed, changes)) in enumerate(zip(sources, loaded), 1):
            tracks.extend(animals)
            counts.update(removed)
            changes_total.update(changes)
            report["inputs"].append(dict(path=str(source.path), sha256=sha256(source.path),
                                         priority=source.priority, rows=removed, changes=changes,
                                         metadata=[dict(path=str(p), sha256=sha256(p)) for p in source.metadata]))
            if source_index % 25 == 0 or source_index == len(sources):
                print(f"Read {source_index}/{len(sources)} sources: {counts['input']:,} rows", flush=True)
    unreviewed = set().union(*(set(t.fixes[TAXON]) for t in tracks if not t.benchmark)) - set(taxonomy.by_input)
    if unreviewed:
        raise ValueError(f"Taxa need reviewed local mappings: {sorted(unreviewed)}")
    print(f"Checking {len(tracks):,} tracks against {len(test):,} held-out fixes", flush=True)
    by_study, origins = defaultdict(list), defaultdict(dict)
    for group in group_tracks(tracks, taxonomy):
        first = group[0]
        cutoff = None if any(t.cutoff is None for t in group) else min(t.cutoff for t in group)
        sources_of_animal = [{"study": t.study, "individual": t.name,
                              "minute_clock": t.minute_clock} for t in group]
        report["animals"].append(dict(study=first.study, individual=first.name,
                                     sources=sources_of_animal,
                                     cutoff=None if cutoff is None else str(cutoff)))
        if cutoff is None or cutoff == pd.Timestamp.min:
            key = "partial_copy" if cutoff is None else "individual_holdout"
            counts[key] += sum(len(t.fixes) for t in group)
            continue
        fixes = pd.concat([t.fixes for t in group], ignore_index=True)
        before = fixes[TIME] < cutoff
        counts["temporal_holdout"] += int((~before).sum())
        fixes = fixes.loc[before]
        known = set(fixes[TAXON]) - {UNKNOWN}
        duplicate = fixes.duplicated(GPS)
        counts["duplicate"] += int(duplicate.sum())
        fixes = fixes.loc[~duplicate].copy()
        if len(known) == 1:
            changes_total["merged_animal_taxon"] += int(fixes[TAXON].eq(UNKNOWN).sum())
            fixes[TAXON] = fixes[TAXON].replace(UNKNOWN, next(iter(known)))
        if len(fixes):
            by_study[first.study].append(fixes.assign(**{ID: first.name}))
            origins[first.study][first.name] = sources_of_animal
    tracks.clear()

    for study, parts in sorted(by_study.items()):
        yield study, parts, origins[study]


def calendar_features(rows):
    # The model uses mean solar time at each longitude.
    local = rows[TIME] + pd.to_timedelta(rows[LON] / 15, unit="h")
    hour = local.dt.hour + local.dt.minute / 60 + local.dt.second / 3600
    day = local.dt.dayofyear
    return np.column_stack([
        f(2 * np.pi * value / period)
        for value, period in ((hour, 24), (day, 365.25))
        for f in (np.sin, np.cos)
    ]).astype(np.float32)


def exclude_test_aliases(study, rows, origins, audit, counts, report):
    kept = []
    for name, animal in rows.groupby(ID, sort=False):
        findings, excluded = audit.check(study, name, animal, origins[name])
        counts["screening"] += int(excluded.sum())
        report.setdefault("screening", []).extend(findings)
        kept.append(animal.loc[~excluded])
    return pd.concat(kept, ignore_index=True) if kept else rows.iloc[:0]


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
        self.tracks, self.inputs, self.warnings = [], [], []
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
        self.minute_clocks = np.asarray([t.minute_clock for t in self.tracks])[self.reference]
        self.protected = points.loc[self.test, GPS].assign(minute_clock=self.minute_clocks[self.test])
        self.tree = cKDTree(self.xy)
        self.track_seconds = [t.fixes[TIME].to_numpy("datetime64[s]").astype(np.int64)
                              for t in self.tracks]
        self.track_xy = [t.fixes[[LON, LAT]].to_numpy() for t in self.tracks]

    def check(self, study, individual, rows, origins):
        times = rows[TIME].to_numpy("datetime64[ns]").view("int64")
        seconds = times // 1_000_000_000
        minutes = source_minute_clock(rows, origins)
        xy = rows[[LON, LAT]].to_numpy()
        flagged = np.zeros(len(rows), dtype=bool)
        findings, hits, nearby_rows = [], [], []
        supported = set()

        def record(reason, mask, **evidence):
            flagged[:] |= mask
            findings.append(dict(study=study, individual=individual, reason=reason,
                                 points=int(np.sum(mask)), **evidence))

        for origin in origins:
            reference = self.identities.get((origin["study"], origin["individual"]))
            if reference is not None:
                cutoff = reference.cutoff
                if minutes and pd.Timestamp.min < cutoff < pd.Timestamp.max:
                    cutoff = cutoff.floor("min")
                bad = times >= cutoff.value
                if bad.any():
                    record("held_out_identity", bad, benchmark_study=reference.study,
                           benchmark_individual=reference.name)

        exact = np.zeros(len(rows), dtype=bool)
        for start in range(0, len(rows), 20_000):
            nearby = self.tree.query_ball_point(xy[start:start + 20_000], 1e-5, p=np.inf)
            lengths = np.fromiter((len(v) for v in nearby), dtype=np.int64)
            if not lengths.sum():
                continue
            left = np.repeat(np.arange(start, start + len(nearby)), lengths)
            right = np.concatenate([v for v in nearby if len(v)]).astype(np.int64)
            units = np.where(minutes | self.minute_clocks[right], 60, 1)
            offsets = (seconds[left] // units - self.times[right] // 1_000_000_000 // units) * units
            close = np.max(np.abs(xy[left] - self.xy[right]), axis=1)
            exact[left[(offsets == 0) & self.test[right] & (close <= 1e-8)]] = True
            precise = copied_coordinates(xy[left], self.xy[right])
            pairs = pd.MultiIndex.from_arrays([left, self.reference[right]])
            nearby_rows.append(pd.DataFrame(dict(row=left, reference=self.reference[right])).drop_duplicates())
            # A same-time observation explains a revisit to the same location.
            explained = pairs.isin(pairs[(offsets == 0) & precise])
            keep = (offsets == 0) | (precise & ~explained)
            hits.append(pd.DataFrame(dict(row=left[keep], reference=self.reference[right[keep]],
                                          point=right[keep], offset=offsets[keep], precise=precise[keep])))
        if exact.any():
            record("protected_gps", exact)
        if hits:
            hits = pd.concat(hits, ignore_index=True).drop_duplicates()
            for reference_id, pairs in hits.groupby("reference", sort=False):
                reference = self.tracks[reference_id]
                named = any(o["individual"] == reference.name for o in origins)
                unit = 60 if minutes or reference.minute_clock else 1
                cutoff = reference.cutoff
                if unit == 60 and pd.Timestamp.min < cutoff < pd.Timestamp.max:
                    cutoff = cutoff.floor("min")
                evidence = dict(benchmark_study=reference.study, benchmark_individual=reference.name)
                safe_offsets = []
                for offset, matches in pairs.groupby("offset", sort=False):
                    indices = np.unique(matches.row.to_numpy())
                    if (len(indices) < (5 if named else 20)
                            or np.ptp(times[indices]) < HOUR_NS
                            or len(np.unique(xy[indices].round(5), axis=0)) < 3):
                        continue
                    _, left, right = np.intersect1d(
                        (seconds - offset) // unit, self.track_seconds[reference_id] // unit,
                        return_indices=True,
                    )
                    precise = copied_coordinates(xy[left], self.track_xy[reference_id][right])
                    same = (precise if offset else
                            np.max(np.abs(xy[left] - self.track_xy[reference_id][right]), axis=1) <= 1e-5)
                    matching = np.flatnonzero(precise)
                    runs = np.split(matching, np.flatnonzero(np.diff(matching) > 1) + 1)
                    section = any(len(run) >= 20 and np.ptp(times[left[run]]) >= HOUR_NS
                                  and len(np.unique(xy[left[run]].round(5), axis=0)) >= 3 for run in runs)
                    if not len(same) or (same.mean() < .9 and not section):
                        continue
                    supported.add(reference_id)
                    if offset:
                        if not np.any(times - int(offset) * 1_000_000_000 >= cutoff.value):
                            safe_offsets.append(offset)
                            continue
                        bad, reason = np.ones(len(rows), dtype=bool), "uncertain_clock_copy"
                    else:
                        bad, reason = times >= cutoff.value, "matched_test_animal"
                    if bad.any():
                        record(reason, bad, matching_points=len(indices),
                               clock_offset_seconds=int(offset), **evidence)

                # Moving locations copied in the same order also expose clocks
                # whose error varies. Repeated/ambiguous locations are not evidence.
                sequence = pairs.loc[pairs.precise & pairs.offset.ne(0)
                                     & ~pairs.offset.isin(safe_offsets), ["row", "point"]].drop_duplicates()
                sequence = sequence.loc[~sequence.row.duplicated(keep=False)
                                        & ~sequence.point.duplicated(keep=False)].sort_values("row")
                order = sequence.point.to_numpy()
                runs = np.split(np.arange(len(sequence)), np.flatnonzero(np.diff(order) <= 0) + 1)
                for run in runs:
                    if len(run) < 20:
                        continue
                    left, right = sequence.row.to_numpy()[run], order[run]
                    if np.ptp(times[left]) < HOUR_NS or len(np.unique(xy[left].round(5), axis=0)) < 3:
                        continue
                    span = min(int(np.ptp(left)) + 1, int(np.ptp(right)) + 1)
                    if len(run) < .9 * span:
                        continue  # Sparse ordered revisits are not a copied section.
                    supported.add(reference_id)
                    earliest_offset = int((times[left] - self.times[right]).min())
                    if not self.test[right].any() and int(times.max()) - earliest_offset < cutoff.value:
                        continue
                    record("uncertain_clock_sequence", np.ones(len(rows), dtype=bool),
                           matching_points=len(left), **evidence)
                    break

        if nearby_rows:
            nearby_rows = pd.concat(nearby_rows, ignore_index=True).drop_duplicates()
            for reference_id, candidates in nearby_rows.groupby("reference", sort=False):
                if reference_id in supported:
                    continue
                indices = candidates.row.to_numpy()
                if (len(indices) < 5 or np.ptp(times[indices]) < HOUR_NS
                        or len(np.unique(xy[indices].round(5), axis=0)) < 3):
                    continue
                reference = self.tracks[reference_id]
                self.warnings.append(dict(study=study, individual=individual,
                                          reason="weak_spatial_match", matching_points=len(indices),
                                          benchmark_study=reference.study,
                                          benchmark_individual=reference.name))
        return findings, flagged


def audit_study(study_id, compiled, excluded_identities):
    audit = _worker_screening
    audit.warnings = []
    dataset = compiled.manifest.root
    findings, checked, flagged = [], 0, 0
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
        issues, excluded = audit.check(study_id, name, rows, origins)
        identities = {(study_id, name)} | {(o["study"], o["individual"]) for o in origins}
        if identities & excluded_identities:
            issues.append(dict(study=study_id, individual=name, reason="excluded_identity_output",
                               points=len(rows)))
            excluded[:] = True
        # A direct time/coordinate join is independent of trajectory matching.
        exact = protected_mask(rows, audit.protected, source_minute_clock(rows, origins))
        if exact.any():
            issues.append(dict(study=study_id, individual=name, reason="protected_gps_output",
                               points=int(exact.sum())))
        findings.extend(issues)
        flagged += int((excluded | exact).sum())
        checked += len(rows)
    return findings, checked, flagged, audit.warnings


def audit_dataset(dataset, studies):
    taxonomy = load_taxonomy_vocabulary(dataset / "taxonomy_mappings.csv")
    compiled = CompiledDataset(dataset, taxonomy)
    manifest = json.loads((dataset / "manifest.json").read_text())
    if manifest["taxonomy_sha256"] != taxonomy.csv_sha256:
        raise ValueError("Taxonomy checksum mismatch")
    audit = LeakageAudit(studies)
    preparation = dataset / "preparation.json"
    declared = json.loads(preparation.read_text()).get("excluded_identities", []) if preparation.exists() else []
    excluded_identities = set(EXCLUDED_IDENTITIES) | {tuple(item) for item in declared}
    findings, warnings, checked, flagged = [], [], 0, 0
    with ProcessPoolExecutor(max_workers=4, initializer=initialize_screening_worker,
                             initargs=(audit,)) as pool:
        results = pool.map(partial(audit_study, compiled=compiled, excluded_identities=excluded_identities),
                           compiled.manifest.study_order)
        for issues, n, bad, weak in results:
            findings.extend(issues)
            checked += n
            flagged += bad
            warnings.extend(weak)
    return dict(passed=not findings, checked_points=checked, flagged_points=flagged,
                findings=findings, weak_matches=warnings, benchmark=audit.inputs,
                release_sha256=sha256(studies.parent / "release.yaml"),
                dataset_sha256=compiled.manifest.manifest_sha256,
                audit_sha256=sha256(__file__))



def compile_study(root, study, rows, compiler_sha, origins):
    # Fit only after every exclusion. Burst boundaries are independent of horizon.
    points = rows[[ID, *GPS]]
    gaps = fit_interval_gap_cutoffs(points)
    supports = {}
    for hours in SUPPORT_HOURS:
        steps = prepare_interval_step_starts(
            points, step_time_s=round(hours * 3600), gap_cutoffs=gaps
        )
        lengths = steps.loc[steps.valid_step_start, "step_length_m"]
        if len(lengths):
            supports[hours] = compute_step_length_extent_m(
                lengths, step_q=0.95, step_multiplier=2.0
            )
    if not supports:
        return None

    n = len(rows)
    starts = np.flatnonzero(rows[ID].ne(rows[ID].shift())).astype(np.uint32)
    bursts = np.flatnonzero(steps.burst_id.ne(steps.burst_id.shift())
                            | rows[ID].ne(rows[ID].shift())).astype(np.uint32)
    ends = np.append(bursts, np.uint32(n))
    codes, taxa = pd.factorize(rows[TAXON], sort=True)
    arrays = {
        "point_ids": (rows[POINT_ID_COL].to_numpy(dtype=np.int64)
                      if POINT_ID_COL in rows else np.arange(n, dtype=np.int64)),
        "timestamps_ns": rows[TIME].to_numpy("datetime64[ns]").view("int64"),
        "longitudes": rows[LON].to_numpy(),
        "latitudes": rows[LAT].to_numpy(),
        "time_features": calendar_features(rows),
        "taxon_codes": codes.astype(np.uint32),
        "individual_starts": np.repeat(starts, np.diff(np.append(starts, n))),
        "burst_starts": np.repeat(bursts, np.diff(ends)),
        "burst_ends": np.repeat(ends[1:], np.diff(ends)),
    }
    directory = root / "studies" / study
    directory.mkdir(parents=True)
    descriptors = {}
    for name in ARRAY_NAMES:
        path = directory / f"{name}.npy"
        np.save(path, arrays[name], allow_pickle=False)
        descriptors[name] = dict(
            path=path.relative_to(root).as_posix(), size=path.stat().st_size,
            dtype=arrays[name].dtype.str, shape=arrays[name].shape, sha256=sha256(path),
        )
    path = directory / "study.json"
    digest = hashlib.sha256(pd.util.hash_pandas_object(rows, index=False).values).hexdigest()
    write_json(path, dict(
        version=COMPILED_STUDY_VERSION, study_id=study, kind="training", row_count=n,
        source_identity={"name": study, "cleaned_rows_sha256": digest},
        compiler_sha256=compiler_sha, requested_support_horizons=SUPPORT_HOURS,
        support_horizons=list(supports), support_meters=list(supports.values()),
        taxon_dictionary=taxa.tolist(), individual_boundary_starts=starts.tolist(),
        individual_names=rows[ID].iloc[starts].tolist(), arrays=descriptors,
        individual_sources={name: origins[name] for name in rows[ID].unique()},
        context_sequence_lengths={}, evaluation_indexes={},
    ))
    return dict(manifest=path.relative_to(root).as_posix(), row_count=n, manifest_sha256=sha256(path))


def initialize_screening_worker(screening):
    # Install the large reference lookup once per process, not once per study.
    global _worker_screening
    _worker_screening = screening
    _worker_screening.protected = screening.protected.drop_duplicates()


def prepare_study(item, root, compiler_sha):
    study, parts, origins = item
    screening = _worker_screening
    screening.warnings = []
    counts, report = Counter(), {}
    rows = pd.concat(parts, ignore_index=True)
    exact = np.zeros(len(rows), dtype=bool)
    for name, indices in rows.groupby(ID, sort=False).indices.items():
        exact[indices] = protected_mask(rows.iloc[indices], screening.protected,
                                       any(o["minute_clock"] for o in origins[name]))
    counts["protected_gps"] += int(exact.sum())
    rows = rows.loc[~exact].sort_values([ID, TIME], kind="stable")
    # Check raw histories: thinning can otherwise hide the matching fixes.
    rows = exclude_test_aliases(study, rows, origins, screening, counts, report)
    keep = []
    times = rows[TIME].to_numpy("datetime64[ns]").view("int64")
    for indices in rows.groupby(ID, sort=False).indices.values():
        keep.extend(indices[thin_indices(times[indices])])
    counts["thinned"] += len(rows) - len(keep)
    rows = rows.iloc[keep].reset_index(drop=True)
    entry = compile_study(root, study, rows, compiler_sha, origins) if keep else None
    return study, len(rows), entry, counts, report.get("screening", []), screening.warnings


def prepare_movebench_study(source, root, compiler_sha, taxa):
    rows = load_trajectories_csv(source.path)
    counts = Counter(input=len(rows))
    counts["non_training"] = int(rows[SET_COL].ne("train").sum())
    rows = rows.loc[rows[SET_COL].eq("train")]
    columns = [ID, *GPS, TAXON, POINT_ID_COL]
    valid = rows[columns].notna().all(axis=1)
    counts["invalid"] = int((~valid).sum())
    rows = rows.loc[valid, columns].sort_values(
        [ID, TIME, POINT_ID_COL], kind="stable"
    ).reset_index(drop=True)
    rows[ID] = rows[ID].astype(str)
    rows[TAXON] = rows[TAXON].astype(str).str.strip()
    unreviewed = set(rows[TAXON]) - taxa
    if unreviewed:
        raise ValueError(f"Taxa need reviewed local mappings: {sorted(unreviewed)}")
    study = source.path.parent.name
    origins = {name: [dict(study=study, individual=name)] for name in rows[ID].unique()}
    entry = compile_study(root, study, rows, compiler_sha, origins) if len(rows) else None
    return study, len(rows), entry, counts, [], []


def prepare(sources, studies, output, taxonomy_csv=ROOT / "taxonomy_mappings.csv", transform=None,
            excluded_identities=()):
    if output.exists():
        raise FileExistsError(output)
    movebench_only = sources is None
    if movebench_only:
        sources = benchmark_sources(studies)
    elif not sources or len({s.path.stem for s in sources}) != len(sources):
        raise ValueError("Expected nonempty training sources with unique study IDs")
    compiler_sha = sha256(__file__)
    screening = None if movebench_only else LeakageAudit(studies)
    counts, entries = Counter(), {}
    report = dict(inputs=[], benchmark=[], animals=[], unsupported=[], rows=counts,
                  excluded_identities=[] if movebench_only else [*EXCLUDED_IDENTITIES, *excluded_identities])
    if movebench_only:
        report["release_sha256"] = sha256(studies.parent / "release.yaml")
        report["inputs"] = [dict(path=str(s.path), sha256=sha256(s.path),
                                 manifest_sha256=sha256(s.path.with_name("manifest.json")))
                            for s in sources]
        report["input_rows"] = "After MoveBench outlier and timestamp filtering"
    if transform is not None:
        import inspect
        report["extension_sha256"] = sha256(inspect.getsourcefile(getattr(transform, "func", transform)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary)
        shutil.copyfile(taxonomy_csv, root / "taxonomy_mappings.csv")
        taxonomy = load_taxonomy_vocabulary(root / "taxonomy_mappings.csv")
        if UNKNOWN not in taxonomy.by_input:
            # Preserve every existing row/node ID; unknown adds no taxonomy nodes.
            with (root / "taxonomy_mappings.csv").open("a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(taxonomy.rows[0]))
                writer.writerow({"input_name": UNKNOWN})
            taxonomy = load_taxonomy_vocabulary(root / "taxonomy_mappings.csv")
        report["weak_matches"] = []
        with ProcessPoolExecutor(max_workers=4,
                                 initializer=None if movebench_only else initialize_screening_worker,
                                 initargs=() if movebench_only else (screening,)) as pool:
            if movebench_only:
                compiled = pool.map(partial(prepare_movebench_study, root=root,
                                           compiler_sha=compiler_sha, taxa=set(taxonomy.by_input)), sources)
            else:
                merged = merge_studies(sources, studies, taxonomy, counts, report, transform)
                compiled = pool.map(partial(prepare_study, root=root, compiler_sha=compiler_sha), merged)
            for study, n, entry, removed, findings, warnings in compiled:
                counts.update(removed)
                report.setdefault("screening", []).extend(findings)
                report["weak_matches"].extend(warnings)
                if not n:
                    continue
                if entry is None:
                    counts["unsupported"] += n
                    report["unsupported"].append(dict(study=study, points=n,
                                                      reason="No valid forecast pair at a supported horizon"))
                    continue
                entries[study] = entry
                counts["retained"] += n
                print(study, n, flush=True)
        accounted = sum(value for key, value in counts.items() if key != "input")
        if not entries or accounted != counts["input"]:
            raise ValueError(f"Empty dataset or inconsistent row accounting: {counts}")
        write_json(root / "preparation.json", report)
        write_json(root / "manifest.json", dict(
            version=COMPILED_DATASET_VERSION, kind="training", studies=entries,
            study_order=list(entries), compiler_sha256=compiler_sha,
            compiler_config=dict(support_horizons=SUPPORT_HOURS,
                                 context_sequence_lengths={}, training_split="train",
                                 movebench_release="1.0.0",
                                 training_source="movebench" if movebench_only else "production"),
            row_counts=counts, taxonomy_sha256=taxonomy.csv_sha256,
        ))
        if not movebench_only:
            audit = audit_dataset(root, studies)
            write_json(root / "audit.json", audit)
            if not audit["passed"]:
                raise ValueError("Leakage audit failed; dataset was not published:\n" + json.dumps(audit, indent=2))
        root.rename(output)
    print(json.dumps(dict(counts)), sha256(output / "manifest.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path,
                        help="Expanded production CSVs; omit to compile only MoveBench training data")
    parser.add_argument("--studies", type=Path, required=True, help="MoveBench 1.0.0 studies directory")
    parser.add_argument("--output", type=Path, required=True, help="New compiled training directory")
    args = parser.parse_args()
    prepare(training_sources(args.csv_dir) if args.csv_dir is not None else None,
            args.studies, args.output)


if __name__ == "__main__":
    main()
