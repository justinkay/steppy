from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.audit_dataset import LeakageAudit, audit_dataset
from scripts.prepare_dataset import (
    GPS, ID, LAT, LON, SET_COL, TAXON, TIME, UNKNOWN,
    Source, Track, benchmark_sources, calendar_features, compile_study,
    group_tracks, prepare, protected_mask, read_tracks, thin_indices,
)
from steppy.compiled_data import CompiledDataset
from steppy.config import ROOT
from steppy.taxonomy import load_taxonomy_vocabulary


def fixes(n=80, name="bird", longitude=10, taxon="Branta leucopsis"):
    return pd.DataFrame({ID: name, TIME: pd.date_range("2020-01-01", periods=n, freq="20min"),
                         LON: longitude + np.arange(n) * .01,
                         LAT: 30 + np.sin(np.arange(n)) * .01, TAXON: taxon})


def benchmark(tmp_path, rows=None):
    rows = fixes() if rows is None else rows.copy()
    if SET_COL not in rows:
        rows[SET_COL] = "train"
        rows.loc[rows.index >= len(rows) * .75, SET_COL] = "test_temporal"
    root = tmp_path / "benchmark"
    directory = root / "studies" / "published"
    directory.mkdir(parents=True)
    rows.to_csv(directory / "trajectories.csv", index=False)
    (directory / "manifest.json").write_text(json.dumps({"source_csv": "/original/official.csv"}))
    (root / "release.yaml").write_text(yaml.safe_dump({"studies": ["published"]}))
    return root / "studies"


def track(study, rows, *, benchmark=False, cutoff=pd.Timestamp.max, priority=0):
    return Track(study, rows[ID].iloc[0], rows.drop(columns=ID), benchmark, cutoff, priority)


@pytest.mark.parametrize("minutes, expected", [
    ([0, 10, 30], [0, 1]),  # Earlier tie; consume the entire initial window.
    ([0, 15, 25, 35], [0, 1, 3]),
    ([0, 5, 40, 46, 59, 70], [0, 2, 4]),
    ([], []),
])
def test_production_thinning(minutes, expected):
    assert thin_indices(np.asarray(minutes, dtype=np.int64) * 60_000_000_000).tolist() == expected


def test_text_ids_unknown_labels_and_source_filters(tmp_path):
    rows = fixes(7)
    rows[ID] = ["001", "6129", "6129", "valid", "invalid", "test", "outlier"]
    rows[TAXON] = ["", "Branta leucopsis", "Branta leucopsis", "", "", " TEST ", ""]
    rows.loc[4, LAT] = 91
    rows["manually-marked-outlier"] = [False] * 6 + [True]
    path = tmp_path / "source.csv"
    rows.to_csv(path, index=False)
    counts, changes = Counter(), Counter()
    tracks = list(read_tracks(Source(path), False, counts, changes))
    assert {t.name for t in tracks} == {"001", "6129", "valid"}
    assert len(next(t for t in tracks if t.name == "6129").fixes) == 2
    assert next(t for t in tracks if t.name == "001").fixes[TAXON].iloc[0] == UNKNOWN
    assert counts == Counter(input=7, invalid=1, equipment=1, outlier=1)


def test_only_documented_coordinates_are_corrected(tmp_path):
    rows = fixes(3, name="U448")
    rows.loc[0, TIME] = pd.Timestamp("2014-10-16 15:45:00")
    rows[LON] = [180.0299 + 1e-12, 180.03, 20]
    path = tmp_path / "costa2024_elephant_seals.csv"
    rows.to_csv(path, index=False)
    counts, changes = Counter(), Counter()
    result = list(read_tracks(Source(path), False, counts, changes))[0].fixes
    assert len(result) == 2
    assert result[LON].iloc[0] == pytest.approx(-179.9701)
    assert changes["longitude_corrected"] == 1
    assert counts["invalid"] == 1


def test_duplicate_merge_keeps_unique_parts_and_source_priority():
    rows = fixes()
    a = track("production", rows.iloc[:60], priority=0)
    b = track("extra", rows.iloc[20:].assign(**{ID: "alias"}), priority=1)
    taxonomy = load_taxonomy_vocabulary(ROOT / "taxonomy_mappings.csv")
    groups = group_tracks([a, b], taxonomy)
    assert len(groups) == 1
    assert groups[0][0] is a
    assert len(pd.concat([t.fixes for t in groups[0]]).drop_duplicates(GPS)) == 80


def test_partial_copy_is_quarantined_not_merged():
    original = fixes()
    copied = original.copy()
    copied.loc[40:, LON] += 5
    copied[ID] = "copy"
    reference = track("official", original, benchmark=True, cutoff=original[TIME].iloc[60])
    a, b = track("official", original), track("extra", copied)
    taxonomy = load_taxonomy_vocabulary(ROOT / "taxonomy_mappings.csv")
    groups = group_tracks([reference, a, b], taxonomy)
    assert len(groups) == 2
    assert a.cutoff == reference.cutoff
    assert b.cutoff is None


def test_coordinate_bin_boundaries_and_conflicting_species():
    rows = fixes()
    rows[LON] = 10.0000099 + np.arange(len(rows)) * .001
    reference = track("official", rows, benchmark=True, cutoff=pd.Timestamp.min)
    a = track("a", rows.assign(**{ID: "a", TAXON: "alpha"}))
    b = track("b", rows.assign(**{ID: "b", TAXON: UNKNOWN, LON: rows[LON] + 2e-7}))
    c = track("c", rows.assign(**{ID: "c", TAXON: "beta"}))
    vocabulary = SimpleNamespace(by_input={"alpha": {"species": "alpha"},
                                          "beta": {"species": "beta"}})
    groups = group_tracks([reference, a, b, c], vocabulary)
    assert len(groups) == 2  # Unknown cannot bridge alpha and beta.
    assert all(t.cutoff == pd.Timestamp.min for group in groups for t in group)


@pytest.mark.parametrize("milliseconds", [0, 700])
def test_audit_detects_shift_partial_and_isolated_copies(tmp_path, milliseconds):
    rows = fixes()
    rows[SET_COL] = "test_individual"
    audit = LeakageAudit(benchmark(tmp_path, rows))
    shifted = rows.copy()
    shifted[TIME] += pd.Timedelta(hours=3, milliseconds=milliseconds)
    shifted.loc[40:, LON] += 20
    findings, count = audit.check("external", "alias", shifted, [])
    assert count == len(rows)
    assert any(f["reason"] == "uncertain_clock_copy" and f["clock_offset_seconds"] == 10800
               for f in findings)
    findings, count = audit.check("external", "different", rows.iloc[:1], [])
    assert count == 1
    assert [f["reason"] for f in findings] == ["protected_gps"]


def test_audit_protects_entire_known_individual_without_coincident_fixes(tmp_path):
    rows = fixes()
    rows[SET_COL] = "test_individual"
    audit = LeakageAudit(benchmark(tmp_path, rows))
    earlier = fixes(longitude=90)
    earlier[TIME] -= pd.Timedelta(days=100)
    findings, count = audit.check("renamed", "alias", earlier,
                                  [dict(study="official", individual="bird")])
    assert count == len(earlier)
    assert findings[0]["reason"] == "held_out_identity"


def test_nearby_revisits_do_not_establish_a_shifted_copy(tmp_path):
    rows = fixes()
    audit = LeakageAudit(benchmark(tmp_path, rows))
    revisits = rows.copy()
    revisits[TIME] += pd.Timedelta(hours=3)
    revisits[LON] += 5e-6  # Nearby, but distinct GPS measurements.
    findings, count = audit.check("different", "animal", revisits, [])
    assert not findings
    assert count == 0


def test_audit_allows_repeated_locations_and_shifted_past_history(tmp_path):
    rows = fixes()
    rows.loc[1::2, [LON, LAT]] = rows.loc[::2, [LON, LAT]].to_numpy()
    audit = LeakageAudit(benchmark(tmp_path, rows))
    history = rows.iloc[:40].copy()
    assert not audit.check("official", "bird", history, [dict(study="official", individual="bird")])[0]
    history[TIME] -= pd.Timedelta(seconds=30)
    assert not audit.check("alias", "bird", history, [dict(study="alias", individual="bird")])[0]


def test_protected_gps_catches_fractional_second_rounding(tmp_path):
    rows = fixes(1)
    rows[SET_COL] = "test_individual"
    audit = LeakageAudit(benchmark(tmp_path, rows))
    rounded = rows.copy()
    rounded[TIME] += pd.Timedelta(milliseconds=700)
    assert protected_mask(rounded, rows).tolist() == [True]
    assert audit.check("copy", "other", rounded, [])[1] == 1


def test_audit_detects_rounded_coordinates_with_a_shifted_clock(tmp_path):
    rows = fixes()
    rows[SET_COL] = "test_individual"
    audit = LeakageAudit(benchmark(tmp_path, rows))
    rounded = rows.copy()
    rounded[[LON, LAT]] = rounded[[LON, LAT]].round(5)
    rounded[TIME] += pd.Timedelta(hours=3)
    findings, count = audit.check("alias", "different", rounded, [])
    assert count == len(rows)
    assert any(f["reason"] == "uncertain_clock_copy" for f in findings)


def test_incomplete_benchmark_cannot_pass(tmp_path):
    studies = benchmark(tmp_path)
    (studies.parent / "release.yaml").write_text(yaml.safe_dump({"studies": ["published", "missing"]}))
    with pytest.raises(ValueError, match="Incomplete"):
        benchmark_sources(studies)


def test_compile_bursts_never_cross_animals(tmp_path):
    rows = pd.concat([fixes(10, name="a"), fixes(10, name="b")], ignore_index=True)
    compile_study(tmp_path, "source", rows, "fixture", {n: [] for n in ("a", "b")})
    ends = np.load(tmp_path / "studies/source/burst_ends.npy")
    starts = np.load(tmp_path / "studies/source/burst_starts.npy")
    assert np.all(ends[:10] <= 10)
    assert np.all(starts[10:] >= 10)


def test_solar_features_use_longitude_across_date_boundary():
    rows = pd.DataFrame({TIME: [pd.Timestamp("2020-01-01 23:00")], LON: [30]})
    value = calendar_features(rows)[0]
    assert value[0] == pytest.approx(np.sin(2 * np.pi / 24))
    assert value[2] == pytest.approx(np.sin(2 * np.pi * 2 / 365.25))


def test_end_to_end_preparation_and_audit(tmp_path):
    studies = benchmark(tmp_path)
    csv_dir = tmp_path / "inputs"
    csv_dir.mkdir()
    rows = fixes()
    rows.to_csv(csv_dir / "official.csv", index=False)
    rows.assign(**{ID: "copy"}).to_csv(csv_dir / "copy.csv", index=False)
    fixes(10, name="001", longitude=90, taxon="").to_csv(csv_dir / "unknown.csv", index=False)
    fixes(1, name="lonely", longitude=-90).to_csv(csv_dir / "unsupported.csv", index=False)
    output = tmp_path / "prepared"
    sources = [Source(csv_dir / name) for name in ("official.csv", "copy.csv", "unknown.csv", "unsupported.csv")]
    prepare(sources, studies, output)
    report = json.loads((output / "preparation.json").read_text())
    counts = report["rows"]
    assert counts["input"] == 171
    assert counts["retained"] == 70
    assert counts["unsupported"] == 1
    assert counts["temporal_holdout"] == 40
    assert counts["duplicate"] == 60
    assert sum(n for k, n in counts.items() if k != "input") == counts["input"]
    taxonomy = load_taxonomy_vocabulary(output / "taxonomy_mappings.csv")
    original = load_taxonomy_vocabulary(ROOT / "taxonomy_mappings.csv")
    assert taxonomy.node_to_id == original.node_to_id
    compiled = CompiledDataset(output, taxonomy)
    unknown = compiled.study("unknown")
    assert unknown.individual_names == ("001",)
    assert not unknown.taxonomy_nodes(0).any()
    assert audit_dataset(output, studies)["passed"]
    with pytest.raises(FileExistsError):
        prepare(sources, studies, output)


def test_all_unsafe_data_cannot_be_published(tmp_path):
    studies = benchmark(tmp_path)
    shifted = fixes()
    shifted[TIME] += pd.Timedelta(days=2)
    path = tmp_path / "shifted.csv"
    shifted.to_csv(path, index=False)
    output = tmp_path / "unpublished"
    with pytest.raises(ValueError, match="Empty dataset"):
        prepare([Source(path)], studies, output)
    assert not output.exists()


def test_uncertain_clock_alias_is_excluded_before_fitting(tmp_path):
    studies = benchmark(tmp_path)
    shifted = fixes()
    shifted[TIME] -= pd.Timedelta(days=2)
    shifted.to_csv(tmp_path / "shifted.csv", index=False)
    fixes(10, longitude=90).to_csv(tmp_path / "safe.csv", index=False)
    output = tmp_path / "prepared"
    prepare([Source(tmp_path / "shifted.csv"), Source(tmp_path / "safe.csv")], studies, output)
    report = json.loads((output / "preparation.json").read_text())
    assert report["rows"]["uncertain_alias"] == 80
    assert report["rows"]["retained"] == 10
    assert json.loads((output / "audit.json").read_text())["passed"]


def test_alias_checks_precede_thinning_that_would_hide_all_matches(tmp_path):
    reference = fixes()
    reference[TIME] += pd.Timedelta(minutes=10)
    reference[SET_COL] = "test_individual"
    studies = benchmark(tmp_path, reference)
    copied = reference.drop(columns=SET_COL).assign(**{ID: "alias"})
    copied[TIME] -= pd.Timedelta(seconds=30)
    ordinary = fixes(name="alias", longitude=90)
    mixed = pd.concat([ordinary, copied]).sort_values(TIME)
    mixed.to_csv(tmp_path / "mixed.csv", index=False)
    fixes(10, longitude=-90).to_csv(tmp_path / "safe.csv", index=False)
    selected = mixed.iloc[thin_indices(mixed[TIME].to_numpy("datetime64[ns]").view("int64"))]
    assert selected[LON].min() >= 90  # No copied fix survives thinning.
    output = tmp_path / "prepared"
    prepare([Source(tmp_path / "mixed.csv"), Source(tmp_path / "safe.csv")], studies, output)
    report = json.loads((output / "preparation.json").read_text())
    assert report["rows"]["uncertain_alias"] == 160
    assert report["rows"]["retained"] == 10
