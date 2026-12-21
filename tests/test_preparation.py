from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.prepare_dataset import (
    GPS, ID, LAT, LON, SET_COL, TAXON, TIME, UNKNOWN, LeakageAudit, audit_dataset,
    Source, Track, benchmark_sources, calendar_features, compile_study,
    group_tracks, main, prepare, protected_mask, read_tracks, thin_indices,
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
    (root / "release.yaml").write_text(yaml.safe_dump({"release": "1.0.0", "studies": ["published"]}))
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


@pytest.mark.parametrize("case, protected", [("scattered", 25), ("nearby_section", 0)])
def test_weak_partial_matches_do_not_discard_an_entire_animal(tmp_path, case, protected):
    original = fixes(200)
    original[SET_COL] = "test_individual"
    studies = benchmark(tmp_path, original)
    nearby = original.drop(columns=SET_COL).assign(**{ID: "different", LON: original[LON] + 5e-5})
    if case == "scattered":
        nearby.loc[::8, LON] = original.loc[::8, LON]
    else:
        nearby.loc[:39, LON] = original.loc[:39, LON] + 5e-6
    nearby.to_csv(tmp_path / "nearby.csv", index=False)
    fixes(10, longitude=90).to_csv(tmp_path / "safe.csv", index=False)
    output = tmp_path / "prepared"
    prepare([Source(tmp_path / "nearby.csv"), Source(tmp_path / "safe.csv")], studies, output)
    report = json.loads((output / "preparation.json").read_text())
    assert report["rows"]["protected_gps"] == protected
    assert report["rows"]["retained"] == 210 - protected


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
    assert count.sum() == len(rows)
    assert any(f["reason"] == "uncertain_clock_copy" and f["clock_offset_seconds"] == 10800
               for f in findings)
    findings, count = audit.check("external", "different", rows.iloc[:1], [])
    assert count.sum() == 1
    assert [f["reason"] for f in findings] == ["protected_gps"]


def test_audit_protects_entire_known_individual_without_coincident_fixes(tmp_path):
    rows = fixes()
    rows[SET_COL] = "test_individual"
    audit = LeakageAudit(benchmark(tmp_path, rows))
    earlier = fixes(longitude=90)
    earlier[TIME] -= pd.Timedelta(days=100)
    findings, count = audit.check("renamed", "alias", earlier,
                                  [dict(study="official", individual="bird")])
    assert count.sum() == len(earlier)
    assert findings[0]["reason"] == "held_out_identity"


def test_nearby_revisits_do_not_establish_a_shifted_copy(tmp_path):
    rows = fixes()
    audit = LeakageAudit(benchmark(tmp_path, rows))
    revisits = rows.copy()
    revisits[TIME] += pd.Timedelta(hours=3)
    revisits[LON] += 5e-6  # Nearby, but distinct GPS measurements.
    findings, count = audit.check("different", "animal", revisits, [])
    assert not findings
    assert count.sum() == 0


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
    assert audit.check("copy", "other", rounded, [])[1].sum() == 1


def test_audit_detects_rounded_coordinates_with_a_shifted_clock(tmp_path):
    rows = fixes()
    rows[SET_COL] = "test_individual"
    audit = LeakageAudit(benchmark(tmp_path, rows))
    rounded = rows.copy()
    rounded[[LON, LAT]] = rounded[[LON, LAT]].round(5)
    rounded[TIME] += pd.Timedelta(hours=3)
    findings, count = audit.check("alias", "different", rounded, [])
    assert count.sum() == len(rows)
    assert any(f["reason"] == "uncertain_clock_copy" for f in findings)


def test_incomplete_benchmark_cannot_pass(tmp_path):
    studies = benchmark(tmp_path)
    (studies.parent / "release.yaml").write_text(yaml.safe_dump(
        {"release": "1.0.0", "studies": ["published", "missing"]}))
    with pytest.raises(ValueError, match="Incomplete"):
        benchmark_sources(studies)


def test_movebench_command_preserves_release_training_rows(tmp_path, monkeypatch):
    rows = fixes(80, taxon="Capreolus capreolus")
    rows[TIME] = pd.date_range("2020-01-01", periods=len(rows), freq="5min")
    rows["point_id"] = np.arange(len(rows)) * 3 + 100
    rows[SET_COL] = "train"
    rows.loc[60:69, SET_COL] = "test_temporal"
    rows.loc[70:, SET_COL] = "test_individual"
    rows.loc[5, SET_COL] = "unused"
    rows["manually-marked-outlier"] = False
    rows.loc[6, "manually-marked-outlier"] = True
    rows.loc[7, TAXON] = None
    rows.loc[8, LAT] = np.nan
    studies = benchmark(tmp_path, rows)
    # Two published studies with identical observations must remain separate.
    second = studies / "second"
    second.mkdir()
    for filename in ("trajectories.csv", "manifest.json"):
        (second / filename).write_bytes((studies / "published" / filename).read_bytes())
    (studies.parent / "release.yaml").write_text(yaml.safe_dump(
        {"release": "1.0.0", "studies": ["published", "second"]}))
    output = tmp_path / "movebench"
    monkeypatch.setattr(sys, "argv", ["prepare_dataset", "--studies", str(studies),
                                     "--output", str(output)])
    main()
    expected = rows.iloc[:60].drop(index=[5, 6, 7, 8])
    taxonomy = load_taxonomy_vocabulary(output / "taxonomy_mappings.csv")
    compiled = CompiledDataset(output, taxonomy)
    assert compiled.manifest.study_order == ("published", "second")
    assert compiled.manifest.compiler_config["movebench_release"] == "1.0.0"
    assert compiled.manifest.compiler_config["training_source"] == "movebench"
    for name in compiled.manifest.study_order:
        study = compiled.study(name)
        np.testing.assert_array_equal(study.point_ids, expected["point_id"])
        np.testing.assert_array_equal(study.timestamps_ns, expected[TIME].to_numpy("datetime64[ns]").view("int64"))
        np.testing.assert_allclose(study.latitudes, expected[LAT], rtol=0, atol=1e-13)
        np.testing.assert_allclose(study.longitudes, expected[LON], rtol=0, atol=1e-13)
        assert study.taxon_dictionary == ("Capreolus capreolus",)
        assert np.min(np.diff(study.timestamps_ns)) == 5 * 60_000_000_000
    report = json.loads((output / "preparation.json").read_text())
    assert report["rows"]["retained"] == 2 * len(expected)
    assert len(report["inputs"]) == 2
    assert report["excluded_identities"] == []
    with pytest.raises(FileExistsError):
        prepare(None, studies, output)


def test_movebench_rejects_another_release(tmp_path):
    studies = benchmark(tmp_path)
    (studies.parent / "release.yaml").write_text(yaml.safe_dump(
        {"release": "1.0.1", "studies": ["published"]}))
    output = tmp_path / "unpublished"
    with pytest.raises(ValueError, match="release 1.0.0"):
        prepare(None, studies, output)
    assert not output.exists()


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
    assert report["rows"]["screening"] == 80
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
    assert report["rows"]["screening"] == 160
    assert report["rows"]["retained"] == 10


@pytest.mark.parametrize("split, expected", [("test_individual", 0), ("test_temporal", 30)])
def test_jaguar_style_dropped_seconds_preserve_only_safe_history(tmp_path, split, expected):
    original = fixes(40, name="Dale")
    original[TIME] += pd.to_timedelta(np.arange(1, 41), unit="s")
    original[SET_COL] = split
    if split == "test_temporal":
        original.loc[:29, SET_COL] = "train"
    studies = benchmark(tmp_path, original)
    copied = original.drop(columns=SET_COL).assign(**{ID: "22"})
    copied[TIME] = copied[TIME].dt.floor("min")
    copied.to_csv(tmp_path / "copy.csv", index=False)
    fixes(10, longitude=90).to_csv(tmp_path / "safe.csv", index=False)
    output = tmp_path / "prepared"
    prepare([Source(tmp_path / "copy.csv"), Source(tmp_path / "safe.csv")], studies, output)
    report = json.loads((output / "preparation.json").read_text())
    assert report["rows"]["retained"] == expected + 10
    assert json.loads((output / "audit.json").read_text())["passed"]


def test_saved_output_check_independently_detects_dropped_seconds(tmp_path, monkeypatch):
    original = fixes(40)
    original[TIME] += pd.to_timedelta(np.arange(1, 41), unit="s")
    original[SET_COL] = "test_individual"
    studies = benchmark(tmp_path, original)
    copied = original.drop(columns=SET_COL).assign(**{ID: "copy"})
    copied[TIME] = copied[TIME].dt.floor("min")
    root = tmp_path / "compiled"
    root.mkdir()
    (root / "taxonomy_mappings.csv").write_bytes((ROOT / "taxonomy_mappings.csv").read_bytes())
    taxonomy = load_taxonomy_vocabulary(root / "taxonomy_mappings.csv")
    entry = compile_study(root, "copy", copied, "fixture", {"copy": []})
    (root / "manifest.json").write_text(json.dumps(dict(
        version=2, kind="training", study_order=["copy"], studies={"copy": entry},
        compiler_config={}, taxonomy_sha256=taxonomy.csv_sha256,
    )))
    monkeypatch.setattr(LeakageAudit, "check", lambda self, study, name, rows, origins:
                        ([], np.zeros(len(rows), dtype=bool)))
    result = audit_dataset(root, studies)
    assert not result["passed"]
    assert result["flagged_points"] == 40


@pytest.mark.parametrize("hours", [1, -5])
def test_pelican_style_shifted_copies(tmp_path, hours):
    original = fixes(40, name="pelican")
    original[SET_COL] = "test_individual"
    audit = LeakageAudit(benchmark(tmp_path, original))
    copied = original.copy()
    copied[TIME] += pd.Timedelta(hours=hours)
    findings, excluded = audit.check("external", "renamed", copied, [])
    assert np.sum(excluded) == len(copied)
    assert findings


def test_copied_sequence_with_variable_clock_errors(tmp_path):
    original = fixes(40)
    original[TIME] += pd.Timedelta(seconds=17)
    original[SET_COL] = "test_individual"
    audit = LeakageAudit(benchmark(tmp_path, original))
    copied = original.copy()
    copied[TIME] += pd.Timedelta(hours=2) + pd.to_timedelta(np.arange(1, 41), unit="s")
    findings, excluded = audit.check("external", "renamed", copied, [])
    assert np.sum(excluded) == len(copied)
    assert findings


def test_weak_spatial_similarity_is_reported_without_exclusion(tmp_path):
    original = fixes(40)
    original[SET_COL] = "test_individual"
    audit = LeakageAudit(benchmark(tmp_path, original))
    nearby = original.copy()
    nearby[TIME] += pd.Timedelta(hours=3)
    nearby[LON] += 5e-6
    findings, excluded = audit.check("external", "other-animal", nearby, [])
    assert not findings
    assert np.sum(excluded) == 0
    assert any(item["matching_points"] == 40 for item in audit.warnings)


def test_minute_matching_respects_source_file_precision(tmp_path):
    original = fixes(40)
    original[TIME] += pd.to_timedelta(np.arange(1, 41), unit="s")
    original[SET_COL] = "test_individual"
    audit = LeakageAudit(benchmark(tmp_path, original))
    nearby = original.copy()
    nearby[TIME] = nearby[TIME].dt.floor("min")
    nearby[LON] += 5e-6
    origins = [dict(study="other", individual="animal", minute_clock=False)]
    findings, excluded = audit.check("other", "animal", nearby, origins)
    assert not findings
    assert not excluded.any()
    assert audit.warnings


def test_sparse_ordered_revisits_are_weak_evidence(tmp_path):
    original = fixes(200)
    original[TIME] += pd.Timedelta(seconds=17)
    original[SET_COL] = "test_individual"
    audit = LeakageAudit(benchmark(tmp_path, original))
    revisits = original.copy()
    revisits[LON] += 10
    revisits.loc[::8, LON] = original.loc[::8, LON]
    revisits[TIME] += pd.Timedelta(hours=3) + pd.to_timedelta(np.arange(200), unit="s")
    findings, excluded = audit.check("other", "animal", revisits, [])
    assert not findings
    assert not excluded.any()
    assert audit.warnings


def test_variable_clock_history_entirely_before_temporal_test_is_safe(tmp_path):
    original = fixes(80)
    original[TIME] += pd.Timedelta(seconds=17)
    audit = LeakageAudit(benchmark(tmp_path, original))
    history = original.iloc[:40].copy()
    history[TIME] += pd.Timedelta(hours=1) + pd.to_timedelta(np.arange(1, 41), unit="s")
    history.loc[history.index >= 30, LON] += 10
    findings, excluded = audit.check("external", "bird", history, [])
    assert not findings
    assert not excluded.any()


def test_chynoweth_f2_exclusion_keeps_f1(tmp_path):
    rows = pd.concat([fixes(5, name="F1"), fixes(5, name="F2")])
    source = Source(tmp_path / "Chynoweth_161b478c_raw_merged.csv")
    rows.to_csv(source.path, index=False)
    counts = Counter()
    tracks = list(read_tracks(source, False, counts, Counter()))
    assert [t.name for t in tracks] == ["F1"]
    assert counts["uncertain_identity"] == 5


def test_saved_output_verifies_declared_exclusions_were_applied(tmp_path):
    studies = benchmark(tmp_path)
    fixes(10, longitude=90, name="known-copy").to_csv(tmp_path / "source.csv", index=False)
    output = tmp_path / "unpublished"
    # Simulate an extension failing to apply its declared source exclusion.
    with pytest.raises(ValueError, match="Leakage audit failed"):
        prepare([Source(tmp_path / "source.csv")], studies, output,
                excluded_identities=[("source", "known-copy")])
    assert not output.exists()
