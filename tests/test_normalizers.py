import gzip

import pytest
from movebench.geometry import LOCAL_GEOMETRY

from scripts.export_normalizers import read_metric_scores
from steppy.artifacts import sha256, write_json


def test_no_move_reader_checks_identity_coverage_and_provenance(tmp_path):
    resolved = tmp_path / "resolved_run.json"
    metrics = tmp_path / "final_metrics/test_temporal"
    metrics.mkdir(parents=True)
    summary = metrics / "summary.json"
    scores = metrics / "energy_by_step.csv.gz"
    identity = {"method": "baseline_nomove", "timescale": "1h", "study_id": "a"}
    write_json(resolved, {**identity, "geometry": LOCAL_GEOMETRY})
    record = {"geometry": LOCAL_GEOMETRY, "split_key": "test_temporal", "n_steps_scored": 2}
    write_json(summary, record)
    with gzip.open(scores, "wt") as handle:
        handle.write("point_id_start,energy_score\n1,2.5\n3,4.5\n")
    actual, provenance = read_metric_scores(tmp_path, "test_temporal", **identity)
    assert actual == {1: 2.5, 3: 4.5}
    assert provenance == {
        "run_dir": str(tmp_path),
        "resolved_run_sha256": sha256(resolved),
        "summary_sha256": sha256(summary),
        "energy_by_step_sha256": sha256(scores),
    }
    with pytest.raises(ValueError, match="identity mismatch"):
        read_metric_scores(tmp_path, "test_temporal", **{**identity, "study_id": "b"})
    write_json(summary, {**record, "n_steps_scored": 3})
    with pytest.raises(ValueError, match="row-count mismatch"):
        read_metric_scores(tmp_path, "test_temporal", **identity)
    write_json(summary, record)
    with gzip.open(scores, "wt") as handle:
        handle.write("point_id_start,energy_score\n1,2.5\n1,4.5\n")
    with pytest.raises(ValueError, match="invalid MoveBench metric row"):
        read_metric_scores(tmp_path, "test_temporal", **identity)
