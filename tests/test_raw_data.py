from types import SimpleNamespace

import numpy as np
import pytest
import torch

from steppy.data import (
    HOUR_NS,
    EvaluationCases,
    TrainingBatches,
    _continuous_record,
    _future_index,
    _nearest_index,
    collate,
    raw_item,
)
from steppy.config import load_config, validate_config
from steppy.taxonomy import TaxonomyVocabulary, load_taxonomy_vocabulary


def source(count=520):
    return SimpleNamespace(
        study_id="fixture",
        meta_idx=0,
        row_count=count,
        point_ids=np.arange(count),
        timestamps_ns=np.arange(count, dtype=np.int64) * HOUR_NS,
        latitudes=np.zeros(count),
        longitudes=np.arange(count) * 0.001,
        burst_starts=np.zeros(count, dtype=np.int64),
        burst_ends=np.full(count, count, dtype=np.int64),
        individual_starts=np.zeros(count, dtype=np.int64),
        support=lambda h: 10000.0,
        taxonomy_nodes=lambda row: torch.tensor([row % 5 + 1, 0, 0, 0, 0, 0, 0]),
        time_features_for=lambda rows: torch.ones(len(rows), 4),
        evaluation_rows=lambda split, h: np.array([2, 518]),
    )


def test_nearest_time_ties_bounds_burst_and_displacement():
    assert _nearest_index(np.array([0, 2, 4]), 0, 3, 3) == 2
    assert _nearest_index(np.array([0, 2, 2, 4]), 0, 4, 3) == 3
    s = source(5)
    assert _continuous_record(s, 0, HOUR_NS, 10000) is None
    assert _continuous_record(s, 4, HOUR_NS, 10000) is None
    s.timestamps_ns[2] = s.timestamps_ns[1] + HOUR_NS // 2
    assert _continuous_record(s, 1, HOUR_NS, 10000) is not None
    assert _continuous_record(s, 1, HOUR_NS, 10000, 4) is None
    s.timestamps_ns[2] -= 1
    assert _continuous_record(s, 1, HOUR_NS, 10000) is None
    s.timestamps_ns[2] = s.timestamps_ns[1] + HOUR_NS * 3 // 2
    assert _continuous_record(s, 1, HOUR_NS, 10000) is not None
    s.timestamps_ns[2] += 1
    assert _continuous_record(s, 1, HOUR_NS, 10000) is None
    s = source(5)
    s.burst_ends[:2] = 2
    s.burst_starts[2:] = 2
    assert _future_index(s, 1, HOUR_NS) == -1
    assert _continuous_record(s, 2, HOUR_NS, 10000) is None
    s = source(5)
    s.longitudes[2] = s.longitudes[1]
    assert _continuous_record(s, 1, HOUR_NS, 10000) is None
    s = source(5)
    assert _continuous_record(s, 1, HOUR_NS, 1) is None
    s.longitudes[2] = np.nan
    assert _continuous_record(s, 1, HOUR_NS, 10000) is None


def test_raw_context_all_queries_targets_after_terminal_and_individual_boundary():
    s = source()
    records = [_continuous_record(s, row, HOUR_NS, 10000) for row in range(7, 519)]
    item = raw_item(s, records, HOUR_NS, 10000, 512)
    assert item["context_rows"].tolist() == list(range(7, 519))
    assert item["query_indices"].tolist() == list(range(512))
    assert item["target_rows"][-1] == 519
    assert torch.equal(item["taxon_node_ids"], s.taxonomy_nodes(7))
    terminal = raw_item(s, [records[-1]], HOUR_NS, 10000, 512)
    assert terminal["query_indices"].tolist() == [511]
    assert torch.equal(terminal["taxon_node_ids"], s.taxonomy_nodes(518))
    s.individual_starts[510:] = 510
    short = raw_item(s, [records[-1]], HOUR_NS, 10000, 512)
    assert len(short["calendar_features"]) == 9
    result = collate([item, short])
    assert result["query_mask"].sum() == 513
    assert result["observation_lengths"].tolist() == [512, 9]
    assert result["query_mask"][1, 1:].sum() == 0


@pytest.mark.parametrize("factor", [0, -1, float("nan"), float("inf")])
def test_invalid_training_timing_factor(factor):
    c = load_config("configs/models/raw-gaussian-fourier.yaml")
    c["data"]["target_time_tolerance_factor"] = factor
    with pytest.raises(ValueError):
        validate_config(c)


def test_strict_config_and_taxonomy_roundtrip():
    c = load_config("configs/models/raw-gaussian-fourier.yaml")
    taxonomy = load_taxonomy_vocabulary(c["data"]["taxonomy_csv"])
    assert taxonomy.num_nodes == 261
    assert (
        TaxonomyVocabulary.from_dict(taxonomy.to_dict()).node_to_id
        == taxonomy.node_to_id
    )
    c["model"]["initial_weights"] = "forbidden"
    with pytest.raises(ValueError):
        validate_config(c)
    del c["model"]["initial_weights"]
    del c["training"]["max_steps"]
    with pytest.raises(ValueError):
        validate_config(c)


def test_sampling_index_reproducibility_and_pinned_tolerance_independence():
    s = source()
    compiled = SimpleNamespace(
        manifest=SimpleNamespace(study_order=["fixture"]),
        study=lambda name, **kwargs: s,
    )
    c = load_config("configs/models/raw-gaussian-fourier.yaml")
    c["training"].update(batch_size=2)
    c["data"].update(context_length=20, horizon_min_hours=1, horizon_max_hours=2)
    training = TrainingBatches(compiled, c["data"], c["training"])
    a, b = training[5], training[5]
    assert (
        a["point_id_start"] == b["point_id_start"]
        and a["horizon_hours"] == b["horizon_hours"]
    )
    assert len(set(a["point_id_start"])) == 2
    torch.testing.assert_close(a["target_cells"], b["target_cells"], atol=0, rtol=0)
    pinned = EvaluationCases(compiled, "1h", "test_temporal", 20)
    before = pinned[0]
    c["data"]["target_time_tolerance_factor"] = 100
    after = EvaluationCases(compiled, "1h", "test_temporal", 20)[0]
    for key in ("target_cells", "query_indices", "calendar_features"):
        torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)


def test_support_anchor_and_log_interpolation():
    from steppy.compiled_data import CompiledStudy

    s = CompiledStudy()
    s.support_horizons = np.array([1.0, 4.0, 16.0])
    s.support_meters = np.array([10.0, 40.0, 80.0])
    assert s.support(4.0) == 40.0
    assert s.support(2.0) == pytest.approx(20.0)
    assert s.support(8.0) == pytest.approx((40 * 80) ** 0.5)


def test_preparation_reference_helpers_remain_self_contained():
    from reference.preparation.data import _continuous_predecessor as predecessor
    from reference.preparation.data import _continuous_record as record

    s = source(10)
    terminal = record(s, 6, HOUR_NS, 10000)
    assert predecessor(s, terminal, HOUR_NS, 10000).row_idx == 5
