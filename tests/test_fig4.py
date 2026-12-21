import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("pyarrow")

from visualizations.fig4.plot_fig4 import baseline_group, summarize


def baseline():
    return pd.DataFrame([
        dict(timescale="1h", split="test_temporal", study_id=name, point_id_start=point,
             requested_context_steps=8, context_steps=length, energy_m=energy,
             denominator_m=denominator)
        for name, point, length, energy, denominator in [("b", 2, 3, 6., 3.), ("a", 1, 8, 2., 2.)]
    ])


def select(frame):
    return baseline_group(frame, "1h", "test_temporal", 8,
                          [{"study_id": "a", "point_id_start": 1}, {"study_id": "b", "point_id_start": 2}],
                          {"a": {"baseline_nomove_mean_energy_m": 2.}, "b": {"baseline_nomove_mean_energy_m": 3.}})


def test_baseline_follows_manifest_order():
    result = select(baseline())
    assert result.study_id.tolist() == ["a", "b"]
    assert result.energy_m.tolist() == [2., 6.]


@pytest.mark.parametrize("change", ["missing", "duplicate", "denominator", "length", "fractional_length", "nonfinite"])
def test_baseline_rejects_mismatched_inputs(change):
    frame = baseline()
    if change == "missing":
        frame = frame.iloc[:1]
    elif change == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif change == "denominator":
        frame.loc[0, "denominator_m"] = 4.
    elif change == "length":
        frame.loc[0, "context_steps"] = 9
    elif change == "fractional_length":
        frame["context_steps"] = frame.context_steps.astype(float)
        frame.loc[0, "context_steps"] = 1.5
    else:
        frame.loc[0, "energy_m"] = np.nan
    with pytest.raises(ValueError):
        select(frame)


def test_summary_weights_studies_and_groups_equally():
    rows = []
    for method in ("steppy", "moveformer_full"):
        for horizon, split, study, count, value in [
            ("1h", "test_temporal", "a", 100, 1.),
            ("1h", "test_temporal", "b", 1, 3.),
            ("1h", "test_individual", "a", 2, 8.),
            ("7d", "test_temporal", "b", 3, 2.),
        ]:
            rows.extend(dict(method=method, timescale=horizon, split=split, study_id=study,
                             requested_context_steps=1, energy_m=value * 2, denominator_m=2.)
                        for _ in range(count))
    result = summarize(pd.DataFrame(rows))
    assert result.score.tolist() == [4., 4.]
    assert result.score_lower.notna().all() and result.score_upper.notna().all()
    # The same whole-study draws pair both methods, including missing groups.
    assert result.score_lower.nunique() == result.score_upper.nunique() == 1
