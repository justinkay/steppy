import csv
import fcntl
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from movebench.bench.evaluation.energy import energy_score_grid
from movebench.geometry import centered_grid_coordinates_m

import full_evaluate
import validate
from full_evaluate import check_case_set, expected_shard, read_shard
from steppy.artifacts import identity_hash, replace_link, sha256, write_json
from steppy.config import load_config
from steppy.evaluation import load_validation_manifest, study_macro
from steppy.metrics import grid_energy_scores
from steppy.wandb_logging import log_evaluation
import steppy.validation as lifecycle


def result_for(path, step, score, config):
    return {
        "step": step,
        "complete": True,
        "model_weights": "ema",
        "precision": "cuda-bfloat16-autocast",
        "checkpoint_sha256": sha256(path),
        "validation_manifest_sha256": sha256(config["data"]["validation_manifest"]),
        "evaluation_dataset_sha256": sha256(
            Path(config["data"]["evaluation_dataset"]) / "manifest.json"
        ),
        "mean_normalized_study_macro_energy": score,
        "groups": {
            horizon: {
                split: {"normalized_study_macro_energy": score}
                for split in config["evaluation"]["splits"]
            }
            for horizon in config["evaluation"]["horizons"]
        },
    }


def run_files(tmp_path):
    c = load_config("configs/models/raw-gaussian-fourier.yaml")
    c["training"].update(max_steps=6, validation_interval=2)
    c["data"]["validation_manifest"] = str(tmp_path / "validation-manifest.json")
    Path(c["data"]["validation_manifest"]).write_text("{}")
    c["data"]["evaluation_dataset"] = str(tmp_path / "dataset")
    Path(c["data"]["evaluation_dataset"]).mkdir()
    (Path(c["data"]["evaluation_dataset"]) / "manifest.json").write_text("{}")
    (tmp_path / "checkpoints").mkdir()
    for step in (2, 4, 6):
        (tmp_path / f"checkpoints/step_{step}.pt").write_bytes(
            f"checkpoint {step}".encode()
        )
    replace_link(tmp_path / "checkpoints/step_6.pt", tmp_path / "checkpoints/last.pt")
    return c


@pytest.mark.parametrize("steps", [(2, 4), (4, 2)])
def test_validation_logs_one_history_and_keeps_diagnostics_separate(
    tmp_path, monkeypatch, steps
):
    from steppy.artifacts import CHECKPOINT_FORMAT

    config = run_files(tmp_path)
    section = {
        "samples": [{"study_id": "a", "point_id_start": 1}],
        "studies": {"a": {"baseline_nomove_mean_energy_m": 2.0}},
    }
    manifest = {
        "geometry": "fixture",
        "timescales": {
            h: {s: section for s in config["evaluation"]["splits"]}
            for h in config["evaluation"]["horizons"]
        },
    }
    compiled = SimpleNamespace(manifest=SimpleNamespace(
        manifest_sha256=sha256(Path(config["data"]["evaluation_dataset"]) / "manifest.json")
    ))
    monkeypatch.setattr(validate, "load_evaluation_model", lambda checkpoint, *a, **k: (
        None, None, {
            "config": config, "format": CHECKPOINT_FORMAT,
            "step": int(checkpoint.stem.removeprefix("step_")),
            "logging_ids": {"validation": "validation-run"}, "provenance": {},
        }
    ))
    monkeypatch.setattr(validate, "load_validation_manifest", lambda path: manifest)
    monkeypatch.setattr(validate, "CompiledDataset", lambda *args: compiled)
    monkeypatch.setattr(validate, "EvaluationCases", lambda *a, **k: k["samples"])
    monkeypatch.setattr(validate, "score_dataset", lambda model, samples, *a, **k: [
        {**sample, "nll": 1.0, "energy_score_m": 1.0} for sample in samples
    ])
    histories, finished = {}, []

    def start(config, kind, run_id, directory, *, extra):
        assert kind == "validation"
        if extra["complete"]:
            with (directory / "validation/selection.lock").open("a") as handle:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        history = histories.setdefault(run_id, [])
        return SimpleNamespace(log=history.append, finish=lambda: finished.append(run_id))

    monkeypatch.setattr(validate, "start_logging", start)
    for step in steps:
        validate.validate(tmp_path / f"checkpoints/step_{step}.pt", device=torch.device("cuda"))
    history = histories["validation-run"]
    assert [row["completed_updates"] for row in history] == list(steps)
    assert all(row["mean_normalized_study_macro_energy"] == 0.5 for row in history)
    checkpoint = tmp_path / "checkpoints/step_2.pt"
    validate.validate(checkpoint, device=torch.device("cuda"))
    assert len(history) == 2
    validate.validate(checkpoint, device=torch.device("cpu"), sample_limit=1)
    assert set(histories) == {"validation-run", "validation-run-s2-sample1"}
    assert finished == ["validation-run", "validation-run", "validation-run-s2-sample1"]


def test_validation_metrics_preserve_old_names_and_averaging():
    temporal = study_macro(
        [
            {"study_id": "a", "point_id_start": 1, "nll": 2.0, "energy_score_m": 4.0},
            {"study_id": "a", "point_id_start": 2, "nll": 2.0, "energy_score_m": 4.0},
            {"study_id": "a", "point_id_start": 3, "nll": 2.0, "energy_score_m": 4.0},
            {"study_id": "b", "point_id_start": 1, "nll": 10.0, "energy_score_m": 20.0},
        ],
        {"a": {"baseline_nomove_mean_energy_m": 8.0}, "b": {"baseline_nomove_mean_energy_m": 10.0}},
    )
    individual = study_macro(
        [{"study_id": "c", "point_id_start": 1, "nll": 8.0, "energy_score_m": 12.0}],
        {"c": {"baseline_nomove_mean_energy_m": 4.0}},
    )
    result = {
        "step": 40000,
        "groups": {
            "12h": {"test_temporal": temporal, "test_individual": individual},
            "1d": {"test_temporal": individual, "test_individual": individual},
        },
        "mean_normalized_study_macro_energy": 2.5625,
    }
    values = {}
    log_evaluation(SimpleNamespace(log=values.update), result)
    assert values["completed_updates"] == values["checkpoint_step"] == 40000
    assert values["12h/test_temporal/normalized_study_macro_energy"] == 1.25
    expected = {
        "12h/test_temporal_loss": 4.0,
        "12h/test_temporal_study_macro_loss": 6.0,
        "12h/test_temporal_energy_score_m": 8.0,
        "12h/test_temporal_normalized_study_macro_energy": 1.25,
        "12h/test_individual_loss": 8.0,
        "12h/mean_loss": 6.0,
        "12h/mean_study_macro_loss": 7.0,
        "12h/mean_energy_score_m": 10.0,
        "12h/mean_normalized_study_macro_energy": 2.125,
        "1d/mean_loss": 8.0,
        "1d/mean_study_macro_loss": 8.0,
        "1d/mean_energy_score_m": 12.0,
        "1d/mean_normalized_study_macro_energy": 3.0,
        "mean_loss": 7.0,
        "mean_study_macro_loss": 7.5,
        "mean_normalized_study_macro_energy": 2.5625,
    }
    for name, value in expected.items():
        assert values[f"validation/{name}"] == value
    result.pop("mean_normalized_study_macro_energy")
    values = {}
    log_evaluation(SimpleNamespace(log=values.update), result)
    assert not any(name.startswith("validation/") for name in values)


def test_validation_selection_out_of_order_ties_and_retention(tmp_path):
    c = run_files(tmp_path)
    for step, score in ((6, 0.5), (4, 0.4)):
        path = tmp_path / f"checkpoints/step_{step}.pt"
        lifecycle.commit_result(tmp_path, path, result_for(path, step, score, c), c)
    assert (tmp_path / "checkpoints/step_2.pt").exists()
    with pytest.raises(RuntimeError, match="missing/failed steps: \\[2\\]"):
        lifecycle.select_best(tmp_path, c, final=True)
    path = tmp_path / "checkpoints/step_2.pt"
    r = result_for(path, 2, 0.4, c)
    lifecycle.commit_result(tmp_path, path, r, c)
    selection = lifecycle.select_best(tmp_path, c, final=True)
    assert selection["step"] == 2 and selection["final"]
    assert (tmp_path / "checkpoints/best.pt").samefile(path)
    assert not (tmp_path / "checkpoints/step_4.pt").exists()
    assert (tmp_path / "checkpoints/step_6.pt").exists()  # last checkpoint retained
    lifecycle.commit_result(tmp_path, path, r, c)  # no second selection opportunity
    bad = dict(r, mean_normalized_study_macro_energy=0.1)
    with pytest.raises(ValueError, match="cannot be overwritten"):
        lifecycle.commit_result(tmp_path, path, bad, c)


def test_selection_uses_temporal_horizon_mean_and_earlier_ties(tmp_path):
    config = run_files(tmp_path)
    scores = {
        2: ([0.0, 1.0, 1.0, 1.0], 0.125),
        4: ([0.5, 0.25, 0.5, 0.25], 0.875),
        6: ([0.25, 0.25, 0.5, 0.5], 1.0),
    }
    results = []
    for step in (6, 2, 4):
        temporal, individual = scores[step]
        overall = (sum(temporal) / len(temporal) + individual) / 2
        path = tmp_path / f"checkpoints/step_{step}.pt"
        result = result_for(path, step, overall, config)
        for horizon, score in zip(config["evaluation"]["horizons"], temporal):
            result["groups"][horizon]["test_temporal"]["normalized_study_macro_energy"] = score
            result["groups"][horizon]["test_individual"]["normalized_study_macro_energy"] = individual
        results.append(result)
        lifecycle.commit_result(tmp_path, path, result, config)
    assert min(results, key=lambda r: r["mean_normalized_study_macro_energy"])["step"] == 2
    selection = lifecycle.select_best(tmp_path, config, final=True)
    assert selection["step"] == 4
    assert selection["selection_split"] == "test_temporal"
    assert selection["selection_score"] == 0.375
    assert selection["mean_normalized_study_macro_energy"] == 0.625
    assert (tmp_path / "checkpoints/best.pt").samefile(tmp_path / "checkpoints/step_4.pt")


def test_inline_wait_failure_retry_and_async_use_identical_validator(
    tmp_path, monkeypatch
):
    c = run_files(tmp_path)
    path = tmp_path / "checkpoints/step_2.pt"
    commands = []

    def failed(command, check):
        commands.append(command)
        return SimpleNamespace(returncode=9)

    monkeypatch.setattr(lifecycle.subprocess, "run", failed)
    assert lifecycle.dispatch_validation(tmp_path, path, c) == "failed"
    assert path.exists()
    status = json.loads(lifecycle.status_path(tmp_path, 2).read_text())
    assert status["attempts"] == 1

    def succeeded(command, check):
        commands.append(command)
        lifecycle.commit_result(tmp_path, path, result_for(path, 2, 0.7, c), c)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(lifecycle.subprocess, "run", succeeded)
    assert lifecycle.dispatch_validation(tmp_path, path, c) == "succeeded"
    assert json.loads(lifecycle.status_path(tmp_path, 2).read_text())["attempts"] == 2
    assert (
        lifecycle.dispatch_validation(tmp_path, path, c) == "succeeded"
        and len(commands) == 2
    )
    c["training"]["validation_mode"] = "async_slurm"
    submitted = []
    monkeypatch.setattr(
        lifecycle,
        "submit",
        lambda command, *args, **kwargs: submitted.append(command) or "123",
    )
    pending = tmp_path / "checkpoints/step_4.pt"
    assert lifecycle.dispatch_validation(tmp_path, pending, c) == "submitted"
    assert commands[0][:3] == submitted[0][:3] and commands[0][4:] == submitted[0][4:]
    monkeypatch.setattr(lifecycle, "job_active", lambda job: True)
    assert (
        lifecycle.dispatch_validation(tmp_path, pending, c) == "submitted"
        and len(submitted) == 1
    )
    monkeypatch.setattr(lifecycle, "job_active", lambda job: False)
    assert (
        lifecycle.dispatch_validation(tmp_path, pending, c) == "submitted"
        and len(submitted) == 2
    )
    assert pending.exists()


def test_submission_failure_retains_checkpoint(tmp_path, monkeypatch):
    c = run_files(tmp_path)
    c["training"]["validation_mode"] = "async_slurm"

    def failure(*args, **kwargs):
        raise OSError("scheduler unavailable")

    monkeypatch.setattr(lifecycle, "submit", failure)
    path = tmp_path / "checkpoints/step_2.pt"
    assert lifecycle.dispatch_validation(tmp_path, path, c) == "failed"
    assert path.exists()
    with pytest.raises(RuntimeError):
        lifecycle.select_best(tmp_path, c, final=True)


def test_energy_matches_movebench_continuous_off_grid_targets():
    generator = torch.Generator().manual_seed(3)
    p = torch.rand(2, 101, 101, generator=generator, dtype=torch.float64)
    p /= p.sum((-2, -1), keepdim=True)
    targets = torch.tensor([[16.34, -9.87], [173.1, 44.8]], dtype=torch.float64)
    pixels = torch.tensor([17.4, 103.8], dtype=torch.float64)
    actual = grid_energy_scores(p, targets, pixels)
    expected = []
    for i in range(2):
        x, y = centered_grid_coordinates_m((101, 101), float(pixels[i]))
        expected.append(
            energy_score_grid(
                {"probs_hw": p[i], "x_coords_m": x, "y_coords_m": y}, targets[i]
            )
        )
    torch.testing.assert_close(
        actual, torch.tensor(expected, dtype=torch.float64), atol=1e-8, rtol=1e-8
    )


def test_fixed_v5_and_study_macro_definition(tmp_path):
    from movebench.geometry import LOCAL_GEOMETRY

    samples = [{"study_id": "a", "point_id_start": i} for i in range(5000)]
    section = {
        "samples": samples,
        "selection_sha256": identity_hash([("a", i) for i in range(5000)]),
        "eligible_study_count": 1,
        "eligible_count": 6000,
        "studies": {
            "a": {
                "sample_count": 5000,
                "eligible_count": 6000,
                "baseline_nomove_mean_energy_m": 2.0,
            }
        },
    }
    manifest = {
        "version": 5,
        "geometry": LOCAL_GEOMETRY,
        "num_samples_per_split": 5000,
        "splits": ["test_temporal", "test_individual"],
        "timescales": {
            h: {s: section for s in ("test_temporal", "test_individual")}
            for h in ("1h", "12h", "1d", "7d")
        },
    }
    path = tmp_path / "v5.json"
    write_json(path, manifest)
    m = load_validation_manifest(path)
    assert (
        sum(
            len(s["samples"])
            for splits in m["timescales"].values()
            for s in splits.values()
        )
        == 40000
    )
    rows = [
        {"study_id": "a", "point_id_start": i, "nll": 1.0, "energy_score_m": 2.0}
        for i in range(3)
    ]
    rows.append(
        {"study_id": "b", "point_id_start": 0, "nll": 3.0, "energy_score_m": 20.0}
    )
    result = study_macro(
        rows,
        {
            "a": {"baseline_nomove_mean_energy_m": 4},
            "b": {"baseline_nomove_mean_energy_m": 10},
        },
    )
    assert result["normalized_study_macro_energy"] == 1.25
    with pytest.raises(ValueError, match="duplicate"):
        study_macro(rows + [rows[0]], {})


def write_shard(tmp_path, rows, expected):
    scores = tmp_path / "scores.csv.gz"
    meta = tmp_path / "scores.json"
    with gzip.open(scores, "wt", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["study_id", "point_id_start", "nll", "energy_score_m"]
        )
        writer.writeheader()
        writer.writerows(rows)
    write_json(meta, {**expected, "scores_sha256": sha256(scores)})
    return scores, meta


def test_zero_case_shards_stale_hashes_and_exact_case_coverage(tmp_path):
    expected = {
        "count": 0,
        "identity_sha256": identity_hash([]),
        "weights_sha256": "pinned",
        "complete": True,
    }
    paths = write_shard(tmp_path, [], expected)
    assert read_shard(*paths, expected) == []
    with pytest.raises(ValueError, match="stale"):
        read_shard(*paths, {**expected, "weights_sha256": "changed"})
    rows = [{"study_id": "a", "point_id_start": 1, "nll": 1.0, "energy_score_m": 2.0}]
    expected.update(count=1, identity_sha256=identity_hash([("a", 1)]))
    check_case_set(rows, expected)
    for invalid in ([], rows * 2, [{**rows[0], "point_id_start": 2}]):
        with pytest.raises(ValueError):
            check_case_set(invalid, expected)
    paths = write_shard(tmp_path, rows, expected)
    assert read_shard(*paths, expected) == rows
    paths[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        read_shard(*paths, expected)


def test_aggregate_refuses_missing_shards(tmp_path, monkeypatch):
    m = {"horizons": ["1h"], "splits": ["test_temporal"], "study_order": ["a"]}
    monkeypatch.setattr(full_evaluate, "read_manifest", lambda path: (m, {}))
    with pytest.raises(RuntimeError, match="missing required shard"):
        full_evaluate.aggregate(tmp_path / "manifest.json", "1h", log=False)


def test_prepare_pins_selected_ema_separately_from_last_and_hashes(
    tmp_path, monkeypatch
):
    from steppy.artifacts import CHECKPOINT_FORMAT, WEIGHTS_FORMAT

    c = load_config("configs/models/raw-gaussian-fourier.yaml")
    c["training"].update(max_steps=6, validation_interval=2)
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    dataset_manifest = {
        "version": 2,
        "kind": "evaluation",
        "compiler_config": {},
        "study_order": ["a"],
        "studies": {
            "a": {
                "manifest": "study.json",
                "manifest_sha256": "studyhash",
                "row_count": 0,
            }
        },
    }
    write_json(dataset / "manifest.json", dataset_manifest)
    c["data"]["evaluation_dataset"] = str(dataset)
    ds_hash = sha256(dataset / "manifest.json")
    norm = tmp_path / "normalizers.json"
    c["evaluation"]["full_normalizers"] = str(norm)
    groups = {
        h: {
            s: {
                "a": {
                    "count": 0,
                    "identity_sha256": identity_hash([]),
                    "baseline_nomove_mean_energy_m": None,
                }
            }
            for s in c["evaluation"]["splits"]
        }
        for h in c["evaluation"]["horizons"]
    }
    write_json(
        norm,
        {
            "format": "steppy.full-normalizers.v1",
            "evaluation_dataset_sha256": ds_hash,
            "geometry": "geometry",
            "target_time_tolerance_factor": 2.0,
            "groups": groups,
        },
    )
    monkeypatch.setattr(
        full_evaluate,
        "reference_manifest",
        lambda: {
            "groups": {
                h: {s: {"count": 0, "studies": 0} for s in c["evaluation"]["splits"]}
                for h in c["evaluation"]["horizons"]
            }
        },
    )
    base = {
        "format": CHECKPOINT_FORMAT,
        "config": c,
        "taxonomy": {},
        "identities": {"evaluation_dataset": ds_hash, "geometry": "geometry"},
        "provenance": {},
        "run_identity": "run",
        "ema": {"weight": torch.tensor([2.0])},
    }
    torch.save({**base, "step": 2}, run / "checkpoints/best.pt")
    torch.save(
        {**base, "step": 6, "ema": {"weight": torch.tensor([9.0])}},
        run / "checkpoints/last.pt",
    )
    monkeypatch.setattr(
        full_evaluate,
        "load_resume",
        lambda path: (torch.load(path, weights_only=False), None),
    )
    selection = {
        "step": 2,
        "checkpoint_sha256": sha256(run / "checkpoints/best.pt"),
        "selection_split": "test_temporal",
        "selection_score": 0.4,
        "final": True,
    }
    monkeypatch.setattr(full_evaluate, "select_best", lambda *a, **k: selection)
    manifest_path = full_evaluate.prepare(run)
    manifest, normalizers = full_evaluate.read_manifest(manifest_path)
    pinned = torch.load(manifest["weights"], weights_only=False)
    assert (
        pinned["format"] == WEIGHTS_FORMAT
        and pinned["step"] == 2
        and pinned["model"]["weight"].item() == 2
    )
    assert manifest["source_checkpoint_sha256"] == selection["checkpoint_sha256"]
    assert manifest["selection"] == pinned["selection"] == selection
    assert manifest["weights_sha256"] != manifest["source_checkpoint_sha256"]
    torch.save({**base, "step": 6}, run / "checkpoints/best.pt")
    assert (
        torch.load(manifest["weights"], weights_only=False)["model"]["weight"].item()
        == 2
    )
    assert manifest["weights_sha256"] == sha256(manifest["weights"])
    torch.save({**base, "step": 4}, run / "checkpoints/last.pt")
    with pytest.raises(RuntimeError, match="update budget"):
        full_evaluate.prepare(run, output_dir=tmp_path / "incomplete")


def test_acceptance_gates_cannot_trade_off_groups_or_use_reference_import(
    tmp_path, monkeypatch
):
    from steppy.artifacts import reference_manifest

    reference = reference_manifest()
    config = load_config("configs/models/raw-gaussian-fourier.yaml")
    weights = tmp_path / "weights.pt"
    torch.save({"config": config}, weights)
    path = tmp_path / "manifest.json"
    path.write_text("{}")
    manifest = {
        "horizons": config["evaluation"]["horizons"],
        "splits": config["evaluation"]["splits"],
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "source_checkpoint_sha256": "source",
        "provenance": {"kind": "native-run"},
        "selection": {"final": True},
    }
    monkeypatch.setattr(full_evaluate, "read_manifest", lambda path: (manifest, {}))
    historical = json.loads(
        (
            full_evaluate.ROOT / "reference_results/historical-study-metrics.json"
        ).read_text()
    )
    for horizon, splits in reference["groups"].items():
        groups = {
            split: {
                "count": entry["count"],
                "studies": historical["groups"][horizon][split],
                "normalized_study_macro_energy": entry["score"],
            }
            for split, entry in splits.items()
        }
        write_json(
            tmp_path / f"aggregate-{horizon}.json",
            {
                "complete": True,
                "manifest_sha256": sha256(path),
                "weights_sha256": manifest["weights_sha256"],
                "groups": {horizon: groups},
            },
        )
    assessed = full_evaluate.assess(path)
    assert assessed["passed"]
    assert all(
        m["normalized_energy_change"] == 0
        for groups in assessed["groups"].values()
        for group in groups.values()
        for m in group["studies"].values()
    )
    manifest["provenance"]["kind"] = "reference-import"
    assert not full_evaluate.assess(path)["passed"]
    manifest["provenance"]["kind"] = "native-run"
    group = tmp_path / "aggregate-1h.json"
    payload = json.loads(group.read_text())
    payload["groups"]["1h"]["test_temporal"]["normalized_study_macro_energy"] *= 1.021
    write_json(group, payload)
    result = full_evaluate.assess(path)
    assert not result["passed"] and not result["gates"]["1h/test_temporal"]


def test_concurrent_validation_completions_keep_best(tmp_path):
    import multiprocessing

    config = run_files(tmp_path)
    processes = []
    for step, score in ((6, 0.6), (2, 0.7), (4, 0.5)):
        path = tmp_path / f"checkpoints/step_{step}.pt"
        process = multiprocessing.get_context("fork").Process(
            target=lifecycle.commit_result,
            args=(tmp_path, path, result_for(path, step, score, config), config),
        )
        process.start()
        processes.append(process)
    for process in processes:
        process.join(timeout=20)
        assert process.exitcode == 0
    assert lifecycle.select_best(tmp_path, config, final=True)["step"] == 4


def test_real_zero_case_scoring_writes_reusable_complete_shards(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    path.write_text("{}")
    manifest = {
        "horizons": ["1h"],
        "study_order": ["empty"],
        "splits": ["test_temporal", "test_individual"],
        "source_checkpoint_sha256": "source",
        "weights_sha256": "weights",
        "evaluation_dataset_sha256": "dataset",
        "study_manifests": {"empty": "study"},
        "geometry": "geometry",
    }
    normalizers = {
        "groups": {
            "1h": {
                split: {"empty": {"count": 0, "identity_sha256": identity_hash([])}}
                for split in manifest["splits"]
            }
        }
    }
    monkeypatch.setattr(
        full_evaluate, "read_manifest", lambda path: (manifest, normalizers)
    )
    full_evaluate.score(path, "1h", "empty", device=torch.device("cpu"))
    for split in manifest["splits"]:
        files = full_evaluate.shard_paths(path, "1h", "empty", split)
        assert (
            full_evaluate.read_shard(
                *files,
                full_evaluate.expected_shard(
                    path, manifest, normalizers, "1h", "empty", split
                ),
            )
            == []
        )
    full_evaluate.score(path, "1h", "empty", device=torch.device("cpu"))
