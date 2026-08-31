import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import movebench.paths as movebench_paths
import pandas as pd
from movebench.geometry import LOCAL_GEOMETRY
from movebench.trajectories import SET_COL

from full_evaluate import (
    SCORE_FIELDS,
    VERSION,
    aggregate_model,
    atomic_csv,
    evaluation_output_dir,
    identity_sha256,
    model_output_dir,
    prepare_model,
    read_scores,
    resolve_model_timescale,
)
from scripts.build_validation_manifest import (
    select_rows,
    selection_sha256,
    study_rows,
)
from steppy.movebench_results import (
    BASELINES,
    BASELINE_SPECS,
    MAIN_RESULTS_MANIFEST,
    RESULTS_ROOT,
    SPLITS,
    read_baseline_study_scores,
    read_metric_scores,
    resolve_baseline_runs,
)
from steppy.training import write_json
from steppy.wandb_logging import log_full_evaluation_result


NATIVE_FIELDS = (
    "step_index",
    "point_id_start",
    "energy_score",
    "accuracy",
    "calibration",
)


def write_model_scores(path, study_id, scores):
    with atomic_csv(path, SCORE_FIELDS) as writer:
        for point_id, score in scores.items():
            writer.writerow(
                {
                    "study_id": study_id,
                    "point_id_start": point_id,
                    "energy_score_m": score,
                }
            )


def write_native_run(run_dir, method, study_id, split, scores, timescale="12h"):
    write_json(
        run_dir / "resolved_run.json",
        {
            "method": method,
            "timescale": timescale,
            "study_id": study_id,
            "geometry": LOCAL_GEOMETRY,
        },
    )
    final_dir = run_dir / "final_metrics" / split
    write_json(
        final_dir / "summary.json",
        {
            "split_key": split,
            "n_steps_scored": len(scores),
            "geometry": LOCAL_GEOMETRY,
        },
    )
    with atomic_csv(final_dir / "energy_by_step.csv.gz", NATIVE_FIELDS) as writer:
        for step_index, (point_id, score) in enumerate(scores.items()):
            writer.writerow(
                {
                    "step_index": step_index,
                    "point_id_start": point_id,
                    "energy_score": score,
                    "accuracy": "",
                    "calibration": "",
                }
            )


class FullEvaluateTest(unittest.TestCase):
    def test_unified_evaluation_requires_and_isolates_horizons(self):
        config = {
            "timescale": None,
            "timescales": ["1h", "12h", "1d", "7d"],
        }
        with self.assertRaisesRegex(ValueError, "--timescale is required"):
            resolve_model_timescale(config, None)
        self.assertEqual(resolve_model_timescale(config, "12h"), "12h")
        with self.assertRaisesRegex(ValueError, "not configured"):
            resolve_model_timescale(config, "30d")

        with tempfile.TemporaryDirectory() as directory:
            output_dir = evaluation_output_dir(directory, 42, config, "12h")
            self.assertEqual(
                output_dir,
                Path(directory).resolve()
                / "full_evaluation"
                / "12h"
                / "step_42",
            )
            self.assertEqual(
                model_output_dir(
                    {
                        "run_dir": directory,
                        "step": 42,
                        "timescale": "12h",
                        "unified": True,
                    }
                ),
                output_dir,
            )
            self.assertEqual(
                evaluation_output_dir(
                    directory, 42, {"timescale": "12h"}, "12h"
                ),
                Path(directory).resolve() / "full_evaluation" / "step_42",
            )

    def test_prepare_unified_model_uses_selected_horizon_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            checkpoint_path = run_dir / "checkpoints/step_42.pt"
            checkpoint_path.parent.mkdir(parents=True)
            checkpoint_path.touch()
            write_json(
                run_dir / "validation/step_42.json",
                {
                    "geometry": LOCAL_GEOMETRY,
                    "mean_loss": 2.0,
                    "timescales": {
                        "1h": {"mean_loss": 1.0},
                        "12h": {"mean_loss": 3.0},
                    },
                    "validation_manifest_sha256": "validation",
                },
            )
            checkpoint = {
                "step": 42,
                "config": {
                    "timescale": None,
                    "timescales": ["1h", "12h"],
                    "validation_splits": ["test_temporal"],
                    "studies": ["study"],
                },
            }
            with patch(
                "full_evaluate.load_checkpoint",
                return_value=(checkpoint_path, checkpoint),
            ):
                manifest = prepare_model(run_dir, 42, "12h")

            self.assertTrue(manifest["unified"])
            self.assertEqual(manifest["timescale"], "12h")
            self.assertEqual(manifest["mean_loss"], 3.0)
            self.assertTrue(
                (run_dir / "full_evaluation/12h/step_42/manifest.json").exists()
            )

    def test_final_model_and_baseline_results_are_logged_to_history(self):
        result = {
            "version": VERSION,
            "step": 42,
            "geometry": LOCAL_GEOMETRY,
            "checkpoint_sha256": "checkpoint",
            "validation_manifest_sha256": "validation",
            "mean_loss": 1.5,
            "timescale": "12h",
            "baseline_sources": {
                "baseline_nomove": {"method": "baseline_nomove"}
            },
            "splits": {
                "test_temporal": {
                    "common": {
                        "num_points": 10,
                        "num_studies": 2,
                        "cohort_sha256": "temporal-cohort",
                        "source_metrics_sha256": "temporal-sources",
                        "methods": {
                            "steppy": {
                                "normalized_study_macro_energy": 0.8
                            },
                            "baseline_nomove": {
                                "normalized_study_macro_energy": 1.0
                            },
                        },
                    }
                },
                "test_individual": {
                    "common": {
                        "num_points": 8,
                        "num_studies": 2,
                        "cohort_sha256": "individual-cohort",
                        "source_metrics_sha256": "individual-sources",
                        "methods": {
                            "steppy": {
                                "normalized_study_macro_energy": 0.9
                            },
                            "baseline_nomove": {
                                "normalized_study_macro_energy": 1.0
                            },
                        },
                    }
                },
            },
        }
        config = {
            "wandb_project": "project",
            "wandb_entity": "entity",
            "validation_wandb_id": "validation-run",
            "run_dir": "/runs/example",
            "validation_manifest": "manifest.json",
        }
        model_run = MagicMock()
        model_context = MagicMock()
        model_context.__enter__.return_value = model_run
        baseline_run = MagicMock()
        baseline_context = MagicMock()
        baseline_context.__enter__.return_value = baseline_run

        with tempfile.TemporaryDirectory() as directory, patch(
            "steppy.wandb_logging.wandb.init",
            side_effect=(model_context, baseline_context),
        ) as init:
            log_full_evaluation_result(
                config, result, Path(directory) / "wandb.lock"
            )

        model_call, baseline_call = init.call_args_list
        self.assertEqual(model_call.kwargs["resume"], "never")
        self.assertEqual(model_call.kwargs["job_type"], "final-evaluation")
        self.assertEqual(model_call.kwargs["config"]["method"], "steppy")
        self.assertEqual(
            model_call.kwargs["config"]["model_variant"], "specialist"
        )
        self.assertEqual(baseline_call.kwargs["resume"], "never")
        self.assertEqual(baseline_call.kwargs["job_type"], "final-baseline")
        self.assertEqual(
            baseline_call.kwargs["config"]["method"], "baseline_nomove"
        )
        self.assertEqual(
            baseline_call.kwargs["config"]["model_variant"], "baseline"
        )
        self.assertEqual(model_call.kwargs["group"], baseline_call.kwargs["group"])
        expected_group = hashlib.sha256(
            json.dumps(
                {
                    "version": VERSION,
                    "geometry": LOCAL_GEOMETRY,
                    "timescale": "12h",
                    "cohorts": model_call.kwargs["config"]["evaluation_cohorts"],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()[:16]
        self.assertEqual(model_call.kwargs["group"], expected_group)
        self.assertNotEqual(model_call.kwargs["id"], baseline_call.kwargs["id"])
        model_run.log.assert_called_once_with(
            {
                "final/test_temporal/normalized_energy": 0.8,
                "final/test_individual/normalized_energy": 0.9,
            }
        )
        baseline_run.log.assert_called_once_with(
            {
                "final/test_temporal/normalized_energy": 1.0,
                "final/test_individual/normalized_energy": 1.0,
            }
        )
        model_run.summary.update.assert_not_called()
        baseline_run.summary.update.assert_not_called()

    def test_current_baseline_sources(self):
        self.assertEqual(
            {key: spec["method"] for key, spec in BASELINE_SPECS.items()},
            {
                "baseline_nomove": "baseline_nomove",
                "baseline_constvel": "baseline_constvel",
                "baseline_randomwalk": "baseline_randomwalk",
                "issf_linear_alphaearth_only": "issf_linear",
                "issf_mlp_alphaearth_only": "issf_mlp",
                "deepssf_alphaearth_only": "deepssf",
                "moveformer_alphaearth_only": "moveformer",
            },
        )
        self.assertEqual(
            {spec["covariate_set"] for spec in BASELINE_SPECS.values()},
            {"alphaearth_only"},
        )
        self.assertEqual(
            {spec["manifest"] for spec in BASELINE_SPECS.values()},
            {MAIN_RESULTS_MANIFEST},
        )
        self.assertEqual(
            RESULTS_ROOT,
            movebench_paths.repo_root() / "results" / "bench",
        )

    def test_builder_selects_movement_steps_directly(self):
        study = MagicMock(trajectories_path=Path("trajectories.csv"))
        trajectories = pd.DataFrame(
            {SET_COL: ["train", "test_temporal"]}
        )
        steps = pd.DataFrame(
            {
                SET_COL: ["test_temporal"],
                "point_id_start": [1],
                "point_id_end": [2],
                "timestamp": [pd.Timestamp("2020-01-01")],
                "timestamp_end": [pd.Timestamp("2020-01-01 12:00:00")],
            }
        )
        support = MagicMock()
        method_scores = {baseline: {1: 1.0} for baseline in BASELINES}
        with (
            patch(
                "scripts.build_validation_manifest.read_baseline_study_scores",
                return_value=(method_scores, {1}, {}),
            ),
            patch("scripts.build_validation_manifest.Study", return_value=study),
            patch(
                "scripts.build_validation_manifest.load_trajectories_csv",
                return_value=trajectories,
            ),
            patch(
                "scripts.build_validation_manifest.fit_interval_step_support",
                return_value=support,
            ) as fit_support,
            patch(
                "scripts.build_validation_manifest.select_step_starts_with_support",
                return_value=steps,
            ) as select_steps,
        ):
            rows, _ = study_rows("study", "12h", "test_temporal", {})

        self.assertEqual(rows[0]["point_id_start"], 1)
        self.assertEqual(fit_support.call_args.kwargs["step_time_s"], 43_200)
        self.assertEqual(select_steps.call_args.kwargs["support"], support)

    def test_model_score_shard_is_deterministic_and_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.csv.gz"
            write_model_scores(path, "study", {7: 12.5})
            first = path.read_bytes()
            write_model_scores(path, "study", {7: 12.5})

            self.assertEqual(path.read_bytes(), first)
            self.assertEqual(read_scores(path, "study"), {7: 12.5})

    def test_identity_hash_ignores_input_order(self):
        rows = [("b", 2), ("a", 1)]
        self.assertEqual(identity_sha256(rows), identity_sha256(reversed(rows)))

    def test_native_metric_reader_requires_wgs84_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            write_native_run(
                run_dir,
                "baseline_nomove",
                "study",
                "test_temporal",
                {7: 12.5},
            )

            scores, provenance = read_metric_scores(
                run_dir,
                "test_temporal",
                method="baseline_nomove",
                timescale="12h",
                study_id="study",
            )

            self.assertEqual(scores, {7: 12.5})
            self.assertIn("energy_by_step_sha256", provenance)
            summary_path = run_dir / "final_metrics/test_temporal/summary.json"
            summary = json.loads(summary_path.read_text())
            summary["geometry"] = "legacy"
            write_json(summary_path, summary)
            with self.assertRaisesRegex(ValueError, "geometry mismatch"):
                read_metric_scores(
                    run_dir,
                    "test_temporal",
                    method="baseline_nomove",
                    timescale="12h",
                    study_id="study",
                )

    def test_shared_runs_resolve_to_each_study_score_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {
                "planned_runs": [
                    {
                        "method": "moveformer-full",
                        "covariate_set": "alphaearth_only",
                        "timescale": "12h",
                        "study_id": study_id,
                        "run_key": "shared",
                        "full_shared_training_run": True,
                    }
                    for study_id in ("a", "b")
                ]
            }
            write_json(root / "manifests/source.json", manifest)
            specs = {
                "moveformer_full_alphaearth_only": {
                    "method": "moveformer-full",
                    "covariate_set": "alphaearth_only",
                    "manifest": "source.json",
                    "shared_predictions": True,
                }
            }

            with (
                patch(
                    "steppy.movebench_results.BASELINE_SPECS",
                    specs,
                ),
                patch(
                    "steppy.movebench_results.BASELINES",
                    tuple(specs),
                ),
            ):
                run_dirs, _ = resolve_baseline_runs(root, ("12h",))

            key = "moveformer_full_alphaearth_only"
            self.assertEqual(
                run_dirs[key][("12h", "a")],
                root / "runs/shared/study_scores/a",
            )
            self.assertEqual(
                run_dirs[key][("12h", "b")],
                root / "runs/shared/study_scores/b",
            )

    def test_native_baseline_reader_intersects_all_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dirs = {baseline: {} for baseline in BASELINES}
            for index, (baseline, spec) in enumerate(BASELINE_SPECS.items()):
                run_dir = root / baseline
                scores = {1: float(index + 1), 2: float(index + 2)}
                if baseline == BASELINES[-1]:
                    scores.pop(2)
                write_native_run(
                    run_dir,
                    spec["method"],
                    "study",
                    "test_temporal",
                    scores,
                )
                run_dirs[baseline][("12h", "study")] = run_dir

            scores, common_ids, provenance = read_baseline_study_scores(
                run_dirs, "12h", "study", "test_temporal"
            )

            self.assertEqual(set(scores), set(BASELINES))
            self.assertEqual(common_ids, {1})
            self.assertEqual(set(provenance), set(BASELINES))

    def test_aggregate_is_macro_mean_of_native_common_cohort(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "run"
            output = run_dir / "full_evaluation/step_1"
            studies = ["large", "small"]
            manifest = {
                "version": VERSION,
                "run_dir": str(run_dir),
                "step": 1,
                "checkpoint_sha256": "checkpoint",
                "validation_manifest_sha256": "validation",
                "timescale": "12h",
                "geometry": LOCAL_GEOMETRY,
                "mean_loss": 3.0,
                "studies": studies,
            }
            write_json(run_dir / "config.json", {"wandb_project": None})
            model_values = {
                "small": {1: 2.0},
                "large": {1: 0.0, 2: 0.0, 3: 0.0},
            }
            baseline_runs = {baseline: {} for baseline in BASELINES}
            for split in SPLITS:
                for study_id, values in model_values.items():
                    write_model_scores(
                        output / split / f"{study_id}.csv.gz",
                        study_id,
                        values,
                    )
                    write_json(
                        output / split / f"{study_id}.json",
                        {
                            "version": VERSION,
                            "geometry": LOCAL_GEOMETRY,
                            "checkpoint_sha256": "checkpoint",
                            "num_points": len(values),
                        },
                    )
                    for baseline, spec in BASELINE_SPECS.items():
                        native_scores = {point_id: 1.0 for point_id in values}
                        if study_id == "small":
                            native_scores[99] = 1.0
                        native_run = root / "native" / baseline / study_id
                        write_native_run(
                            native_run,
                            spec["method"],
                            study_id,
                            split,
                            native_scores,
                        )
                        baseline_runs[baseline][("12h", study_id)] = native_run

            with (
                patch("full_evaluate.load_model_manifest", return_value=manifest),
                patch(
                    "full_evaluate.resolve_baseline_runs",
                    return_value=(baseline_runs, {"source": "native"}),
                ),
                patch("full_evaluate.log_full_evaluation_result"),
            ):
                result = aggregate_model(run_dir, 1)

            self.assertEqual(result["geometry"], LOCAL_GEOMETRY)
            self.assertNotIn("baseline_result_sha256", result)
            for split in SPLITS:
                split_result = result["splits"][split]
                self.assertEqual(split_result["full"]["num_points"], 4)
                self.assertEqual(split_result["common"]["num_points"], 4)
                self.assertEqual(split_result["common"]["num_studies"], 2)
                self.assertEqual(
                    split_result["common"]["methods"]["steppy"][
                        "normalized_study_macro_energy"
                    ],
                    1.0,
                )
                self.assertEqual(
                    split_result["common"]["methods"]["baseline_nomove"][
                        "normalized_study_macro_energy"
                    ],
                    1.0,
                )

    def test_validation_selection_is_deterministic(self):
        rows = [
            {"study_id": "study", "point_id_start": point_id}
            for point_id in range(10)
        ]

        first = select_rows(rows, 4, 7)
        second = select_rows(reversed(rows), 4, 7)

        self.assertEqual(first, second)
        self.assertEqual(selection_sha256(first), selection_sha256(second))

    def test_validation_selection_balances_studies(self):
        rows = [
            {"study_id": study_id, "point_id_start": point_id}
            for study_id, count in (("a", 10), ("b", 2), ("c", 10))
            for point_id in range(count)
        ]

        selected = select_rows(rows, 9, 7)
        counts = {
            study_id: sum(row["study_id"] == study_id for row in selected)
            for study_id in ("a", "b", "c")
        }

        self.assertEqual(counts, {"a": 4, "b": 2, "c": 3})


if __name__ == "__main__":
    unittest.main()
