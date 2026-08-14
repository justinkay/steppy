import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from full_evaluate import (
    BASELINES,
    SPLITS,
    aggregate_baselines,
    aggregate_model,
    identity_sha256,
    read_scores,
    write_scores,
)
from scripts.build_validation_manifest import (
    grid_mean_energy_scores,
    load_run_dirs,
)
from step_lvm.training import write_json


class FullEvaluateTest(unittest.TestCase):
    def test_score_shard_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.csv.gz"
            write_scores(
                path,
                [
                    {
                        "study_id": "study",
                        "point_id_start": 7,
                        "energy_score_m": 12.5,
                    }
                ],
            )

            self.assertEqual(read_scores(path, "study"), {7: 12.5})

    def test_score_shard_is_byte_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.csv.gz"
            rows = [
                {
                    "study_id": "study",
                    "point_id_start": 7,
                    "energy_score_m": 12.5,
                }
            ]
            write_scores(path, rows)
            first = path.read_bytes()
            write_scores(path, rows)
            self.assertEqual(path.read_bytes(), first)

    def test_identity_hash_ignores_input_order(self):
        rows = [("b", 2), ("a", 1)]
        self.assertEqual(identity_sha256(rows), identity_sha256(reversed(rows)))

    def test_grid_mean_energy_score_is_distance_from_expected_endpoint(self):
        probs = torch.zeros((2, 3, 3), dtype=torch.float64)
        probs[0, 1, 0] = 0.5
        probs[0, 1, 2] = 0.5
        probs[1, 0, 1] = 1.0
        truth = torch.tensor([[3.0, 4.0], [0.0, 4.0]], dtype=torch.float64)

        actual = grid_mean_energy_scores(probs, truth, 10.0)

        torch.testing.assert_close(
            actual, torch.tensor([5.0, 6.0], dtype=torch.float64)
        )

    def test_shared_baseline_predictions_use_study_score_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {
                "planned_runs": [
                    {
                        "method": "moveformer-full",
                        "covariate_set": "alphaearth_only",
                        "timescale": "12h",
                        "study_id": study_id,
                        "run_key": run_key,
                        "full_shared_training_run": study_id == "a",
                    }
                    for study_id, run_key in (("a", "shared"), ("b", "unused"))
                ]
            }
            write_json(root / "manifests/source.json", manifest)
            prediction = (
                root
                / "runs/shared/study_scores/a/predictions/test_temporal.pt"
            )
            prediction.parent.mkdir(parents=True)
            prediction.write_bytes(b"a")
            baselines = {
                "moveformer_full_alphaearth_only": {
                    "method": "moveformer-full",
                    "covariate_set": "alphaearth_only",
                    "manifest": "source.json",
                    "shared_predictions": True,
                }
            }

            with patch(
                "scripts.build_validation_manifest.BASELINES", baselines
            ):
                run_dirs, first = load_run_dirs(root, ("12h",))
                second_prediction = (
                    root
                    / "runs/shared/study_scores/b/predictions/test_temporal.pt"
                )
                second_prediction.parent.mkdir(parents=True)
                second_prediction.write_bytes(b"b")
                _, second = load_run_dirs(root, ("12h",))

            key = "moveformer_full_alphaearth_only"
            self.assertEqual(
                run_dirs[key][("12h", "b")],
                root / "runs/shared/study_scores/b",
            )
            self.assertNotEqual(
                first[key]["source_predictions_sha256"],
                second[key]["source_predictions_sha256"],
            )

    def test_baseline_aggregate_finalizes_common_cohort(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "baselines"
            staging = root / "12h/.source.staging"
            source = {"baselines": {method: {} for method in BASELINES}}
            for split in SPLITS:
                write_json(
                    staging / "status" / split / "study.json",
                    {
                        "source_sha256": "source",
                        "eligible_points": 1,
                        "rejected_nonfinite_points": 0,
                        "num_points": 1,
                    },
                )
                for method in BASELINES:
                    write_scores(
                        staging / split / method / "study.csv.gz",
                        [
                            {
                                "study_id": "study",
                                "point_id_start": 1,
                                "energy_score_m": 2.0,
                            }
                        ],
                    )

            with (
                patch("full_evaluate.BASELINE_ROOT", root),
                patch(
                    "full_evaluate.baseline_context",
                    return_value=(None, source, "source", staging),
                ),
                patch("full_evaluate.find_baseline_result", return_value=None),
                patch("full_evaluate.resolve_study_selection", return_value=["study"]),
            ):
                result_dir = aggregate_baselines("12h")

            summary = json.loads((result_dir / "summary.json").read_text())
            self.assertEqual(summary["splits"]["test_temporal"]["num_points"], 1)
            self.assertEqual(summary["splits"]["test_individual"]["num_points"], 1)
            self.assertEqual(summary["result_sha256"], result_dir.name)
            self.assertTrue((root / "12h/index.json").exists())

    def test_aggregate_is_macro_mean_of_study_normalized_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "run"
            output = run_dir / "full_evaluation/step_1"
            baseline = root / "baselines"
            studies = ["large", "small"]
            manifest = {
                "version": 1,
                "run_dir": str(run_dir),
                "step": 1,
                "checkpoint_sha256": "checkpoint",
                "timescale": "12h",
                "mean_loss": 3.0,
                "studies": studies,
            }
            write_json(run_dir / "config.json", {"wandb_project": None})
            write_json(
                baseline / "summary.json",
                {
                    "cohort_sha256": "cohort",
                    "result_sha256": "result",
                },
            )

            model_values = {
                "small": {1: 2.0},
                "large": {1: 0.0, 2: 0.0, 3: 0.0},
            }
            for split in SPLITS:
                for study_id, values in model_values.items():
                    rows = [
                        {
                            "study_id": study_id,
                            "point_id_start": point_id,
                            "energy_score_m": score,
                        }
                        for point_id, score in values.items()
                    ]
                    write_scores(output / split / f"{study_id}.csv.gz", rows)
                    write_json(
                        output / split / f"{study_id}.json",
                        {
                            "checkpoint_sha256": "checkpoint",
                            "num_points": len(rows),
                        },
                    )
                    write_json(
                        baseline / "status" / split / f"{study_id}.json",
                        {"num_points": len(rows)},
                    )
                    for method in BASELINES:
                        point_ids = [*values]
                        if study_id == "small":
                            point_ids.append(99)
                        baseline_rows = [
                            {
                                "study_id": study_id,
                                "point_id_start": point_id,
                                "energy_score_m": 1.0,
                            }
                            for point_id in point_ids
                        ]
                        write_scores(
                            baseline / split / method / f"{study_id}.csv.gz",
                            baseline_rows,
                        )

            with (
                patch("full_evaluate.load_model_manifest", return_value=manifest),
                patch(
                    "full_evaluate.baseline_context",
                    return_value=(None, None, "source", None),
                ),
                patch(
                    "full_evaluate.find_baseline_result", return_value=baseline
                ),
                patch("full_evaluate.log_full_evaluation_result"),
            ):
                result = aggregate_model(run_dir, 1)

            for split in SPLITS:
                split_result = result["splits"][split]
                self.assertEqual(result["baseline_result_sha256"], "result")
                self.assertEqual(split_result["full"]["num_points"], 4)
                self.assertEqual(split_result["common"]["num_points"], 4)
                self.assertEqual(split_result["common"]["num_studies"], 2)
                self.assertEqual(
                    split_result["common"]["methods"]["step_lvm"][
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


if __name__ == "__main__":
    unittest.main()
