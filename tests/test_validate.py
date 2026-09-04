import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from movebench.geometry import LOCAL_GEOMETRY

from steppy import defaults
from validate import (
    fixed_validation_subset,
    load_validation_manifest,
    study_macro_metrics,
    update_best,
)


REPO_DIR = Path(__file__).resolve().parents[1]


class ValidationManifestTest(unittest.TestCase):
    def test_accepts_only_complete_v5_wgs84_cohort(self):
        samples = [
            {
                "study_id": "study",
                "point_id_start": point_id,
                "point_id_end": point_id + 1,
                "timestamp_ns": point_id * 10,
                "timestamp_end_ns": point_id * 10 + 1,
            }
            for point_id in (1, 2)
        ]
        identities = [
            (sample["study_id"], sample["point_id_start"])
            for sample in samples
        ]
        payload = {
            "version": 5,
            "geometry": LOCAL_GEOMETRY,
            "num_samples_per_split": 2,
            "timescales": {
                "1h": {
                    "test_temporal": {
                        "eligible_count": 2,
                        "eligible_study_count": 1,
                        "studies": {
                            "study": {
                                "eligible_count": 2,
                                "sample_count": 2,
                                "baseline_nomove_mean_energy_m": 1.0,
                            }
                        },
                        "samples": samples,
                        "selection_sha256": hashlib.sha256(
                            json.dumps(
                                identities, separators=(",", ":")
                            ).encode()
                        ).hexdigest(),
                    }
                }
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(payload))
            manifest, digest = load_validation_manifest(2, path)

        self.assertEqual(defaults.VALIDATION_MANIFEST, "fixed_validation_v5.json")
        self.assertEqual(defaults.VAL_EXAMPLES, 5000)
        self.assertEqual(manifest, payload)
        self.assertEqual(
            digest, hashlib.sha256(json.dumps(payload).encode()).hexdigest()
        )

    def test_rejects_previous_manifest(self):
        path = REPO_DIR / "manifests/fixed_validation_v4.json"

        with self.assertRaisesRegex(
            ValueError, "unsupported validation manifest geometry"
        ):
            load_validation_manifest(2500, path)


class StudyMacroMetricsTest(unittest.TestCase):
    def test_macro_averages_studies_and_normalizes_study_means(self):
        metrics = study_macro_metrics(
            {"large": 30.0, "small": 2.0},
            {"large": 30.0, "small": 2.0},
            {"large": 3, "small": 1},
            {
                "large": {"baseline_nomove_mean_energy_m": 5.0},
                "small": {"baseline_nomove_mean_energy_m": 2.0},
            },
        )

        self.assertEqual(metrics, (6.0, 1.5))


class UpdateBestTest(unittest.TestCase):
    def test_removes_only_completed_non_best_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            validation_dir = root / "validation"
            checkpoints_dir = root / "checkpoints"
            validation_dir.mkdir()
            checkpoints_dir.mkdir()
            for step, score in ((1, 3.0), (2, 1.0), (3, 2.0)):
                (validation_dir / f"step_{step}.json").write_text(
                    json.dumps({"step": step, "mean_loss": score})
                )
                (checkpoints_dir / f"step_{step}.pt").write_text(str(step))
            pending = checkpoints_dir / "step_4.pt"
            pending.write_text("4")
            (checkpoints_dir / "last.pt").hardlink_to(
                checkpoints_dir / "step_3.pt"
            )

            best = update_best(validation_dir, checkpoints_dir)

            self.assertEqual(best["step"], 2)
            self.assertFalse((checkpoints_dir / "step_1.pt").exists())
            self.assertTrue((checkpoints_dir / "step_2.pt").exists())
            self.assertTrue((checkpoints_dir / "step_3.pt").exists())
            self.assertTrue(pending.exists())
            self.assertTrue(
                (checkpoints_dir / "best.pt").samefile(
                    checkpoints_dir / "step_2.pt"
                )
            )

    def test_prefers_ema_results_after_ema_activates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            validation_dir = root / "validation"
            checkpoints_dir = root / "checkpoints"
            validation_dir.mkdir()
            checkpoints_dir.mkdir()
            results = [
                (1, 0.5, "raw"),
                (2, 2.0, "ema"),
                (3, 1.0, "ema"),
            ]
            for step, score, model_weights in results:
                (validation_dir / f"step_{step}.json").write_text(
                    json.dumps(
                        {
                            "step": step,
                            "mean_loss": score,
                            "mean_normalized_study_macro_energy": score,
                            "model_weights": model_weights,
                        }
                    )
                )

            with patch("validate.replace_hardlink") as replace_hardlink:
                best = update_best(validation_dir, checkpoints_dir)

        self.assertEqual(best["step"], 3)
        replace_hardlink.assert_called_once_with(
            checkpoints_dir / "step_3.pt",
            checkpoints_dir / "best.pt",
        )

    def test_prefers_normalized_study_macro_energy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            validation_dir = root / "validation"
            checkpoints_dir = root / "checkpoints"
            validation_dir.mkdir()
            checkpoints_dir.mkdir()
            (validation_dir / "step_1.json").write_text(
                json.dumps(
                    {
                        "step": 1,
                        "mean_loss": 1.0,
                        "mean_normalized_study_macro_energy": 2.0,
                    }
                )
            )
            (validation_dir / "step_2.json").write_text(
                json.dumps(
                    {
                        "step": 2,
                        "mean_loss": 2.0,
                        "mean_normalized_study_macro_energy": 1.0,
                    }
                )
            )

            with patch("validate.replace_hardlink") as replace_hardlink:
                best = update_best(validation_dir, checkpoints_dir)

        self.assertEqual(best["step"], 2)
        replace_hardlink.assert_called_once_with(
            checkpoints_dir / "step_2.pt",
            checkpoints_dir / "best.pt",
        )


class FixedValidationSubsetTest(unittest.TestCase):
    def test_resolves_manifest_order_and_metadata(self):
        records = [
            SimpleNamespace(
                point_id_start=point_id,
                point_id_end=point_id + 1,
                timestamp_ns=point_id * 10,
                timestamp_end_ns=point_id * 10 + 1,
            )
            for point_id in (10, 20)
        ]

        class Dataset:
            def __len__(self):
                return len(records)

            def identity(self, index):
                return "study", records[index].point_id_start

            def record(self, index):
                return records[index]

        dataset = Dataset()
        samples = [
            {
                "study_id": "study",
                "point_id_start": record.point_id_start,
                "point_id_end": record.point_id_end,
                "timestamp_ns": record.timestamp_ns,
                "timestamp_end_ns": record.timestamp_end_ns,
            }
            for record in reversed(records)
        ]

        subset = fixed_validation_subset(dataset, samples)

        self.assertEqual(subset.indices, [1, 0])


if __name__ == "__main__":
    unittest.main()
