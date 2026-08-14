import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from movebench.geometry import METRIC_GEOMETRY

from step_lvm import defaults
from validate import fixed_validation_subset, load_validation_manifest


REPO_DIR = Path(__file__).resolve().parents[1]


class ValidationManifestTest(unittest.TestCase):
    def test_accepts_only_complete_v3_wgs84_cohort(self):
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
            "version": 3,
            "metric_geometry": METRIC_GEOMETRY,
            "num_samples_per_split": 2,
            "timescales": {
                "1h": {
                    "test_temporal": {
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

        self.assertEqual(defaults.VALIDATION_MANIFEST, "fixed_validation_v3.json")
        self.assertEqual(manifest, payload)
        self.assertEqual(
            digest, hashlib.sha256(json.dumps(payload).encode()).hexdigest()
        )

    def test_rejects_legacy_compatibility_manifest(self):
        path = REPO_DIR / "manifests/fixed_validation_v2_1.json"

        with self.assertRaisesRegex(
            ValueError, "unsupported validation manifest geometry"
        ):
            load_validation_manifest(2500, path)


class FixedValidationSubsetTest(unittest.TestCase):
    def test_resolves_manifest_order_and_metadata(self):
        records = [
            SimpleNamespace(
                chip_idx=0,
                row_idx=index,
                point_id_start=point_id,
                point_id_end=point_id + 1,
                timestamp_ns=point_id * 10,
                timestamp_end_ns=point_id * 10 + 1,
            )
            for index, point_id in enumerate((10, 20))
        ]
        dataset = SimpleNamespace(
            windows=records,
            meta=[{"study_id": "study"}],
        )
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
