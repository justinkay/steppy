import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from step_lvm import defaults
from validate import fixed_validation_subset, load_validation_manifest


REPO_DIR = Path(__file__).resolve().parents[1]
EXPECTED_SKIPS = {
    (
        "12h",
        "test_temporal",
        "BastilleRousseau_9eaf99f2_raw_merged_Chelonoidis_donfaustoi",
        32595,
    ),
    (
        "1h",
        "test_temporal",
        "Christopher_cd4e676d_raw_merged_Cathartes_melambrotus",
        15797,
    ),
    ("7d", "test_temporal", "Mertes_a41015db_raw_merged", 63877),
}


class ValidationManifestTest(unittest.TestCase):
    def test_v21_is_v2_with_only_three_explicit_skips(self):
        source_path = REPO_DIR / "manifests/fixed_validation_v2.json"
        manifest_path = REPO_DIR / "manifests/fixed_validation_v2_1.json"
        source = json.loads(source_path.read_bytes())
        manifest, _ = load_validation_manifest(2500, manifest_path)

        self.assertEqual(defaults.VALIDATION_MANIFEST, manifest_path.name)
        self.assertEqual(manifest["cohort_version"], "2.1")
        self.assertEqual(
            manifest["derived_from"]["sha256"],
            hashlib.sha256(source_path.read_bytes()).hexdigest(),
        )
        for key, value in source.items():
            if key != "timescales":
                self.assertEqual(manifest[key], value)

        actual_skips = set()
        for timescale, splits in manifest["timescales"].items():
            for split, section in splits.items():
                source_section = source["timescales"][timescale][split]
                skipped = section.get("skipped_samples", [])
                actual_skips.update(
                    (timescale, split, row["study_id"], row["point_id_start"])
                    for row in skipped
                )
                self.assertEqual(
                    section["samples"],
                    [row for row in source_section["samples"] if row not in skipped],
                )
                self.assertEqual(len(section["samples"]) + len(skipped), 2500)
                for key, value in source_section.items():
                    if key not in {"samples", "selection_sha256"}:
                        self.assertEqual(section[key], value)
                if skipped:
                    self.assertEqual(
                        section["source_selection_sha256"],
                        source_section["selection_sha256"],
                    )
        self.assertEqual(actual_skips, EXPECTED_SKIPS)
        load_validation_manifest(2500, source_path)


class FixedValidationSubsetTest(unittest.TestCase):
    def test_resolves_manifest_order_and_exact_geometry(self):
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
        chip = SimpleNamespace(
            pixel_size_m=100.0,
            target_xy_m=lambda row_idx: (float(row_idx), -float(row_idx)),
        )
        dataset = SimpleNamespace(
            windows=records,
            meta=[{"study_id": "study"}],
            chips=[chip],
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

        subset, geometry = fixed_validation_subset(dataset, samples)

        self.assertEqual(subset.indices, [1, 0])
        torch.testing.assert_close(
            geometry,
            torch.tensor(
                [
                    [1.0, -1.0, 100.0],
                    [0.0, 0.0, 100.0],
                ],
                dtype=torch.float64,
            ),
        )


if __name__ == "__main__":
    unittest.main()
