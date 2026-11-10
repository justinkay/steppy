"""Full fixed-v5 qualification of imported EMA; run before production training."""

import argparse
import math
from pathlib import Path

import torch

from steppy.artifacts import ROOT, WEIGHTS_FORMAT, reference_manifest, write_json
from validate import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "artifacts/reference-ema.pt"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/qualification/reference-v5.json"
    )
    args = parser.parse_args()
    reference = reference_manifest()
    artifact = torch.load(
        args.weights, map_location="cpu", weights_only=False, mmap=True
    )
    if (
        artifact.get("format") != WEIGHTS_FORMAT
        or artifact["provenance"]["kind"] != "reference-import"
        or artifact["source_checkpoint_sha256"] != reference["sha256"]["checkpoint"]
        or artifact["step"] != reference["selected_step"]
    ):
        raise ValueError("qualification requires the verified imported reference EMA")
    del artifact
    result = validate(args.weights, device=torch.device("cuda"), output=args.output)
    expected = reference["fixed_validation_score"]
    actual = result["mean_normalized_study_macro_energy"]
    count = sum(
        group["count"]
        for splits in result["groups"].values()
        for group in splits.values()
    )
    report = {
        "qualified": result["complete"]
        and count == 40000
        and math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-5),
        "count": count,
        "expected_score": expected,
        "actual_score": actual,
        "absolute_error": abs(actual - expected),
        "relative_error": abs(actual - expected) / expected,
        "atol": 1e-5,
        "rtol": 1e-5,
        "validation_result": str(args.output.resolve()),
        "gpu": torch.cuda.get_device_name(),
    }
    write_json(args.output.with_name("qualification.json"), report)
    print(report)
    if not report["qualified"]:
        raise RuntimeError(
            "fixed-v5 qualification differs from the recorded score; investigate before production"
        )


if __name__ == "__main__":
    main()
