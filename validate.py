"""Score a pinned validation cohort with the same validator in both execution modes."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch

from steppy.artifacts import CHECKPOINT_FORMAT, sha256, write_json
from steppy.compiled_data import CompiledDataset
from steppy.data import EvaluationCases
from steppy.evaluation import (
    load_evaluation_model,
    load_validation_manifest,
    score_dataset,
    study_macro,
)
from steppy.validation import (
    commit_result,
    dispatch_validation,
    scheduled_steps,
    select_best,
    successful_results,
    validation_lock,
)
from steppy.training import load_resume
from steppy.wandb_logging import log_evaluation, start_logging


def validate(
    checkpoint,
    *,
    device,
    output=None,
    sample_limit=None,
    num_workers=None,
    data_paths=None,
):
    if sample_limit is None and device.type != "cuda":
        raise ValueError(
            "complete fixed validation requires CUDA bfloat16; use --sample-limit for CPU diagnostics"
        )
    checkpoint = Path(checkpoint).resolve()
    model, taxonomy, metadata = load_evaluation_model(
        checkpoint, device, data_paths=data_paths
    )
    config = metadata["config"]
    digest = sha256(checkpoint)
    native = metadata["format"] == CHECKPOINT_FORMAT
    run_dir = checkpoint.parent.parent if native else checkpoint.parent
    if native and sample_limit is None:
        completed = run_dir / "validation" / f"step_{metadata['step']}.json"
        if completed.exists():
            result = json.loads(completed.read_text())
            if result["checkpoint_sha256"] != digest:
                raise ValueError(
                    "completed validation belongs to different checkpoint bytes"
                )
            return result
    manifest = load_validation_manifest(config["data"]["validation_manifest"])
    compiled = CompiledDataset(config["data"]["evaluation_dataset"], taxonomy)
    groups = {}
    for horizon in config["evaluation"]["horizons"]:
        groups[horizon] = {}
        for split in config["evaluation"]["splits"]:
            section = manifest["timescales"][horizon][split]
            samples = (
                section["samples"]
                if sample_limit is None
                else section["samples"][:sample_limit]
            )
            dataset = EvaluationCases(
                compiled,
                horizon,
                split,
                config["data"]["context_length"],
                samples=samples,
            )
            rows = list(
                score_dataset(model, dataset, config, device, num_workers=num_workers)
            )
            expected = [(s["study_id"], s["point_id_start"]) for s in samples]
            if [(r["study_id"], r["point_id_start"]) for r in rows] != expected:
                raise ValueError("validation coverage changed")
            groups[horizon][split] = study_macro(rows, section["studies"])
            print(
                horizon,
                split,
                groups[horizon][split]["normalized_study_macro_energy"],
                flush=True,
            )
    score = (
        sum(
            sum(
                groups[h][s]["normalized_study_macro_energy"]
                for s in config["evaluation"]["splits"]
            )
            / len(config["evaluation"]["splits"])
            for h in config["evaluation"]["horizons"]
        )
        / len(config["evaluation"]["horizons"])
    )
    result = {
        "step": metadata["step"],
        "model_weights": "ema",
        "complete": sample_limit is None,
        "checkpoint_sha256": digest,
        "source_checkpoint_sha256": metadata.get("source_checkpoint_sha256", digest),
        "weights_artifact_sha256": None if native else digest,
        "validation_manifest_sha256": sha256(config["data"]["validation_manifest"]),
        "evaluation_dataset_sha256": compiled.manifest.manifest_sha256,
        "geometry": manifest["geometry"],
        "target_time_tolerance_factor": 2.0,
        "precision": (
            "cuda-bfloat16-autocast" if device.type == "cuda" else "cpu-float32"
        ),
        "groups": groups,
        "mean_normalized_study_macro_energy": score,
        "provenance_kind": (
            "native-run" if native else metadata["provenance"]["kind"]
        ),
        "sample_limit_per_group": sample_limit,
    }
    if native and sample_limit is None:
        commit_result(run_dir, checkpoint, result, config)
    else:
        output = output or checkpoint.with_suffix(
            ".diagnostic.json" if sample_limit else ".validation.json"
        )
        write_json(output, result)
    if output is not None and native and sample_limit is None:
        write_json(output, result)
    logging_id = (
        metadata["logging_ids"]["validation"] if native else "weights-" + digest[:12]
    )
    if not native or sample_limit is not None:
        logging_id += f'-s{metadata["step"]}'
    if sample_limit is not None:
        logging_id += f"-sample{sample_limit}"
    with validation_lock(run_dir) if native and sample_limit is None else nullcontext():
        run = start_logging(
            config,
            "validation",
            logging_id,
            run_dir,
            extra={
                "evaluation_provenance": metadata["provenance"],
                "complete": sample_limit is None,
            },
        )
        try:
            log_evaluation(run, result)
        finally:
            run.finish()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--checkpoint", type=Path)
    inputs.add_argument("--retry-run", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--sample-limit", type=int, help="Diagnostic only; cannot select best"
    )
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--validation-mode", choices=["inline", "async_slurm"])
    for name in ("evaluation-dataset", "validation-manifest", "taxonomy-csv"):
        parser.add_argument("--" + name)
    args = parser.parse_args()
    if args.sample_limit is not None and args.sample_limit <= 0:
        parser.error("--sample-limit must be positive")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    data_paths = {
        key: str(Path(getattr(args, key)).resolve())
        for key in ("evaluation_dataset", "validation_manifest", "taxonomy_csv")
        if getattr(args, key)
    }
    if args.retry_run:
        if (
            args.device != "cuda"
            or args.sample_limit is not None
            or args.output is not None
        ):
            parser.error(
                "--retry-run requires complete CUDA validation and its scheduled output paths"
            )
        checkpoint, _ = load_resume(
            args.retry_run / "checkpoints/last.pt", data_paths=data_paths
        )
        config = checkpoint["config"]
        if args.validation_mode:
            config["training"]["validation_mode"] = args.validation_mode
        if args.num_workers is not None:
            config["training"]["num_workers"] = args.num_workers
        done = {r["step"] for r in successful_results(args.retry_run, config)}
        for step in scheduled_steps(config):
            if step <= checkpoint["step"] and step not in done:
                print(
                    step,
                    dispatch_validation(
                        args.retry_run,
                        args.retry_run / f"checkpoints/step_{step}.pt",
                        config,
                    ),
                )
        select_best(
            args.retry_run,
            config,
            final=checkpoint["step"] == config["training"]["max_steps"]
            and config["training"]["validation_mode"] == "inline",
        )
    else:
        if args.validation_mode is not None:
            parser.error("--validation-mode applies only to --retry-run")
        validate(
            args.checkpoint,
            device=torch.device(args.device),
            output=args.output,
            sample_limit=args.sample_limit,
            num_workers=args.num_workers,
            data_paths=data_paths,
        )


if __name__ == "__main__":
    main()
