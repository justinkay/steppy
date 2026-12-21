from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import subprocess
import sys

from steppy.artifacts import replace_link, sha256, write_json
from steppy.config import ROOT
from steppy.slurm import submit


@contextmanager
def validation_lock(run_dir, filename="selection.lock"):
    directory = Path(run_dir) / "validation"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / filename).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield directory


def scheduled_steps(config):
    t = config["training"]
    return list(
        range(t["validation_interval"], t["max_steps"] + 1, t["validation_interval"])
    )


def status_path(run_dir, step):
    return Path(run_dir) / "validation/status" / f"step_{step}.json"


def successful_results(run_dir, config):
    directory = Path(run_dir) / "validation"
    results = []
    for step in scheduled_steps(config):
        path = directory / f"step_{step}.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        status = json.loads(status_path(run_dir, step).read_text())
        if (
            result.get("complete") is not True
            or result.get("model_weights") != "ema"
            or result.get("precision") != "cuda-bfloat16-autocast"
            or result["step"] != step
            or result["checkpoint_sha256"] != status["checkpoint_sha256"]
            or result["validation_manifest_sha256"]
            != sha256(config["data"]["validation_manifest"])
            or result["evaluation_dataset_sha256"]
            != sha256(Path(config["data"]["evaluation_dataset"]) / "manifest.json")
            or not math.isfinite(result["mean_normalized_study_macro_energy"])
        ):
            raise ValueError(f"invalid validation completion: {path}")
        results.append(result)
    return results


def _temporal_score(result, config):
    horizons = config["evaluation"]["horizons"]
    score = sum(
        result["groups"][horizon]["test_temporal"]["normalized_study_macro_energy"]
        for horizon in horizons
    ) / len(horizons)
    if not math.isfinite(score):
        raise ValueError(f"invalid temporal validation score at step {result['step']}")
    return score


def select_best(run_dir, config, *, final=False):
    run_dir = Path(run_dir)
    with validation_lock(run_dir):
        results = successful_results(run_dir, config)
        missing = sorted(set(scheduled_steps(config)) - {r["step"] for r in results})
        if final and missing:
            raise RuntimeError(
                f"validation schedule incomplete; missing/failed steps: {missing}"
            )
        if not results:
            if final:
                raise RuntimeError("no scheduled successful validation")
            return None
        best = min(
            results, key=lambda r: (_temporal_score(r, config), r["step"])
        )
        checkpoint = run_dir / "checkpoints" / f"step_{best['step']}.pt"
        best_path = checkpoint.with_name("best.pt")
        # Successful non-best snapshots may have been pruned; the selected one is retained.
        if not checkpoint.exists() or sha256(checkpoint) != best["checkpoint_sha256"]:
            raise ValueError("selected checkpoint missing or changed")
        replace_link(checkpoint, best_path)
        selection = {
            "step": best["step"],
            "checkpoint_sha256": best["checkpoint_sha256"],
            "model_weights": "ema",
            "selection_split": "test_temporal",
            "selection_score": _temporal_score(best, config),
            "mean_normalized_study_macro_energy": best[
                "mean_normalized_study_macro_energy"
            ],
            "validation_manifest_sha256": best["validation_manifest_sha256"],
            "completed_steps": sorted(r["step"] for r in results),
            "missing_steps": missing,
            "final": not missing,
        }
        write_json(run_dir / "selection.json", selection)
        # Pending/failed checkpoints have no successful result and are retained.
        last = checkpoint.with_name("last.pt")
        for result in results:
            path = checkpoint.with_name(f"step_{result['step']}.pt")
            if (
                path == checkpoint
                or not path.exists()
                or (last.exists() and path.samefile(last))
            ):
                continue
            # Full evaluation creates a hardlink to its pinned source before cleanup.
            path.unlink()
        return selection


def commit_result(run_dir, checkpoint, result, config):
    step = result["step"]
    if step not in scheduled_steps(config):
        raise ValueError("off-cadence results cannot select a checkpoint")
    with validation_lock(run_dir) as directory:
        path = directory / f"step_{step}.json"
        digest = sha256(checkpoint)
        if result["checkpoint_sha256"] != digest:
            raise ValueError("validation checkpoint changed during scoring")
        if path.exists():
            existing = json.loads(path.read_text())
            if existing != result:
                raise ValueError("a completed validation cannot be overwritten")
            return
        status_file = status_path(run_dir, step)
        status = (
            json.loads(status_file.read_text())
            if status_file.exists()
            else {"step": step, "attempts": 1, "checkpoint_sha256": digest}
        )
        if status["checkpoint_sha256"] != digest:
            raise ValueError("retry checkpoint identity changed")
        status["state"] = "succeeded"
        write_json(status_file, status)
        write_json(path, result)
    select_best(run_dir, config)


def job_active(job_id):
    try:
        result = subprocess.run(
            ["squeue", "--noheader", "--jobs", str(job_id), "--format=%T"],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        if "invalid job id specified" in (error.stderr or "").lower():
            return False
        raise
    return bool(result.stdout.strip())


def dispatch_validation(run_dir, checkpoint, config):
    run_dir, checkpoint = Path(run_dir), Path(checkpoint)
    step = int(checkpoint.stem.removeprefix("step_"))
    if step not in scheduled_steps(config):
        raise ValueError("cannot dispatch an off-cadence validation")
    mode = config["training"]["validation_mode"]
    command = [
        "python" if mode == "async_slurm" else sys.executable,
        str(ROOT / "validate.py"),
        "--checkpoint",
        str(checkpoint.resolve()),
    ]
    for key in ("evaluation_dataset", "validation_manifest", "taxonomy_csv"):
        command += ["--" + key.replace("_", "-"), config["data"][key]]
    command += ["--num-workers", str(config["training"]["num_workers"])]
    # Serialize dispatch through inline completion; the validator takes only the selection lock.
    with validation_lock(run_dir, f"step_{step}.dispatch.lock"):
        with validation_lock(run_dir) as directory:
            if (directory / f"step_{step}.json").exists():
                return "succeeded"
            file = status_path(run_dir, step)
            status = (
                json.loads(file.read_text())
                if file.exists()
                else {"step": step, "attempts": 0}
            )
            if status.get("state") == "submitted" and job_active(status["job_id"]):
                return "submitted"
            digest = sha256(checkpoint)
            if status.get("checkpoint_sha256", digest) != digest:
                raise ValueError("retry checkpoint identity changed")
            status.update(
                checkpoint_sha256=digest,
                attempts=status["attempts"] + 1,
                mode=mode,
                state="running",
            )
            if mode == "async_slurm":
                try:
                    job = submit(
                        command,
                        config["training"]["validation_slurm_profile"],
                        directory / f"step_{step}.slurm",
                        name=f"{run_dir.name}-val-{step}",
                        log=directory / f"step_{step}.out",
                    )
                    status.update(state="submitted", job_id=job)
                except (OSError, subprocess.CalledProcessError) as error:
                    status.update(state="failed", error=str(error))
                write_json(file, status)
                if status["state"] == "failed":
                    print(
                        f'Validation submission failed at step {step}: {status["error"]}; checkpoint retained',
                        file=sys.stderr,
                        flush=True,
                    )
                return status["state"]
            write_json(file, status)
        # Wait outside the selection lock: the shared validator takes that lock to finish.
        try:
            result = subprocess.run(command, check=False)
            error = (
                None if result.returncode == 0 else f"validator exit {result.returncode}"
            )
        except OSError as exc:
            error = str(exc)
        with validation_lock(run_dir) as directory:
            if not (directory / f"step_{step}.json").exists():
                status.update(
                    state="failed", error=error or "validator returned without completion"
                )
                write_json(file, status)
                print(
                    f'Validation failed at step {step}: {status["error"]}; checkpoint retained',
                    file=sys.stderr,
                    flush=True,
                )
                return "failed"
        return "succeeded"
