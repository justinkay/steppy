"""Fresh or resumed continuous-horizon training of the canonical model."""

import argparse
import fcntl
import json
from pathlib import Path
import signal
import time
import uuid

import torch

from steppy.artifacts import artifact_identities, replace_link, write_json
from steppy.compiled_data import CompiledDataset
from steppy.config import load_config, resolve_path, validate_config
from steppy.data import TrainingBatches
from steppy.taxonomy import load_taxonomy_vocabulary
from steppy.training import (
    build_model,
    checkpoint_payload,
    initialize_ema,
    load_resume,
    optimizer_for,
    restore_training,
    runtime_provenance,
    save_checkpoint,
    train_update,
    training_loader,
)
from steppy.validation import (
    dispatch_validation,
    job_active,
    scheduled_steps,
    select_best,
    status_path,
    successful_results,
)
from steppy.wandb_logging import start_logging


def run_training(config, run_dir, *, resume=None):
    device = torch.device("cuda")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("production training requires CUDA bfloat16")
    run_dir = Path(run_dir).resolve()
    if resume is None:
        run_dir.mkdir(parents=True, exist_ok=False)
    lock = (run_dir / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if resume is not None:
        snapshot = run_dir / "checkpoints" / f"step_{resume['step']}.pt"
        if snapshot.exists():
            # Repair an interrupted last.pt publication while holding the training lock.
            replace_link(snapshot, snapshot.with_name("last.pt"))
    identities = artifact_identities(config)
    taxonomy = load_taxonomy_vocabulary(config["data"]["taxonomy_csv"])
    torch.manual_seed(config["training"]["seed"])
    model = build_model(config, taxonomy, device)
    optimizer = optimizer_for(model, config, device)
    if resume is None:
        step = 0
        ema = initialize_ema(model)
        run_identity = uuid.uuid4().hex
        logging_ids = {
            "training": run_identity[:12],
            "validation": run_identity[:12] + "-validation",
        }
        provenance = runtime_provenance(device)
    else:
        step = resume["step"]
        ema = restore_training(resume, model, optimizer)
        run_identity, logging_ids = resume["run_identity"], resume["logging_ids"]
        provenance = resume["provenance"]
        provenance.setdefault("resumptions", []).append(
            {
                "step": step,
                "runtime": runtime_provenance(device),
                "validation_mode": config["training"]["validation_mode"],
                "num_workers": config["training"]["num_workers"],
            }
        )
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "provenance.json", provenance)
    logger = start_logging(
        config,
        "training",
        logging_ids["training"],
        run_dir,
        extra={
            "run_identity": run_identity,
            "artifact_identities": identities,
            "runtime": provenance,
        },
    )
    interrupted = False

    def request_checkpoint(signum, frame):
        nonlocal interrupted
        interrupted = True

    for number in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(number, request_checkpoint)
    # Retry failed or interrupted prior validations; successful results are never repeated.
    done = {r["step"] for r in successful_results(run_dir, config)}
    for pending in scheduled_steps(config):
        if pending <= step and pending not in done:
            dispatch_validation(
                run_dir, run_dir / f"checkpoints/step_{pending}.pt", config
            )
    dataset = TrainingBatches(
        CompiledDataset(config["data"]["train_dataset"], taxonomy),
        config["data"],
        config["training"],
    )
    loader = training_loader(dataset, config, step)
    start = time.monotonic()
    last_time = start
    last_step = step
    model.train()
    for batch in loader:
        if batch["sample_index"] != step:
            raise ValueError("sample index does not match completed update count")
        loss, queries = train_update(model, optimizer, ema, batch, config, device)
        step += 1
        if step % config["training"]["log_interval"] == 0:
            metrics = {
                "completed_updates": step,
                "train/loss": loss,
                "train/queries": queries,
                "train/horizon_hours": batch["horizon_hours"],
            }
            logger.log(metrics)
            print(json.dumps(metrics), flush=True)
        if step % config["training"]["timing_interval"] == 0:
            now = time.monotonic()
            logger.log(
                {
                    "completed_updates": step,
                    "timing/seconds_per_update": (now - last_time) / (step - last_step),
                }
            )
            last_time, last_step = now, step
        scheduled = step in scheduled_steps(config)
        if scheduled or interrupted or step == config["training"]["max_steps"]:
            selection = select_best(run_dir, config)
            payload = checkpoint_payload(
                model,
                optimizer,
                ema,
                step,
                config,
                taxonomy,
                identities,
                provenance,
                run_identity,
                logging_ids,
                selection,
            )
            checkpoint = save_checkpoint(run_dir, payload)
            del payload
            if scheduled:
                dispatch_validation(run_dir, checkpoint, config)
            if interrupted:
                logger.finish()
                print(
                    f'Interrupted after {step} completed updates; resume {run_dir / "checkpoints/last.pt"}',
                    flush=True,
                )
                return
    # Async jobs must complete before declaring the final selection; failed jobs remain retryable.
    while True:
        done = {r["step"] for r in successful_results(run_dir, config)}
        waiting = False
        for pending in sorted(set(scheduled_steps(config)) - done):
            file = status_path(run_dir, pending)
            status = json.loads(file.read_text()) if file.exists() else {}
            if status.get("state") == "submitted" and job_active(status["job_id"]):
                waiting = True
        if not waiting or interrupted:
            break
        time.sleep(30)
    logger.finish()
    selection = select_best(run_dir, config, final=True)
    print(json.dumps(selection, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config")
    source.add_argument("--resume", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--validation-mode", choices=["inline", "async_slurm"])
    parser.add_argument("--num-workers", type=int)
    for name in (
        "train-dataset",
        "evaluation-dataset",
        "validation-manifest",
        "taxonomy-csv",
    ):
        parser.add_argument("--" + name)
    args = parser.parse_args()
    if args.config:
        if args.run_dir is None:
            parser.error("fresh training requires --run-dir")
        if (
            args.validation_mode
            or args.num_workers is not None
            or any(
                getattr(args, k)
                for k in (
                    "train_dataset",
                    "evaluation_dataset",
                    "validation_manifest",
                    "taxonomy_csv",
                )
            )
        ):
            parser.error("fresh settings belong in the explicit configuration")
        run_training(load_config(args.config), args.run_dir)
    else:
        relocations = {
            key: str(resolve_path(getattr(args, key)))
            for key in (
                "train_dataset",
                "evaluation_dataset",
                "validation_manifest",
                "taxonomy_csv",
            )
            if getattr(args, key)
        }
        checkpoint, _ = load_resume(args.resume, data_paths=relocations)
        config = checkpoint["config"]
        if args.validation_mode:
            config["training"]["validation_mode"] = args.validation_mode
        if args.num_workers is not None:
            config["training"]["num_workers"] = args.num_workers
        run_dir = args.resume.resolve().parent.parent
        if args.run_dir is not None and args.run_dir.resolve() != run_dir:
            parser.error("resume stays in its original run directory")
        run_training(validate_config(config), run_dir, resume=checkpoint)


if __name__ == "__main__":
    main()
