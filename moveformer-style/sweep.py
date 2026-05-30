from __future__ import annotations

import argparse
import csv
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any

import yaml


DEFAULT_SEARCH_SPACE = {
    "d_model_choices": [128, 192, 256],
    "dropout_choices": [0.0, 0.1, 0.2],
    "hidden_multiplier_choices": [2, 4],
    "lr_range": [1e-4, 3e-3],
    "weight_decay_range": [1e-6, 1e-2],
    "choice_history_layers": [1, 2, 4],
    "moveformer_history_layers": [2, 4, 6],
    "num_heads_choices": [1, 2, 4, 8],
}


def jsonable(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def save_json(path: Path, payload: dict[str, Any]):
    path.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n")


def load_json(path: Path):
    return json.loads(path.read_text())


def repo_root() -> Path:
    return Path(__file__).resolve().parent


def parse_slurm_config(path: Path):
    payload = yaml.safe_load(path.read_text()) or {}
    return payload.get("defaults", {})


def default_sweep_name(timescale: str, seed: int) -> str:
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    return f"sweep-{timescale}-{timestamp}-seed{seed}"


def build_parser():
    parser = argparse.ArgumentParser(description="Launch and run Optuna sweeps for movement-choice training")
    subparsers = parser.add_subparsers(dest="command", required=True)

    launch = subparsers.add_parser("launch", help="Create sweep metadata and submit Slurm workers")
    launch.add_argument("--studies-root", default="/archive/vision/beery/movebench/studies")
    launch.add_argument("--results-root", default="results")
    launch.add_argument("--timescale", choices=["1h", "12h", "1d", "7d"], required=True)
    launch.add_argument("--sweep-name")
    launch.add_argument("--n-trials", type=int, default=64)
    launch.add_argument("--num-workers", type=int, default=16)
    launch.add_argument("--max-concurrent-jobs", type=int, default=16)
    launch.add_argument("--seed", type=int, default=0)
    launch.add_argument("--max-epochs", type=int, default=50)
    launch.add_argument("--patience", type=int, default=10)
    launch.add_argument("--min-delta", type=float, default=0.0)
    launch.add_argument("--num-workers-loader", type=int, default=8)
    launch.add_argument("--loader-prefetch-factor", type=int, default=4)
    launch.add_argument("--val-max-windows-per-study", type=int, default=100)
    launch.add_argument("--val-sample-seed", type=int, default=0)
    launch.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    launch.add_argument("--wandb-project")
    launch.add_argument("--wandb-entity")
    launch.add_argument("--torch-compile", action="store_true")
    launch.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    launch.add_argument("--amp", choices=["auto", "bf16", "fp16", "disabled"], default="auto")
    launch.add_argument("--slurm-config", default="configs/slurm/beery.yaml")
    launch.add_argument("--micromamba-exec", default=None)
    launch.add_argument("--env-name", default="movebench")
    launch.add_argument("--storage-kind", choices=["auto", "journal", "sqlite"], default="auto")
    launch.add_argument("--batch-size-map", default="32:32,64:16,128:8")
    launch.add_argument("--skip-env-check", action="store_true")
    launch.add_argument("--profile-note", action="store_true", help="Record that a manual profile/tuning pass is still recommended")

    worker = subparsers.add_parser("worker", help="Run sweep trials inside an active training environment")
    worker.add_argument("--sweep-dir", required=True)
    worker.add_argument("--worker-id", default="0")

    return parser


def resolve_micromamba_exec(value: str | None) -> str:
    if value:
        return value
    env_value = None
    for key in ["MAMBA_EXE", "MICROMAMBA_EXE"]:
        env_value = env_value or __import__("os").environ.get(key)
    if env_value:
        return env_value
    return "micromamba"


def parse_batch_size_map(value: str):
    mapping = {}
    for chunk in value.split(","):
        seq_len, batch_size = chunk.split(":", 1)
        mapping[int(seq_len)] = int(batch_size)
    return mapping


def build_sweep_config(args) -> dict[str, Any]:
    sweep_name = args.sweep_name or default_sweep_name(args.timescale, args.seed)
    results_root = Path(args.results_root)
    sweep_dir = results_root / "sweeps" / sweep_name
    return {
        "sweep_name": sweep_name,
        "sweep_dir": str(sweep_dir),
        "repo_root": str(repo_root()),
        "studies_root": args.studies_root,
        "timescale": args.timescale,
        "n_trials": int(args.n_trials),
        "seed": int(args.seed),
        "max_epochs": int(args.max_epochs),
        "patience": int(args.patience),
        "min_delta": float(args.min_delta),
        "num_workers": int(args.num_workers_loader),
        "loader_prefetch_factor": int(args.loader_prefetch_factor),
        "val_max_windows_per_study": int(args.val_max_windows_per_study),
        "val_sample_seed": int(args.val_sample_seed),
        "wandb_mode": args.wandb_mode,
        "wandb_project": args.wandb_project,
        "wandb_entity": args.wandb_entity,
        "torch_compile": bool(args.torch_compile),
        "device": args.device,
        "amp": args.amp,
        "storage_kind": args.storage_kind,
        "batch_size_map": parse_batch_size_map(args.batch_size_map),
        "search_space": DEFAULT_SEARCH_SPACE,
        "profile_note": bool(args.profile_note),
    }


def check_worker_environment(micromamba_exec: str, env_name: str):
    command = [
        micromamba_exec,
        "run",
        "-n",
        env_name,
        "python",
        "-c",
        "import torch, optuna, wandb, pandas, numpy",
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        message = completed.stderr.strip() or completed.stdout.strip() or "unknown import failure"
        raise RuntimeError(
            "The target environment is missing required packages for sweep execution. "
            f"Command: {shlex.join(command)}. Error: {message}"
        )


def create_sweep_layout(sweep_config: dict[str, Any]):
    sweep_dir = Path(sweep_config["sweep_dir"])
    (sweep_dir / "trials").mkdir(parents=True, exist_ok=True)
    (sweep_dir / "slurm").mkdir(parents=True, exist_ok=True)
    save_json(sweep_dir / "sweep_config.json", sweep_config)
    save_json(
        sweep_dir / "README.json",
        {
            "wandb_view": "Each trial is logged as a W&B run when wandb is enabled.",
            "local_view": "See trials.csv, best_trial.json, and per-trial summary.json files under trials/.",
            "profile_note": sweep_config["profile_note"],
        },
    )
    return sweep_dir


def submit_slurm_workers(args, sweep_config: dict[str, Any]):
    slurm_defaults = parse_slurm_config(Path(args.slurm_config))
    sweep_dir = Path(sweep_config["sweep_dir"])
    micromamba_exec = resolve_micromamba_exec(args.micromamba_exec)
    array_size = min(int(args.num_workers), int(args.max_concurrent_jobs), int(args.n_trials))
    if array_size <= 0:
        raise ValueError("Need at least one worker to submit the sweep")

    worker_command = [
        micromamba_exec,
        "run",
        "-n",
        args.env_name,
        "python",
        str(repo_root() / "sweep.py"),
        "worker",
        "--sweep-dir",
        str(sweep_dir),
        "--worker-id",
        "${SLURM_ARRAY_TASK_ID}",
    ]
    wrap_command = f"cd {shlex.quote(str(repo_root()))} && {shlex.join(worker_command)}"

    sbatch_command = [
        "sbatch",
        f"--job-name={sweep_config['sweep_name']}",
        f"--array=0-{array_size - 1}%{int(args.max_concurrent_jobs)}",
        f"--partition={slurm_defaults['partition']}",
        f"--qos={slurm_defaults['qos']}",
        f"--account={slurm_defaults['account']}",
        f"--time={slurm_defaults['time']}",
        f"--cpus-per-task={slurm_defaults['cpus_per_task']}",
        f"--gpus-per-node={slurm_defaults['gpus_per_node']}",
        f"--mem={slurm_defaults['mem']}",
        f"--output={str(sweep_dir / 'slurm' / '%A_%a.out')}",
        f"--error={str(sweep_dir / 'slurm' / '%A_%a.err')}",
        f"--wrap={wrap_command}",
    ]
    completed = subprocess.run(sbatch_command, capture_output=True, text=True, check=True)
    launch_payload = {
        "command": sbatch_command,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
        "array_size": array_size,
        "max_concurrent_jobs": int(args.max_concurrent_jobs),
    }
    save_json(sweep_dir / "launch.json", launch_payload)
    print(json.dumps(jsonable(launch_payload), indent=2, sort_keys=True))


def require_optuna():
    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError("optuna is not installed in the active environment") from exc
    return optuna


def create_storage(optuna, sweep_config: dict[str, Any]):
    sweep_dir = Path(sweep_config["sweep_dir"])
    storage_kind = sweep_config["storage_kind"]
    if storage_kind == "auto":
        storage_kind = "journal" if hasattr(optuna.storages, "JournalStorage") else "sqlite"
    if storage_kind == "journal":
        journal_path = sweep_dir / "optuna.journal"
        return optuna.storages.JournalStorage(optuna.storages.JournalFileStorage(str(journal_path)))
    sqlite_path = sweep_dir / "optuna.sqlite3"
    return f"sqlite:///{sqlite_path}"


def create_or_load_study(optuna, sweep_config: dict[str, Any]):
    sampler = optuna.samplers.TPESampler(seed=int(sweep_config["seed"]), multivariate=True)
    return optuna.create_study(
        study_name=sweep_config["sweep_name"],
        direction="minimize",
        sampler=sampler,
        storage=create_storage(optuna, sweep_config),
        load_if_exists=True,
    )


def allocate_trial(optuna, study, sweep_config: dict[str, Any]):
    sweep_dir = Path(sweep_config["sweep_dir"])
    lock_path = sweep_dir / "allocation.lock"
    target_trials = int(sweep_config["n_trials"])
    lock_path.touch(exist_ok=True)
    with lock_path.open("r+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            terminal_trials = [
                trial for trial in study.get_trials(deepcopy=False)
                if trial.state in {optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.FAIL, optuna.trial.TrialState.PRUNED}
            ]
            running_trials = [
                trial for trial in study.get_trials(deepcopy=False)
                if trial.state == optuna.trial.TrialState.RUNNING
            ]
            if len(terminal_trials) + len(running_trials) >= target_trials:
                return None, None
            trial = study.ask()
            train_config = suggest_train_config(trial, sweep_config)
            return trial, train_config
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def suggest_train_config(trial, sweep_config: dict[str, Any]):
    from train import recommended_batch_size

    search_space = sweep_config["search_space"]
    history_module = trial.suggest_categorical("history_module", ["choice", "moveformer"])
    forecast_head = trial.suggest_categorical("forecast_head", ["simple", "attention"])
    seq_len = trial.suggest_categorical("seq_len", [32, 64, 128])
    d_model = trial.suggest_categorical("d_model", search_space["d_model_choices"])
    hidden_multiplier = trial.suggest_categorical("hidden_multiplier", search_space["hidden_multiplier_choices"])
    dropout = trial.suggest_categorical("dropout", search_space["dropout_choices"])
    if history_module == "choice":
        num_history_layers = trial.suggest_categorical("num_history_layers", search_space["choice_history_layers"])
    else:
        num_history_layers = trial.suggest_categorical("num_history_layers", search_space["moveformer_history_layers"])

    valid_num_heads = [value for value in search_space["num_heads_choices"] if d_model % value == 0]
    num_heads = trial.suggest_categorical("num_heads", valid_num_heads)
    lr = trial.suggest_float("lr", search_space["lr_range"][0], search_space["lr_range"][1], log=True)
    weight_decay = trial.suggest_float(
        "weight_decay",
        search_space["weight_decay_range"][0],
        search_space["weight_decay_range"][1],
        log=True,
    )
    hidden = d_model * hidden_multiplier
    batch_size = int(sweep_config["batch_size_map"].get(str(seq_len), sweep_config["batch_size_map"].get(seq_len, recommended_batch_size(seq_len))))
    run_name = f"{sweep_config['sweep_name']}-trial-{trial.number:04d}"
    run_dir = Path(sweep_config["sweep_dir"]) / "trials" / f"trial-{trial.number:04d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    trial.set_user_attr("run_name", run_name)
    trial.set_user_attr("run_dir", str(run_dir))
    trial.set_user_attr("batch_size", batch_size)
    return {
        "studies_root": sweep_config["studies_root"],
        "results_root": str(Path(sweep_config["sweep_dir"]).parent.parent),
        "run_name": run_name,
        "run_dir": str(run_dir),
        "timescale": sweep_config["timescale"],
        "seq_len": seq_len,
        "batch_size": batch_size,
        "num_workers": sweep_config["num_workers"],
        "loader_prefetch_factor": sweep_config["loader_prefetch_factor"],
        "val_max_windows_per_study": sweep_config["val_max_windows_per_study"],
        "val_sample_seed": sweep_config["val_sample_seed"],
        "history_module": history_module,
        "forecast_head": forecast_head,
        "d_model": d_model,
        "hidden": hidden,
        "dropout": dropout,
        "num_history_layers": num_history_layers,
        "num_heads": num_heads,
        "lr": lr,
        "weight_decay": weight_decay,
        "max_epochs": sweep_config["max_epochs"],
        "patience": sweep_config["patience"],
        "min_delta": sweep_config["min_delta"],
        "seed": int(sweep_config["seed"]) + int(trial.number),
        "device": sweep_config["device"],
        "amp": sweep_config["amp"],
        "torch_compile": sweep_config["torch_compile"],
        "resume": "auto",
        "wandb_mode": sweep_config["wandb_mode"],
        "wandb_project": sweep_config["wandb_project"],
        "wandb_entity": sweep_config["wandb_entity"],
        "wandb_group": sweep_config["sweep_name"],
        "wandb_tags": ["sweep", sweep_config["timescale"]],
        "smoke_test": False,
    }


def refresh_sweep_outputs(optuna, study, sweep_config: dict[str, Any]):
    sweep_dir = Path(sweep_config["sweep_dir"])
    trials = study.get_trials(deepcopy=False)
    rows = []
    fieldnames = {"trial_number", "state", "value"}
    best_row = None
    for trial in trials:
        row = {
            "trial_number": trial.number,
            "state": trial.state.name.lower(),
            "value": trial.value,
        }
        row.update(trial.params)
        run_dir = sweep_dir / "trials" / f"trial-{trial.number:04d}"
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            summary = load_json(summary_path)
            row.update(
                {
                    "run_name": summary.get("run_name"),
                    "run_dir": summary.get("run_dir"),
                    "best_epoch": summary.get("best_epoch"),
                    "best_val_loss": summary.get("best_val_loss"),
                    "best_checkpoint": summary.get("best_checkpoint"),
                    "last_checkpoint": summary.get("last_checkpoint"),
                    "completed": summary.get("completed"),
                }
            )
        rows.append(row)
        fieldnames.update(row.keys())
        if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None:
            if best_row is None or float(trial.value) < float(best_row["value"]):
                best_row = dict(row)

    csv_path = sweep_dir / "trials.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(fieldnames))
        writer.writeheader()
        for row in sorted(rows, key=lambda value: value["trial_number"]):
            writer.writerow(row)

    if best_row is not None:
        save_json(sweep_dir / "best_trial.json", best_row)


def worker_main(args):
    optuna = require_optuna()
    sweep_config = load_json(Path(args.sweep_dir) / "sweep_config.json")
    study = create_or_load_study(optuna, sweep_config)
    worker_log = Path(sweep_config["sweep_dir"]) / f"worker-{args.worker_id}.jsonl"

    from train import run_training

    while True:
        trial, train_config = allocate_trial(optuna, study, sweep_config)
        if trial is None:
            break
        event = {
            "worker_id": args.worker_id,
            "trial_number": trial.number,
            "run_dir": train_config["run_dir"],
        }
        try:
            summary = run_training(train_config)
        except Exception as exc:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            event.update({"status": "fail", "error": repr(exc)})
        else:
            value = float(summary["best_val_loss"])
            study.tell(trial, value)
            event.update({"status": "ok", "value": value, "best_checkpoint": summary.get("best_checkpoint")})
        with worker_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(jsonable(event), sort_keys=True) + "\n")
        refresh_sweep_outputs(optuna, study, sweep_config)


def launch_main(args):
    micromamba_exec = resolve_micromamba_exec(args.micromamba_exec)
    if not args.skip_env_check:
        check_worker_environment(micromamba_exec, args.env_name)
    sweep_config = build_sweep_config(args)
    create_sweep_layout(sweep_config)
    submit_slurm_workers(args, sweep_config)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "launch":
        launch_main(args)
    else:
        worker_main(args)


if __name__ == "__main__":
    main()
