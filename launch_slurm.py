from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

import yaml


TIMESCALES = ("1h", "12h", "1d", "7d")
TRAIN_EPOCHS = 1_000_000
MOVEBENCH2_ENV = Path("/data/vision/beery/scratch/justin/micromamba/envs/movebench2")
SLURM_DIRECTIVES = {
    "partition": "partition",
    "qos": "qos",
    "account": "account",
    "mem": "mem",
    "cpus_per_task": "cpus-per-task",
    "gpus_per_node": "gpus-per-node",
    "nodes": "nodes",
    "nodelist": "nodelist",
    "time": "time",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Launch Step-LVM Slurm timescale runs.")
    parser.add_argument("--config", type=Path, default=Path("slurm_configs/beery.yaml"))
    parser.add_argument("--job-name", default="steppy2")
    parser.add_argument("--run-root", type=Path, default=Path("runs/slurm"))
    parser.add_argument(
        "--timescales",
        nargs="+",
        choices=TIMESCALES,
        default=list(TIMESCALES),
    )
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("train_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.train_args[:1] == ["--"]:
        args.train_args = args.train_args[1:]
    return args


def load_slurm_defaults(path):
    return yaml.safe_load(path.read_text())["defaults"]


def resolve_resume_checkpoint(run_dir):
    checkpoints_dir = run_dir / "checkpoints"
    last = checkpoints_dir / "last.pt"
    step_checkpoints = []
    for path in checkpoints_dir.glob("step_*.pt"):
        try:
            step_checkpoints.append((int(path.stem.removeprefix("step_")), path))
        except ValueError:
            pass
    if step_checkpoints:
        return max(step_checkpoints)[1]
    if last.exists():
        return last
    best = checkpoints_dir / "best.pt"
    return best if best.exists() else None


def render_script(repo_dir, slurm_defaults, job_name, command, output=None):
    lines = ["#!/bin/bash", f"#SBATCH --job-name={job_name}"]
    for key, directive in SLURM_DIRECTIVES.items():
        if key in slurm_defaults:
            lines.append(f"#SBATCH --{directive}={slurm_defaults[key]}")
    if output is not None:
        lines.append(f"#SBATCH --output={output}")
    lines += [
        "",
        "set -euo pipefail",
        f"cd {shlex.quote(str(repo_dir))}",
        f"export LD_LIBRARY_PATH={MOVEBENCH2_ENV / 'lib'}:${{LD_LIBRARY_PATH:-}}",
        "export WANDB_MODE=online",
        shlex.join(["exec", *map(str, command)]),
        "",
    ]
    return "\n".join(lines)


def submit_script(script):
    return subprocess.run(
        ["sbatch", "--parsable"],
        input=script,
        text=True,
        check=True,
        capture_output=True,
    ).stdout.strip()


def main():
    args = parse_args()
    repo_dir = Path(__file__).resolve().parent
    run_root = args.run_root if args.run_root.is_absolute() else repo_dir / args.run_root
    slurm_config = args.config if args.config.is_absolute() else repo_dir / args.config
    slurm_defaults = load_slurm_defaults(slurm_config)
    jobs = []

    for timescale in args.timescales:
        job_name = f"{args.job_name}-{timescale}"
        run_dir = run_root / f"{args.job_name}_{timescale}"
        train_args = list(args.train_args)
        if args.fresh:
            if run_dir.exists():
                raise SystemExit(f"fresh run dir already exists: {run_dir}")
        else:
            checkpoint = resolve_resume_checkpoint(run_dir)
            if checkpoint is None:
                if run_dir.exists() and any(run_dir.iterdir()):
                    raise SystemExit(f"run dir exists but has no checkpoint: {run_dir}")
            else:
                train_args += ["--resume", str(checkpoint)]
        command = [
            MOVEBENCH2_ENV / "bin" / "python",
            repo_dir / "train.py",
            *train_args,
            "--timescale",
            timescale,
            "--epochs",
            str(TRAIN_EPOCHS),
            "--run-dir",
            run_dir,
            "--slurm-config",
            slurm_config,
        ]
        script = render_script(repo_dir, slurm_defaults, job_name, command)
        jobs.append((timescale, script))

    for timescale, script in jobs:
        if args.dry_run:
            print(script)
            continue
        print(f"{timescale}: {submit_script(script)}")


if __name__ == "__main__":
    main()
