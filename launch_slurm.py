from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

import yaml

from steppy import defaults
from steppy.timescales import parse_movement_timescale


TIMESCALES = defaults.TIMESCALES
MOVEBENCH2_ENV = Path("/data/vision/beery/scratch/justin/micromamba/envs/movebench2")
SLURM_DIRECTIVES = (
    "partition qos account mem cpus_per_task gpus_per_node nodes nodelist exclude time array"
).split()


def parse_args():
    parser = argparse.ArgumentParser(description="Launch Steppy Slurm timescale runs.")
    parser.add_argument("--config", type=Path, default=Path("configs/slurm/beery.yaml"))
    parser.add_argument("--slurm-time")
    parser.add_argument(
        "--validation-config",
        type=Path,
        default=Path("configs/slurm/shared-val.yaml"),
    )
    parser.add_argument("--job-name", default="steppy2")
    parser.add_argument("--run-root", type=Path, default=Path("runs/slurm"))
    parser.add_argument(
        "--timescales",
        nargs="+",
        type=parse_movement_timescale,
        default=list(TIMESCALES),
    )
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--unified", action="store_true")
    models.add_argument("--weighted-unified", action="store_true")
    models.add_argument("--continuous-unified", action="store_true")
    models.add_argument("--aligned-horizons", action="store_true")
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
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        "#SBATCH --requeue",
        "#SBATCH --open-mode=append",
    ]
    for key in SLURM_DIRECTIVES:
        if key in slurm_defaults:
            lines.append(f"#SBATCH --{key.replace('_', '-')}={slurm_defaults[key]}")
            
    if output is None:
        output = repo_dir / "slurm_logs" / "slurm-%j.out"
    lines.append(f"#SBATCH --output={output}")

    lines += [
        "",
        "set -euo pipefail",
        "unset WANDB_SERVICE",
        f"cd {shlex.quote(str(repo_dir))}",
        f"export LD_LIBRARY_PATH={MOVEBENCH2_ENV / 'lib'}:${{LD_LIBRARY_PATH:-}}",
        "export WANDB_MODE=${WANDB_MODE:-online}",
        shlex.join(["exec", *map(str, command)]),
        "",
    ]
    return "\n".join(lines)


def submit_script(script, *args):
    result = subprocess.run(
        ["sbatch", "--parsable", *args],
        input=script,
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise SystemExit(result.stderr.strip())
    return result.stdout.strip()


def main():
    args = parse_args()
    repo_dir = Path(__file__).resolve().parent
    run_root = args.run_root if args.run_root.is_absolute() else repo_dir / args.run_root
    slurm_config = args.config if args.config.is_absolute() else repo_dir / args.config
    validation_config = (
        args.validation_config
        if args.validation_config.is_absolute()
        else repo_dir / args.validation_config
    )
    slurm_defaults = load_slurm_defaults(slurm_config)
    if args.slurm_time:
        slurm_defaults["time"] = args.slurm_time
    if len(set(args.timescales)) != len(args.timescales):
        raise SystemExit("--timescales must not contain duplicates")

    unified = bool(getattr(args, "unified", False))
    weighted = bool(getattr(args, "weighted_unified", False))
    continuous = bool(getattr(args, "continuous_unified", False))
    aligned = bool(getattr(args, "aligned_horizons", False))
    if (aligned or weighted or continuous) and tuple(args.timescales) != TIMESCALES:
        option = (
            "--aligned-horizons"
            if aligned
            else "--weighted-unified"
            if weighted
            else "--continuous-unified"
        )
        raise SystemExit(
            f"{option} requires --timescales 1h 12h 1d 7d"
        )
    if unified or weighted or continuous or aligned:
        label = (
            "aligned"
            if aligned
            else "weighted-unified"
            if weighted
            else "continuous-unified"
            if continuous
            else "unified"
        )
        run_specs = [
            (
                label,
                run_root / f"{args.job_name}_{label}",
                ["--timescales", *args.timescales],
            )
        ]
    else:
        run_specs = [
            (
                timescale,
                run_root / f"{args.job_name}_{timescale}",
                ["--timescale", timescale],
            )
            for timescale in args.timescales
        ]

    jobs = []
    for label, run_dir, horizon_args in run_specs:
        job_name = f"{args.job_name}-{label}"
        train_args = list(args.train_args)
        if args.fresh:
            if run_dir.exists():
                raise SystemExit(f"fresh run dir already exists: {run_dir}")
        else:
            checkpoint = resolve_resume_checkpoint(run_dir)
            if checkpoint is None:
                if run_dir.exists() and any(run_dir.iterdir()):
                    raise SystemExit(f"run dir exists but has no checkpoint: {run_dir}")
        train_args.append("--resume-latest")
        model_config = (
            "movement-only-aligned.yaml"
            if aligned
            else "movement-only-continuous-unified.yaml"
            if continuous
            else "movement-only-unified-weighted.yaml"
            if weighted
            else "movement-only-unified.yaml"
        )
        model_args = (
            ["--model-config", repo_dir / "configs/models" / model_config]
            if unified or weighted or continuous or aligned
            else []
        )
        command = [
            MOVEBENCH2_ENV / "bin" / "python",
            repo_dir / "train.py",
            *model_args,
            *train_args,
            *horizon_args,
            "--run-dir",
            run_dir,
            "--slurm-config",
            slurm_config,
            "--validation-slurm-config",
            validation_config,
        ]
        script = render_script(repo_dir, slurm_defaults, job_name, command)
        jobs.append((label, script))

    for label, script in jobs:
        if args.dry_run:
            print(script)
            continue
        print(f"{label}: {submit_script(script)}")


if __name__ == "__main__":
    main()
