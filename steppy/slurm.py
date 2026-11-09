"""Thin explicit Slurm command submission."""

from pathlib import Path
import shlex
import subprocess

import yaml

from steppy.config import ROOT, resolve_path


def script_text(command, profile, *, name, log, dependency=None, array=None):
    settings = yaml.safe_load(resolve_path(profile).read_text())
    if set(settings) - {"defaults", "concurrency_per_horizon"}:
        raise ValueError("unsupported Slurm profile fields")
    options = dict(settings["defaults"])
    allowed = {
        "partition",
        "qos",
        "account",
        "mem",
        "cpus_per_task",
        "gpus_per_node",
        "nodes",
        "time",
        "nodelist",
        "constraint",
    }
    if set(options) - allowed:
        raise ValueError("unsupported Slurm resource fields")
    lines = ["#!/usr/bin/env bash"]
    for key, value in options.items():
        lines.append(f'#SBATCH --{key.replace("_", "-")}={value}')
    lines += [
        f"#SBATCH --job-name={name}",
        f"#SBATCH --output={log}",
        "#SBATCH --signal=B:USR1@120",
    ]
    if dependency:
        lines.append(f"#SBATCH --dependency=afterok:{dependency}")
    if array:
        lines.append(f"#SBATCH --array={array}")
    lines += [
        "set -euo pipefail",
        f"cd {shlex.quote(str(ROOT))}",
        "export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1",
        "exec " + shlex.join([str(value) for value in command]),
    ]
    return "\n".join(lines) + "\n"


def submit(
    command, profile, script, *, name, log, dependency=None, array=None, dry_run=False
):
    script = Path(script)
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        script_text(
            command, profile, name=name, log=log, dependency=dependency, array=array
        )
    )
    if dry_run:
        print(script.read_text())
        return None
    result = subprocess.run(
        ["sbatch", "--parsable", str(script)],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip().split(";")[0]
