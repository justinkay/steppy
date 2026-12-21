import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from steppy.artifacts import sha256, write_json
from steppy.config import ROOT

RUN = "raw-gaussian-fourier-all-context-20260921-c512-s4"
INPUTS = ROOT / "artifacts/manuscript-figures" / RUN
KEYS = ["timescale", "split", "study_id", "point_id_start"]
COLORS = {"history": "#d47a15", "truth": "#c5286a"}


def arguments(figure):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=INPUTS / figure)
    parser.add_argument("--output-dir", type=Path)
    parser.set_defaults(figure=figure)
    return parser


def inputs(directory):
    manifest = json.loads((directory / "inputs.json").read_text())
    for name, expected in manifest["files"].items():
        if sha256(directory / name) != expected:
            raise ValueError(f"figure input changed: {name}")
    return manifest


def prepare(args):
    manifest = inputs(args.data)
    run = manifest["run"]
    if Path(run).name != run or run in (".", ".."):
        raise ValueError("figure run must be a single directory name")
    if not manifest.get("complete", True):
        raise ValueError("diagnostic inputs cannot be rendered as a final manuscript figure")
    if args.output_dir is None:
        args.output_dir = ROOT / "visualizations/outputs" / args.figure / run
    return manifest


def save(fig, output, stem, provenance, *, dpi=None, tight=True):
    output.mkdir(parents=True, exist_ok=True)
    options = {} if dpi is None else {"dpi": dpi}
    if tight:
        options.update(bbox_inches="tight")
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{extension}", **options)
    write_json(output / f"{stem}.json", provenance)
    plt.close(fig)


def update_band(ax, collection, x, lower, upper):
    temporary = ax.fill_between(x, lower, upper)
    collection.set_verts([path.vertices for path in temporary.get_paths()])
    temporary.remove()


def probability(array):
    p = np.asarray(array, dtype=np.float64)
    if p.shape != (101, 101) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1, atol=1e-6, rtol=0):
        raise ValueError("invalid probability grid")
    return p / p.sum()
