# Gaussian Fourier operations

The supported preset is `configs/models/raw-gaussian-fourier.yaml`. All relative
configuration paths resolve against the repository root. Run commands from that root.
The model migration is approved; its implementation and verification history is
preserved in Git through revision `5811137`.

## Model, training, and benchmark contract

The model uses raw observation contexts with taxonomy, spatial-support, and horizon
conditioning: width 768, four transformer layers, 12 attention heads, context 512,
and Gaussian Fourier decoding on a 101 × 101 grid. The persistent Gaussian bank
has 256 frequencies, seed 1, and sigma 4. Trainable layers use ordinary seeded
PyTorch initialization. Geometry is WGS84/local AEQD as pinned in `movebench.lock.json`.

The preset uses seed 1, batch 8, CUDA bfloat16, constant AdamW learning rate 2.5e-5,
weight decay 0.01, EMA 0.999, and 1,000,000 completed optimizer updates. Training
samples continuous horizons from 20 minutes to seven days, with horizon power 1.25,
study-sampling exponent 0.6, and target-time tolerance factor 2.0. Loss is the mean
cross-entropy over valid queries in the batch. There is no automatic early stopping.

Fixed validation scores 5,000 cases per horizon/split: 40,000 cases across 1h, 12h,
1d, and 7d and the temporal/individual splits. Study energy scores are normalized by
that study's no-move mean and then averaged equally across studies. Best EMA selection
uses the mean of the four **temporal** validation scores; ties choose the earlier
step. Both splits and their combined mean remain reported for diagnostics.

Full evaluation uses all 5,780,416 eligible cases. `manifests/benchmark.json` pins
the evaluation dataset, v5 selection manifest, geometry, and group coverage.
Validation and full evaluation have separate no-move normalizers. Complete results
require CUDA bfloat16; sampled CPU diagnostics cannot select a checkpoint.

## Setup and required artifacts

The isolated `.venv` uses Python 3.11. `environment/requirements.txt` lists direct
requirements and `environment/requirements.lock` pins dependencies. MoveBench is
installed from a local archive of revision `16b634e1c1e02eaef0b0e690f676e0cfbf14fcb9`;
its source hashes and geometry identity are recorded in `movebench.lock.json`.

```bash
bash scripts/setup_environment.sh
.venv/bin/python -m pip check
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

The setup script accepts an alternative Python 3.11 interpreter and MoveBench
checkout as its first and second arguments. Run provenance records source hashes,
the dependency-lock hash, software versions, and device settings.

The preset expects these external artifacts, excluded from Git:

| Input | Preset location |
| --- | --- |
| Cleaned training data, 145 studies | `artifacts/production-clean-20261216` |
| Matching generated taxonomy | `artifacts/production-clean-20261216/taxonomy_mappings.csv` |
| Compiled evaluation data, 147 studies | `../steppy2-sandbox/data/compiled/movebench-evaluation-20260913-all-studies` |
| Frozen v5 selection cohort | `../steppy2-sandbox/manifests/fixed_validation_v5.json` |
| Full-cohort no-move normalizers | `artifacts/full_evaluation_normalizers.json` |

Preserve the evaluation data and v5 manifest byte-for-byte when relocating them.
The maintained preparation command builds training data; the benchmark artifacts
are supplied separately. Training and taxonomy identities are captured for each
run and checked again on resume.

To rebuild full-cohort normalizers from the existing MoveBench no-move results:

```bash
.venv/bin/python -m scripts.export_normalizers \
  --benchmark-manifest ../movebench/results/bench/manifests/main_results__f540b794931b21d8.json \
  --results-root ../movebench/results/bench
```

This verifies every case identity, positive study denominator, and pinned group
count. The consolidated benchmark manifest includes the repaired 1-day sea-lion
result absent from the older planner manifest.

## Preparing training data

Use the unthinned, expanded training CSVs and a complete MoveBench release. Inputs
must already express timestamps in UTC; original source timezone conversion belongs
upstream. Preparation keeps the existing longitude-based solar-time features.

```bash
.venv/bin/python -m scripts.prepare_dataset \
  --csv-dir /archive/vision/beery/movebench/movebench-all-train-csvs \
  --studies /archive/vision/beery/movebench/releases/1.0.0/studies \
  --output artifacts/production-clean-new
```

The command reads the release's complete study list, applies individual and temporal
holdouts across confirmed aliases, excludes uncertain partial copies, and removes
remaining protected GPS observations. Confirmed training copies are merged before
thinning. Conflicting known species stay separate, including through unknown-label
copies; holdout restrictions still propagate across their matches.
Partial-copy exclusions require a consecutive copied section. Scattered shared
locations do not discard an entire animal; protected observations are removed individually.

Thinning keeps the first observation, then chooses the observation nearest 20
minutes in the inclusive 10–30 minute window, breaking ties toward the earlier
observation. It consumes the entire window before continuing. If the window is
empty, it keeps the next later observation. This is not a strict 20-minute minimum.

Animal identifiers stay literal text. Missing taxa remain unknown; new named taxa
require a reviewed local mapping. The existing taxonomy rows and node IDs retain
their order. Outliers, equipment tests, and invalid required fields are excluded;
only the eight documented elephant-seal longitude errors are corrected. Study
movement scales and eligibility are fitted after cleaning and merging.

The output contains compiled arrays, its taxonomy table, `preparation.json` with
source hashes, merged identities and point counts, and `audit.json`. Both reports
list weak spatial matches separately; these do not exclude animals or block a build.
Matching handles sources that omit seconds at minute precision, including the
temporal cutoff minute. Original timestamps are preserved. Preparation quarantines
animals whose identity or clock cannot support a safe holdout cutoff, then fits study scales.
The audit rereads the compiled arrays, checks copied sequences and shifted clocks,
and independently joins their GPS observations against the protected test data.
Remaining protected observations or strong copied sequences block publication.
Existing output directories are never overwritten. Preparation uses
up to four processes for independent input reads, study preparation, compilation,
and saved-output audits, preserving input and output order. Matching keeps all input tracks in memory; allow memory
for the full source collection.

Preparation and auditing live in this one script and use the maintained environment.
Choose a new output directory for each build, then set `data.train_dataset` and
`data.taxonomy_csv` together in your run configuration. The taxonomy path must point
to the generated `taxonomy_mappings.csv` inside that dataset.

## GPU smoke check

Inside an allocated CUDA bfloat16 GPU, run:

```bash
.venv/bin/python -m scripts.gpu_smoke --run-dir runs/gpu-smoke-check
```

Or submit the bounded A100 smoke job:

```bash
mkdir -p runs/launches
sbatch scripts/gpu_smoke.slurm
```

The smoke performs two fresh updates, one resumed replay, and eight diagnostic
validation cases. It checks finite gradients, parameter updates, the fixed Fourier
bank, and exact resume state. Results are written inside its new run directory.

## Fresh training and resumption

Render a training submission, inspect the resource settings, then submit:

```bash
.venv/bin/python launch_slurm.py \
  --config configs/models/raw-gaussian-fourier.yaml \
  --run-dir runs/production/raw-gaussian-fourier-clean-seed1 \
  --profile configs/slurm/beery-a100.yaml --dry-run

.venv/bin/python launch_slurm.py \
  --config configs/models/raw-gaussian-fourier.yaml \
  --run-dir runs/production/raw-gaussian-fourier-clean-seed1 \
  --profile configs/slurm/beery-a100.yaml
```

Dry runs write job scripts but submit no jobs. The default training profile requests
one A100 on `vision-beery-a100`, QoS `vision-beery-main`, 16 CPUs, 64 GB, and seven days.
The wall-time allocation does not change the update budget. Other retained Beery
and `shared-modern*` profiles provide explicit resource alternatives.

Inside an existing GPU allocation, the direct entry point is:

```bash
.venv/bin/python train.py --config configs/models/raw-gaussian-fourier.yaml \
  --run-dir runs/production/raw-gaussian-fourier-clean-seed1
```

Fresh run directories must be new. SIGUSR1/SIGTERM/SIGINT request a checkpoint after
the current update; Slurm sends SIGUSR1 two minutes before the wall-time limit.
Resume the same run with:

```bash
.venv/bin/python launch_slurm.py \
  --resume runs/production/raw-gaussian-fourier-clean-seed1/checkpoints/last.pt \
  --profile configs/slurm/beery-a100.yaml
```

Resume restores model, AdamW, EMA, CPU/CUDA RNG states, and deterministic sample
position. If interruption left a newer complete step snapshot before publishing
`last.pt`, loading `last.pt` recovers that snapshot; training repairs the pointer
under its run lock. Step snapshots remain immutable. `best.pt` is selected by
validation and remains distinct from the latest training checkpoint.

Direct `train.py --resume` accepts `--train-dataset`, `--evaluation-dataset`,
`--validation-manifest`, and `--taxonomy-csv` for byte-identical artifact relocation.
It also accepts operational `--num-workers` and `--validation-mode` changes.
Scientific settings come from the checkpoint. Evaluation preparation carries the
latest resolved data paths into the selected older checkpoint.

## Validation and retries

`training.validation_mode` supports `inline` (default) and `async_slurm`. Both use
`validate.py` on immutable completed-step checkpoints, every 20,000 updates. Inline
waits in the training allocation; async submits the configured validation profile
and continues training. The default standalone validation profile uses an A100 and
QoS `vision-beery-free`. Inline validation inherits the training allocation's QoS.

Failed or pending validations retain their checkpoints. Completed validations are
not repeated; concurrent dispatches for one step are serialized. Missing Slurm jobs
can be retried, while scheduler connection failures remain errors. Final selection
requires all 50 scheduled results for the default budget.

```bash
.venv/bin/python validate.py \
  --retry-run runs/production/raw-gaussian-fourier-clean-seed1 \
  --validation-mode async_slurm --num-workers 4
```

Retries accept evaluation-dataset, validation-manifest, and taxonomy relocation
flags, verify identities, and forward the requested worker count. Inline retries
need an allocated GPU. Diagnostic options (`--device cpu`, `--sample-limit`, and
`--output`) apply to individual checkpoint validation and are rejected with
`--retry-run`. Pending async retries return before completion; full-evaluation
preparation refuses an incomplete validation schedule.

For a small CPU diagnostic:

```bash
.venv/bin/python validate.py \
  --checkpoint runs/production/raw-gaussian-fourier-clean-seed1/checkpoints/best.pt \
  --device cpu --sample-limit 3 --num-workers 0 \
  --output runs/production/raw-gaussian-fourier-clean-seed1/validation-sample.json
```

Validation also accepts exported EMA weights. Sampled results are explicitly
incomplete. Training, validation, and evaluation log to the configured W&B projects
(defaults: `justinkay/steppy3`, `steppy3-validation`, and `steppy3-results`). Scheduled
validation uses one history per run, with completed-update counts as its metric axis;
diagnostics use separate logging identities.

## Full evaluation

After the complete training budget and successful validation schedule, prepare an
immutable evaluation manifest from the selected EMA checkpoint:

```bash
.venv/bin/python full_evaluate.py prepare \
  --run-dir runs/production/raw-gaussian-fourier-clean-seed1
```

Use the printed manifest path in the launcher:

```text
.venv/bin/python launch_full_evaluation.py --manifest MANIFEST --dry-run
.venv/bin/python launch_full_evaluation.py --manifest MANIFEST
```

Preparation pins separate source-checkpoint and EMA-weights hashes plus normalizers
and dataset identities. The scoring profile permits 16 concurrent study workers
per horizon: up to 64 GPU workers across four horizons, with 147 tasks per horizon.
Scoring, CPU aggregation, and the final summary use QoS `vision-beery-free`.
Each aggregator depends on its scoring array; the summary depends on all aggregators.
Submitted job IDs are recorded in the evaluation directory.

Manual entry points are:

```text
.venv/bin/python full_evaluate.py score --manifest MANIFEST --horizon 1h --study-id STUDY
.venv/bin/python full_evaluate.py aggregate --manifest MANIFEST --horizon 1h
.venv/bin/python full_evaluate.py summarize --manifest MANIFEST
```

Scoring writes per-example compressed CSVs and metadata. Aggregation rejects stale,
missing, duplicate, unexpected, and incomplete cases, including missing zero-case
shards. Each `aggregate-HORIZON.json` contains per-study and split metrics.
`summary.json` verifies all four aggregates and reports all eight group scores and
the two split means. It reports benchmark results without a migration acceptance gate.

## Figure 4

Install the optional plotting dependencies in the maintained environment.

```bash
.venv/bin/python -m pip install -r environment/visualization-requirements.txt
```

The renderer evaluates current EMA weights at seven context limits from one to
64 observations. It compares them with supplied MoveFormer measurements on the
same 40,000 validation cases, checking case identities and no-move denominators.
It reports equal study means within each horizon and split, with paired whole-study
bootstrap intervals. The baboon example uses current compiled observations and
checks the supplied MoveFormer history and geometry before plotting both models.
Probability maps use local coordinates without a terrain background.

```bash
.venv/bin/python -m visualizations.fig4.plot_fig4 \
  --checkpoint runs/production/raw-gaussian-fourier-clean-20261216-seed1/checkpoints/step_160000.pt \
  --moveformer-scores ../steppy2-sandbox/visualizations/data/raw-gaussian-fourier-all-context-20260921-c512-s4/log-context-steps/moveformer_full \
  --example-cases ../steppy2-sandbox/reports/baboon-sharpening-search-20260921/regions.parquet \
  --moveformer-maps ../steppy2-sandbox/reports/baboon-sharpening-search-20260921/verification/moveformer_maps.npz \
  --output artifacts/fig4 --num-workers 4
```

These external paths supply data only. The renderer imports maintained STEPPY code.
Run the complete figure in a CUDA allocation. For a bounded diagnostic, add
`--device cpu --sample-limit 2` and choose a separate output directory. Diagnostics
are labeled in both the figure and metadata. Outputs include PNG/PDF figures,
per-case scores, a summary, probability maps, and input/checkpoint/source hashes.
Generated outputs stay outside Git.
