# Gaussian Fourier operations

Work from `/data/vision/beery/scratch/justin/steppy2`. The supported preset is `configs/models/raw-gaussian-fourier.yaml`: seed 1, ordinary PyTorch initialization, batch 8, context 512, CUDA bfloat16, constant AdamW learning rate 2.5e-5, EMA 0.999, 1,000,000 completed updates, and inline validation every 20,000 updates. The persistent Gaussian bank uses its own seed 1 and sigma 4. No historical starting weights are needed.

Stages 1–7 are implemented. Full fixed-v5 qualification, the fresh production run, and its complete benchmark evaluation remain separate work. The current execution ran only the bounded GPU smoke and representative comparisons. Read `docs/migration-progress.md` for actual outcomes and `docs/migration-spec.md` for the scientific contract.

## Setup and external artifacts

The dedicated `.venv` uses Python 3.11 and isolated site-packages. `environment/requirements.txt` lists direct requirements; `environment/requirements.lock` locks only this environment and its necessary transitive dependencies. MoveBench is installed from a local copy of revision `16b634e1c1e02eaef0b0e690f676e0cfbf14fcb9`, without changing the shared checkout. `movebench.lock.json` records verified geometry/trajectory/metric source hashes. The new environment does not require the comparison environment's LD_LIBRARY_PATH or libjpeg preload.

```bash
cd /data/vision/beery/scratch/justin/steppy2
bash scripts/setup_environment.sh
.venv/bin/python -m pip check
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

An alternative Python 3.11 interpreter and MoveBench checkout can be supplied as the two setup-script arguments. The reference-only environment remains available through `bash reference/python.sh`. Preparation/reference tools use that original environment; the maintained runtime never imports those tools.

The preset explicitly locates the read-only compiled training/evaluation artifacts and v5 manifest in `../steppy2-sandbox`. All relative configuration paths resolve against this repository root. Large generated files are excluded from Git. The current external outputs are:

- `artifacts/reference-ema.pt`: strict trained-EMA conversion, not a resume checkpoint.
- `artifacts/full_evaluation_normalizers.json`: exact full-cohort no-move study denominators and case hashes; distinct from validation normalizers.
- `artifacts/reference-fixture-cpu.pt` and `artifacts/reference-fixture-cuda.pt`: representative frozen outputs, not training inputs.
- `artifacts/reference-evaluation/manifest.json`: immutable reference-import evaluation pin; it does not fabricate a new training run or new validation result.

Rebuild provenance and imported artifacts if needed, in this order:

```bash
bash reference/python.sh -m scripts.capture_reference
bash reference/python.sh -m scripts.export_normalizers \
  --benchmark-manifest ../movebench/results/bench/manifests/main_results__f540b794931b21d8.json \
  --results-root ../movebench/results/bench
.venv/bin/python -m scripts.import_reference \
  --checkpoint ../steppy2-sandbox/runs/slurm/raw-gaussian-fourier-all-context-20260921-c512-s4/full_evaluation/launch-step_180000/best.pt
.venv/bin/python -m scripts.export_reference_scores \
  --historical-full-evaluation ../steppy2-sandbox/runs/slurm/raw-gaussian-fourier-all-context-20260921-c512-s4/full_evaluation
```

The importer checks the historical checkpoint hash and all tensor mappings. Reusing an existing output requires identical config, taxonomy, source checkpoint and model tensors; it does not overwrite a different artifact. Full normalizers were checked against every compiled case and all eight historical coverage totals. The consolidated benchmark manifest includes the repaired 1-day sea-lion result omitted by the older planner manifest.

## Preparing training data

Use the unthinned, expanded training CSVs and a complete MoveBench release. Inputs
must already express timestamps in UTC; original source timezone conversion belongs
upstream. Preparation keeps the existing longitude-based solar-time features.

```bash
.venv/bin/python -m scripts.prepare_dataset \
  --csv-dir /archive/vision/beery/movebench/movebench-all-train-csvs \
  --studies /archive/vision/beery/movebench/releases/1.0.0/studies \
  --output artifacts/production-clean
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

Preparation and auditing live in this one script. It uses the maintained environment
and requires no `reference/` or sandbox preparation code. It does not replace the
training preset's pinned artifacts.

## Production qualification (prepared, not launched)

The smoke already passed on L40S. To qualify the initial A100 production allocation, run these commands and review their outputs before launching training:

```bash
mkdir -p runs/launches
sbatch --nodelist='beery-a100-[1-2]' scripts/gpu_smoke.slurm
sbatch scripts/qualify_reference.slurm
```

The first job performs two updates plus one exact resume replay, eight diagnostic validation cases, and a 24-case frozen/current comparison. It never starts the production loop. The second job scores all 40,000 pinned v5 cases using imported EMA and writes `runs/qualification/reference-v5.json` and `qualification.json`. Its initial comparison target is `atol=1e-5, rtol=1e-5` against `0.6550458922057623`; discrepancies require investigation, not automatic relaxation. This is fixed validation, not the 5.8M-case full benchmark. The scripts do not chain into production training.

For a small additional diagnostic inside an existing GPU allocation:

```bash
.venv/bin/python validate.py --checkpoint artifacts/reference-ema.pt \
  --sample-limit 3 --output runs/qualification/reference-sample.json
```

A sampled result is explicitly incomplete and cannot select a checkpoint. Complete selectable validation and benchmark scoring require CUDA bfloat16. CPU diagnostics are available with `--device cpu --sample-limit N`; focused numerical comparisons use `python -m scripts.compare_reference` in `.venv`. The frozen fixture exporter lives at `reference/export_fixture.py`; its full invocation is in `scripts/gpu_smoke.slurm` (use `--device cpu` and the CPU output filename for CPU capture).

## Fresh production run and resumption

Only execute the submission command on an explicit production-launch instruction, after qualification. It starts the full configured 1M-update budget; there is no automatic early stopping.

```bash
.venv/bin/python launch_slurm.py \
  --config configs/models/raw-gaussian-fourier.yaml \
  --run-dir runs/production/raw-gaussian-fourier-seed1 \
  --profile configs/slurm/beery-a100.yaml --dry-run

.venv/bin/python launch_slurm.py \
  --config configs/models/raw-gaussian-fourier.yaml \
  --run-dir runs/production/raw-gaussian-fourier-seed1 \
  --profile configs/slurm/beery-a100.yaml
```

The profile requests one A100, 16 CPUs, 64 GB, seven days, OMP threads 4 and OpenBLAS threads 1. Seven days is a wall-time allocation, not a stopping budget. In an existing GPU allocation the direct entry point is:

```bash
.venv/bin/python train.py --config configs/models/raw-gaussian-fourier.yaml \
  --run-dir runs/production/raw-gaussian-fourier-seed1
```

The run directory must be new. SIGUSR1/SIGTERM/SIGINT request a checkpoint after the current update. Slurm sends SIGUSR1 two minutes before the wall-time limit. Resume without changing the scientific configuration:

```bash
.venv/bin/python launch_slurm.py \
  --resume runs/production/raw-gaussian-fourier-seed1/checkpoints/last.pt \
  --profile configs/slurm/beery-a100.yaml
```

Raw model state, AdamW, EMA and Torch CPU/CUDA RNG states are restored. The next deterministic sample index is the saved completed-update count. A private DataLoader generator isolates iterator construction from dropout RNG; worker RNG is not used to select examples. Both CPU and GPU interrupted/uninterrupted checks matched exactly. `last.pt` is never a replacement for validation-selected `best.pt`.

## Validation modes and retries

`training.validation_mode` accepts `inline` (preset default) or `async_slurm`. Both invoke `validate.py` against the same immutable completed-step checkpoint and frozen cohort. Inline waits in the training allocation; async submits the configured A100 validation profile and continues. Separate validation jobs use QoS `vision-beery-free`, including `scripts/qualify_reference.slurm`. Inline validation inherits the training allocation's QoS (`vision-beery-main` with the default training profile). Failed validations retain their checkpoints; successes are never repeated on resume. Out-of-order completions select by `(normalized study-macro energy, step)` under a lock. The final selection requires all 50 scheduled results.

Set async mode in an explicit config before a fresh launch, or make the recorded operational change on resume:

```bash
.venv/bin/python launch_slurm.py \
  --resume runs/production/raw-gaussian-fourier-seed1/checkpoints/last.pt \
  --validation-mode async_slurm

.venv/bin/python validate.py \
  --retry-run runs/production/raw-gaussian-fourier-seed1 \
  --validation-mode async_slurm
```

Run retries where `.venv` and Slurm are available; inline retries require an allocated GPU. Pending async submissions return provisionally, and evaluation preparation refuses an incomplete schedule. New training/validation/full-evaluation W&B identities log to `justinkay/steppy3`, `steppy3-validation`, and `steppy3-results`; historical tracking IDs are never reused.

Direct resume supports explicit dataset/manifest/taxonomy path relocation flags and verifies unchanged identities. It does not accept scientific overrides. Validators receive the currently resolved paths explicitly, with the same identity checks. Operational worker-count changes are available on direct resume and evaluation; batch size, context length, optimizer recipe and training precision remain fixed in the reference preset.

## Full evaluation after completed production training (not launched)

Preparation requires the complete training budget and successful validation schedule. It pins the actual selected checkpoint, exports EMA-only weights, and records separate source-checkpoint and weights-artifact hashes. All workers read that immutable artifact. Per-study CSV shards and their metadata include exact case hashes and score-file hashes; aggregation rejects stale, missing, duplicate, unexpected or incomplete cases, including required zero-case shards.

```bash
.venv/bin/python full_evaluate.py prepare \
  --run-dir runs/production/raw-gaussian-fourier-seed1

.venv/bin/python launch_full_evaluation.py \
  --run-dir runs/production/raw-gaussian-fourier-seed1 --dry-run

.venv/bin/python launch_full_evaluation.py \
  --run-dir runs/production/raw-gaussian-fourier-seed1
```

Full-evaluation scoring, CPU aggregation, and acceptance assessment default to QoS `vision-beery-free` on partition `vision-beery`. There are 147 study tasks per horizon and a cap of 16 concurrent workers **per horizon**, allowing **64 simultaneous GPU workers** across four horizons. Aggregators depend on successful completion of their arrays; acceptance assessment depends on every aggregator. The launcher records submitted job IDs. No automatic relaunch or alternative seed is performed on a failed performance gate.

The prepared manifest path is printed by `prepare`; use that literal path for manual shards:

```text
.venv/bin/python full_evaluate.py score --manifest MANIFEST --horizon 1h --study-id STUDY
.venv/bin/python full_evaluate.py aggregate --manifest MANIFEST --horizon 1h
.venv/bin/python full_evaluate.py assess --manifest MANIFEST
```

`acceptance.json` reports all eight group scores, split means, case coverage, and per-study changes against the verified historical summaries. A passing performance reproduction requires the fresh seed-1 reference recipe and complete selection: each split mean at most 1% worse and each horizon/split at most 2% worse, with identical coverage. Imported historical weights cannot satisfy the fresh-run criterion. No significance thresholds are applied to individual studies.
