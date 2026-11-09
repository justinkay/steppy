# Migration progress

Branch: `migration/raw-gaussian-fourier`; base `462077c7338d852657f1de5ed5d49bf3f220f4ec`. Existing specification and `.gitignore` changes preserved. No historical source, run, or compiled dataset was modified.

Completed:

- Stages 1–3: verified all 70 frozen source files, 147-study manifests, 1,323 training arrays and 2,499 evaluation arrays; preserved preparation/reporting code; implemented the 28,677,376-parameter canonical model and raw loader. Trained EMA imported strictly. All 5,780,416 no-move case identities and positive study denominators verified using consolidated benchmark manifest `main_results__f540b794931b21d8.json` (the earlier planner manifest omits a repaired 1d sea-lion run).
- Stages 4–5: implemented strict configuration, ordinary initialization, AdamW/EMA, atomic save/resume, logging, shared inline/async validator, locked selection, retries and retention, pinned full-evaluation weights, shard integrity checks, normalization and acceptance gates, and Slurm launchers.
- Stage 6: removed replaced runtime modules, old model presets/tests and obsolete visualization callers. Preparation helpers and their imports are retained separately. Older local cohort manifests remain inert reference evidence. Cleanup passed automatic review after the specification's explicit scope and unchanged Git-tracked targets were checked.
- Stage 7: built `.venv` with the tested direct dependencies and pinned MoveBench revision `16b634e1c1e02eaef0b0e690f676e0cfbf14fcb9`; CPU equivalence and production-shape GPU smoke passed. Dependency lock and final documentation are being finalized.

Actual verification:

- `bash reference/python.sh -m scripts.capture_reference`: passed all source/data hashes and array schemas. See `reference_results/artifact-verification.json`.
- `bash reference/python.sh -m scripts.export_normalizers --benchmark-manifest ../movebench/results/bench/manifests/main_results__f540b794931b21d8.json --results-root ../movebench/results/bench`: all eight groups verified. See `reference_results/normalizers-verification.json`.
- `bash reference/python.sh -m scripts.compare_reference`: three seeded training batches (indices 0, 1, 20000) matched exactly; 24 cases spanning all horizons/splits and 2–512 observations matched exactly in logits, probabilities, NLL and energy.
- `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.compare_reference --report reference_results/isolated-cpu-equivalence.json`: repeated exact comparisons in isolation, including the shared scorer and study-macro aggregation.
- `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q`: **28 passed** (latest complete suite before final formatting). Includes attention forward/backward, padding/causality, strict mapping, target edges, exact CPU save/resume, worker order, both validation modes/retry/retention, pinning and stale/missing/duplicate/zero-case shard checks.
- GPU job `3011092`, NVIDIA L40S, 16 CPUs/64 GB: **smoke passed**, two fresh updates plus one resumed replay (three total optimizer executions), batch 8/context 512/CUDA bfloat16, all 69 active parameter tensors updated, finite gradients, fixed bank unchanged, exact replay, eight diagnostic validation cases. Peak allocated memory 1,687,081,984 bytes. The combined job then failed a comparison-harness assertion caused by computing expected softmax on CPU versus CUDA (difference 1.78e-15); no model mismatch or tolerance relaxation occurred.
- GPU comparison-only job `3011098`: **completed 0:0**, all 24 cases exactly equal on the same L40S backend, including shared scorer and aggregation. See `reference_results/cuda-equivalence.json` and `gpu-smoke.json`. No additional training updates.
- `.venv/bin/python -m pip check`: passed after adding MoveBench's declared scipy/tqdm/webdataset requirements at the comparison environment's versions.
- Training and full-evaluation launcher dry runs passed; full evaluation explicitly displays **16 workers per horizon, 64 potential GPU workers total**. No production jobs submitted.

External generated artifacts: `artifacts/reference-ema.pt` (SHA-256 `0321e1bcf50d4ba9cf4791e5a1778509776756406e94b2a06256ec0e66b30847`), CPU/CUDA fixtures, full normalizers, and `artifacts/reference-evaluation/manifest.json`. Full source checkpoint identity remains `745d8b664daecd9ad525d9a9d8a8552e1101695fbbf380dda46a5426b1059b66`.

Unresolved / not run: full 40,000-case imported-EMA fixed-v5 qualification; A100-specific qualification (the authorized smoke used L40S); real async Slurm full-cohort validation (dispatch/lifecycle covered by focused tests); stage 8 fresh 1M-update training and 5.8M-case evaluation. No implementation blocker currently identified. Do not infer production-launch authorization from this note.

Next concrete step: finish dependency/source records and operations documentation, format the maintained source, run the final focused suite and CLI checks, and commit the implementation increments. Then hand off the exact qualification and production commands.
