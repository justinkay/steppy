# Steppy2 Gaussian Fourier model migration specification

Status: agreed migration direction with execution guidance. Updated 9 November 2026 for ordinary random initialization, both validation modes, and proportionate verification. Implementation has not started.

The objective is a smaller, understandable codebase that can train and evaluate a model with the same effective architecture, design, and performance as `raw-gaussian-fourier-all-context-20260921-c512-s4`. The migration will use the existing `steppy2` repository and replace the obsolete model paths with one supported raw-observation model. Existing compiled datasets, geometry calculations, and evaluation definitions will remain the reference.

Direct loading of historical checkpoints is not a requirement. A separate conversion tool will transfer trained reference weights for verification. Normal training starts from seeded random initialization and does not require historical initial-weight files. The production trainer will support one current configuration and checkpoint schema.

The agreed training budget is 1,000,000 optimizer updates, with no new stopping policy and no repeated-seed requirement. Use ordinary seeded PyTorch initialization for trainable layers. Support inline and async Slurm validation, with inline as this model's default to match the named reference run. The accepted performance margins are defined below. Writing this specification does not start implementation or launch experiments.

## Purpose and completion criteria

The migration has three independent completion criteria:

1. **Implementation equivalence.** With mapped weights and identical inputs, the cleaned model agrees with the frozen reference on predictions, losses, and scoring within defined numerical tolerances. Focused backward checks cover custom attention; integration checks establish correct training, EMA, and resumption. An identical old/new stochastic training trajectory is not required.
2. **Experiment equivalence.** The data population, sampling, target eligibility, supervision, optimization, validation cadence/selection, and evaluation cohorts match the reference recipe. Ordinary initialization of the cleaned layers is an intentional permitted difference, including its standard weight scales and random-number consumption. Validation job placement is configurable.
3. **Performance reproduction.** A fresh training run meets an agreed performance criterion on the full evaluation dataset. Passing implementation tests alone does not establish this result.

The repository must also support an ordinary complete run: launch training, save and resume checkpoints, perform fixed validation, select the best EMA checkpoint, score the full evaluation cohort, and aggregate results. Removing unused code must not remove these capabilities.

Exact historical training trajectories are not required. Short implementation comparisons use identical weights and random state in the existing software environment to isolate code differences. The substantial training run uses ordinary seeded random initialization. Reproducing the old experiment's initial tensor values is a useful optional diagnostic, not a production dependency.

## Decisions and scope

### Established direction

| Decision | Specification |
| --- | --- |
| Repository | Continue in `steppy2`; preserve Git history and use a dedicated implementation branch. |
| Supported model | One raw-observation transformer with Gaussian Fourier grid decoding. |
| Legacy checkpoints | No direct compatibility requirement. Import reference weights through an explicit offline tool. |
| Legacy configuration and CLI | No compatibility requirement. Unsupported fields and old modes must not be silently accepted. |
| Geometry | Preserve the existing WGS84 and local AEQD implementation and conventions. No geometry rewrite is planned. |
| Initial environment | Use the existing `movebench2` environment to compare old and new implementations. |
| Maintained environment | Build a dedicated environment with the tested direct dependencies after equivalence is established. |
| Reference source | Preserve the sandbox and frozen experiment as reference material. New production runs use new run directories and tracking IDs. |
| Preparation reference | Retain the existing preparation code separately for reference, including helpers it depends on. Keep old model logic out of the new training runtime. |
| Training budget | 1,000,000 completed optimizer updates. |
| Stopping policy | No automatic early stopping or new performance-based stopping rule. |
| Repeated seeds | Not required; one fresh seed-1 run is the performance acceptance run. |
| Timing tolerance | Make the reference multiplier configurable, with default `data.target_time_tolerance_factor: 2.0`. |
| Trainable-weight initialization | Ordinary seeded PyTorch defaults for the cleaned layers; no old-scale override or historical starting weights. |
| Validation execution | Support `inline` and `async_slurm`; default to `inline` for this model. |
| Performance acceptance | At most 1% relative degradation in each split aggregate and 2% in each horizon/split, with identical full-evaluation coverage. |

The implementation choices below make the recommendations concrete. They describe the proposed first version; they are not a commitment to support additional model families later.

### Required behavior versus reproduction details

Preserve the effective model computation, data/target definitions, loss and optimizer recipe, EMA, selection metric, and evaluation coverage. These determine which task is learned and how success is measured. Reference-only details must not become permanent runtime machinery merely because they existed in the old experiment.

| Detail | Required treatment |
| --- | --- |
| Historical initial tensors, seven-input initialization scale, constructor/RNG replay | Omit. Use standard seeded initialization of the actual cleaned modules. |
| Gaussian frequency bank, bandwidth, coordinate mapping, and attention masks | Preserve. These define the model's fixed features and computation. |
| Identical old/new dropout draws and multi-update training trajectories | Not an acceptance gate. Use matched weights for focused computation checks and verify the cleaned trainer's own resumption. |
| Full 5.8M-case evaluation of imported reference weights before fresh training | Optional diagnostic. Use representative comparisons and fixed-validation integration first. Full evaluation of the newly trained model remains required. |
| Exact worker count, evaluation batch size, GPU model, or queue | Operational defaults, not permanent model requirements. Keep the training batch size and specified numerical precision; record resource changes and check numerical behavior. |
| Preparation reference | Preserve the code and provenance. A new maintained dataset compiler is outside scope. |

### Required first version

- Train the reference model on the verified 147-study training artifact.
- Resume runs created by the cleaned trainer, including optimizer, EMA, sampling position, and random-number state.
- Validate on the frozen v5 selection manifest at the reference cadence.
- Select the best EMA checkpoint using normalized study-macro energy.
- Evaluate all eligible examples at 1h, 12h, 1d, and 7d for `test_temporal` and `test_individual`.
- Produce per-example scores, per-study summaries, aggregate scores, and their provenance.
- Log ordinary training, validation, and full-evaluation metrics to the existing W&B projects.
- Provide direct Python entry points and thin Slurm launchers.
- Provide CPU equivalence tests and a production-shape GPU smoke workflow.

### Excluded from the first version

Alternative observation encoders, step-token models, movement mixture heads, point-regression heads, MoveFormer heads, ablations, horizon or study specialists, automated hyperparameter sweeps, fine-tuning, and paper-figure generation are outside the initial runtime.

The first version will consume existing compiled artifacts. Keep the existing preparation code as a separate reference snapshot with its source identity and environment/invocation notes. Regenerating datasets and maintaining a new preparation API are outside the initial migration. Reference preparation code must not be imported by the model, trainer, or ordinary evaluator.

### Operational tooling that stays

The term experiment orchestration must not be used as a blanket removal category. The following distinctions govern implementation:

| Mechanism | Treatment |
| --- | --- |
| Launch one configured training run | Keep. |
| Checkpoint saving and interrupted-run resumption | Keep. |
| Periodic validation and best-checkpoint selection | Keep both inline and async Slurm execution, sharing one validator; default to inline at the reference update cadence. |
| Full-evaluation arrays over studies and horizons | Keep. |
| Aggregation after successful scoring workers | Keep. |
| Metrics, run configuration, dataset hashes, checkpoint hashes | Keep. |
| Generating families of bandwidth, width, ablation, or specialist runs | Omit. |
| Experiment-group registries such as `runs.json` and old W&B-ID mappings | Omit. |
| Group-specific cancellation, finalization, and table-refresh scripts | Omit. |
| Launch wrappers tied to a frozen source directory or marker files | Replace with normal entry points and verification; retain any necessary behavior they contained. |

For example, the old `run_train.py` wrapper loads a saved initial backbone, selects a Slurm-array row, checks launch artifacts, and restores historical tracking IDs. Preserve the trained-weight conversion and artifact-verification capability needed to test the port. The saved starting backbone, experiment registry, and historical tracking behavior are not production requirements.

## Reference sources and artifacts

Use the frozen experiment source, not the sandbox's current top-level `steppy/` files. The latter do not contain the exact Gaussian Fourier implementation used by this run.

Paths below are relative to this document. They identify existing evidence in the shared workspace; production code must not hardcode these paths.

| Reference | Location |
| --- | --- |
| Resolved production configuration | [config.json](../../steppy2-sandbox/runs/slurm/raw-gaussian-fourier-all-context-20260921-c512-s4/config.json) |
| Frozen source | [source directory](../../steppy2-sandbox/runs/experiments/raw-gaussian-fourier-all-context-20260921-c512/source) |
| Source integrity record | [source-hashes.json](../../steppy2-sandbox/runs/experiments/raw-gaussian-fourier-all-context-20260921-c512/source-hashes.json) |
| Original preset | [sigma-4.yaml](../../steppy2-sandbox/runs/experiments/raw-gaussian-fourier-all-context-20260921-c512/sigma-4.yaml) |
| Initialization wrapper | [run_train.py](../../steppy2-sandbox/runs/experiments/raw-gaussian-fourier-all-context-20260921-c512/run_train.py) |
| Experiment audit | [audit.json](../../steppy2-sandbox/runs/experiments/raw-gaussian-fourier-all-context-20260921-c512/audit.json) |
| Selected checkpoint record | [selection.json](../../steppy2-sandbox/runs/slurm/raw-gaussian-fourier-all-context-20260921-c512-s4/full_evaluation/launch-step_180000/selection.json) |
| Selected fixed-validation result | [step_180000.json](../../steppy2-sandbox/runs/slurm/raw-gaussian-fourier-all-context-20260921-c512-s4/validation/step_180000.json) |
| Historical stop record | [stopped-by-user.json](../../steppy2-sandbox/runs/slurm/raw-gaussian-fourier-all-context-20260921-c512-s4/stopped-by-user.json) |

### Immutable reference identities

| Artifact | SHA-256 |
| --- | --- |
| Training dataset manifest | `2b96d6b990e939d5d3fb5b41837b1a9756ef4f5b263b0c3b329be4366b99e753` |
| Evaluation dataset manifest | `5d673848531bbb2c3e223d2352dece025527899125518c50817c0b895597af39` |
| Fixed validation v5 manifest | `e79e8e8b4134a13ac13da05c810a51081fb09c57270970fa68b41bfce8809bff` |
| Taxonomy CSV | `91fbd4f3ca73acfa7046aa50707069f07d26a754f388d40e1e5db455604c5660` |
| Saved initial backbone artifact, optional diagnostic only | `d4ee14d5b6c0e653bb23f080c38ac58b763b06a209803ea1b6e48562e0fd42cf` |
| Selected trained checkpoint | `745d8b664daecd9ad525d9a9d8a8552e1101695fbbf380dda46a5426b1059b66` |

The selected checkpoint is step 180,000 and evaluation uses its EMA state. Its complete checkpoint file is approximately 459 MB. The saved initial backbone artifact is approximately 145 MB and can remain in the sandbox; the cleaned trainer does not require it. Neither needs to be committed to Git.

The verified data locations are:

```text
../steppy2-sandbox/data/compiled/movebench-all-train-20min-20260908
../steppy2-sandbox/data/compiled/movebench-evaluation-20260913-all-studies
../steppy2-sandbox/manifests/fixed_validation_v5.json
```

The training artifact contains 20,628,561 stored rows and approximately 1.23 GiB of arrays. The evaluation artifact contains 2,821,404 stored rows and approximately 0.19 GiB of arrays. A stored observation may participate in several forecast cases, so these row counts differ from the full-evaluation case count.

Saved configurations contain absolute paths under the former `steppy2` location. Resolve locations explicitly at the configuration/import boundary. Do not modify the historical run or add broad path-rewriting heuristics to the model.

The compiled dataset format is version 2, compiled study format is version 1, and the selected fixed-validation manifest has schema version 5. Supporting these actual artifacts is a current input requirement, not a reason to support every historical artifact version.

During reference capture, verify study manifests and array files against the hashes recorded in the compiled artifacts using the existing validation tooling. This is an artifact verification step, not a requirement to rehash all arrays on every batch or worker startup.

## Architecture contract

```mermaid
flowchart LR
    A[Stored observations] --> B[Four calendar features per observation]
    C[Taxonomy scale and horizon] --> D[Three prefix tokens]
    A --> E[Local positions and elapsed times]
    E --> F[Spatial and temporal RoPE]
    B --> G[Four transformer layers]
    D --> G
    F --> G
    G --> H[Hidden states at forecast origins]
    H --> I[Gaussian Fourier grid decoder]
    I --> J[101 by 101 logits]
```

### Observation and prefix encoding

The canonical model consumes four calendar features per stored observation, in this order:

1. Sine of local solar hour.
2. Cosine of local solar hour.
3. Sine of day of year.
4. Cosine of day of year.

Use the calendar arrays in the compiled artifact. The existing preparation computes local solar time using longitude and uses a 365.25-day period for the calendar features. Replacing these with UTC clock features, a different calendar period, or features of the target timestamp would change the inputs.

Project these four features through an affine `Linear(4, 768)`. There is no additional input MLP, activation, observation type embedding, learned step-index embedding, or separate forecast-query token. The observation hidden state at each selected origin provides the forecast query.

The sequence begins with three learned, conditioned prefix tokens, in this order:

| Prefix | Content |
| --- | --- |
| Taxonomy | Existing hierarchical taxonomy embedding plus its token-type embedding. |
| Spatial scale | Affine projection of log meters per pixel plus its token-type embedding. |
| Horizon | Affine projection of log requested horizon in hours plus its token-type embedding. |

Taxonomy must preserve seven ranks, the existing known-rank mask and mean, the depth embedding, and `LayerNorm(128) -> Linear(128, 768)`. The reference vocabulary has 261 nodes including padding. Preserve the node-to-ID mapping, not just the number of nodes. The new prefix type table has three rows.

Do not fold active prefix embeddings into projection biases during the first migration. Although such a change can preserve a forward function, it changes the parameterization seen by AdamW.

### Transformer and attention

| Setting | Required reference value |
| --- | --- |
| Maximum stored-observation context | 512 |
| Width | 768 |
| Layers | 4 |
| Attention heads | 12 |
| Head width | 64 |
| Feed-forward width | 3072 |
| Activation | GELU |
| Dropout | 0.1, at the same attention and residual/feed-forward sites as the reference |
| Layer normalization | Pre-norm, plus final encoder norm; preserve reference epsilon and affine parameters |
| QKV and output projections | Preserve reference biases and tensor orientation |

Prefix tokens can attend to all three prefix tokens. They cannot attend to observations. An observation can attend to all prefix tokens, itself, and earlier observations, but not future observations. Right padding must not influence any real query. Do not change padding or attention packing while establishing initial numerical equivalence.

Use fixed axial rotary position encoding with base 10,000. Each head allocates 24 dimensions to x, 24 to y, and 16 to time. Retain the reference pair ordering, spatial frequency schedule, and separate temporal schedule. Do not substitute a library's default rotary schedule without verifying equality.

Observation positions are local east/north coordinates in meters, anchored at the first stored observation in the sampled context. They are divided by the reference meters-per-pixel scale before entering spatial RoPE. Elapsed times are measured from the same first observation and divided by the requested horizon for temporal RoPE.

Preserve the reference operation order: subtract timestamps as integers, form elapsed hours, convert the model's coordinates/times to float32, and normalize using the stored float32 log-scale/log-horizon features as the reference does. Algebraically equivalent rearrangements can round differently.

Attention to observation keys uses rotated queries and keys. Attention to prefix keys uses unrotated queries and keys. Merely assigning zero position to a prefix key is insufficient because the query would still be rotated. If the reference's concatenated-QK implementation is retained, keep the scale `64 ** -0.5`, rather than allowing the doubled internal width to determine it. Both blocks participate in one softmax.

Compute rotary angles in float32 outside autocast, then apply the reference casts to the query/key dtype. Preserve the reference residual and dropout ordering.

### Gaussian Fourier decoder

The grid has 101 rows and 101 columns, ordered row-major with north at the top and east to the right. Grid-center coordinates initially range from -1 to 1 and are mapped to the unit square by `(xy + 1) / 2`.

The decoder is:

```text
B = 4 * randn(256, 2), using a dedicated generator with seed 1
phase(v) = 2 * pi * v @ B.T
features(v) = concatenate(sin(phase(v)), cos(phase(v)))
cell_embedding(v) = Linear(128, 128, bias=False)(GELU(Linear(512, 128)(features(v))))
query_embedding(h) = Linear(768, 128)(h)
logit(h, v) = dot(query_embedding(h), cell_embedding(v))
```

There is no appended raw coordinate, frequency truncation, learned frequency bank, dot-product temperature, division by square root of 128, or mask that removes grid corners. The categorical distribution covers all 10,201 grid cells.

The frequency bank is a persistent fixed buffer. Restore it from the weights artifact/checkpoint, and derive Fourier features from the restored bank. Compute phases in float32 outside autocast. EMA must copy fixed buffers exactly.

### Effective architecture and parameter mapping

The source has 28,683,520 parameters. The canonical cleaned parameterization has 28,677,376 for the same taxonomy and dimensions. The difference is exclusively:

- Remove three always-zero input columns from the observation projection: 2,304 parameters.
- Remove five unused rows from the token-type embedding table: 3,840 parameters.

The importer maps the observation weight to `old_weight[:, 3:7]`, copies its bias, and maps old prefix type rows `[0, 1, 7]` into new rows `[0, 1, 2]`. All other active tensors retain their values, subject only to explicit name/layout mapping.

This is the same effective architecture. For fresh training, use the standard initialization of the actual four-input layer. The resulting initialization scale differs from the historical seven-input layer; this is an explicit, accepted simplification. Loading mapped weights for computation tests is independent of that fresh-initialization choice.

## Data and supervision contract

### Sampling

Training is indexed by completed global optimizer steps, rather than by epochs. The first update consumes sample index 0. For global sample index `s`, construct the reference Python random stream from `f"{seed}:{s}"`.

For each batch:

1. Draw one horizon from the continuous distribution on `[1/3, 168]` hours with power 1.25. Preserve the existing inverse-CDF implementation and conversion to integer nanoseconds.
2. Sample a study with proposal weight `stored_row_count ** 0.6`, and a terminal row uniformly from that study's stored rows.
3. Reject invalid terminal targets, preserving the reference random-draw order. Do not prefilter candidate counts or replace the rejection sampler during the initial port.
4. Reject duplicate accepted `(study, terminal row)` identities within the batch. Overlap among their history windows and supervised queries remains allowed.
5. Continue until the batch has eight accepted windows.

The horizon is shared by all eight windows. The actual accepted study distribution includes the effects of validity rejection; it is not simply a normalized vector of row-count powers.

### Context construction

For terminal row `r`, choose:

```text
begin = max(individual_start[r], r - 512 + 1)
context_rows = begin through r, inclusive
```

Use every stored row in that interval. Do not thin observations to horizon intervals or stop the context at burst boundaries. Short histories remain shorter than 512 and are padded when collated.

At training time, query every eligible origin in this context, including the terminal origin. A query sees only the prefix and observations up to its own position in the common window. Do not rebuild a separate 512-observation history for each query. A training target may lie after the terminal observation; labels do not become input tokens.

At evaluation time, use the same context rule but supervise and score only the selected terminal origin. There is no need for a generic `loss_last_n` runtime option.

The evaluation split selects forecast origins; it does not filter the stored history to that split. Preserve earlier observations available in the compiled context arrays. Select taxonomy from the same row as the reference: the earliest valid query in a training window, and the terminal origin for an evaluation example.

### Target eligibility

An **origin** is the observation from which a forecast is made. A **burst** is a contiguous segment of one individual's observations, with boundaries recorded by preparation using its fitted time-gap rule. The first row of a burst has no preceding observation within that burst. The reference excludes it as a forecast origin because eligibility includes an incoming-bearing check using the immediately preceding row.

For example, if observations A, B, and C form a burst, A can appear in the history used to forecast from B or C, but A is not itself a supervised origin. This is not a rule to discard the first token of every sampled context: a window may begin midway through a burst, and its first token may still be an eligible query.

Retain the reference `_continuous_record`, `_future_index`, and nearest-time semantics:

- Exclude an origin at the first row of its burst.
- Search subsequent observations within the origin's burst for the timestamp nearest to origin time plus requested horizon.
- Preserve ties: prefer the later timestamp, then the later row index.
- Require `factor * abs(actual_duration - requested_duration) <= requested_duration`, with reference factor `2.0`.
- Require finite, strictly positive displacement no greater than the study/horizon support.
- Preserve the incoming and outgoing bearing finiteness checks.

These conditions define the population being learned and evaluated. They remain necessary even though explicit movement features are absent from the model input. Allowing stationary targets, crossing burst boundaries for target lookup, or removing the incoming-validity checks is an experimental change.

Expose the timing multiplier as `data.target_time_tolerance_factor`, default `2.0`, and require a finite, strictly positive value. The accepted duration is within `requested_duration / factor` of the requested duration, inclusively. At factor 2, a 1-hour request accepts 30–90 minutes; factor 4 narrows this to 45–75 minutes; factor 1 allows a deviation up to one requested horizon, subject to the separate future-observation rule. Larger factors are stricter. This is a timestamp tolerance, separate from spatial support or the burst-gap threshold.

This setting controls dynamically selected training targets, including all eligible queries in each window. The reference preset fixes it to 2.0. Fixed validation and full evaluation consume their pinned case definitions and retain their recorded reference tolerance of 2.0; changing the training tolerance must not silently refilter those benchmark cohorts. Record both training and cohort eligibility settings in provenance. Use the reference artifact manifest to document the original cohort setting without adding broad old-format inference. Changing the benchmark's tolerance requires explicitly regenerated cohorts, context artifacts where affected, and normalizers with new identities; those results are not directly comparable to the historical table.

### Spatial support and labels

Read fitted support from the compiled artifacts. For continuous horizons, preserve interpolation in log horizon and log support, including the reference behavior at exact anchors. The training artifact records 20 support horizons derived from 17 geometric anchors plus the named evaluation horizons, with duplicates removed.

For support radius `R`, grid spacing is `p = 2 * R / 100` meters per pixel. Map the target into a WGS84 AEQD frame anchored at its forecast origin, giving east/north displacement `(x, y)` in meters. Preserve target-cell computation:

```text
row = floor(101 / 2 - y / p)
col = floor(101 / 2 + x / p)
target_cell = row * 101 + col
```

The **history coordinate frame** is the local east/north map used to express all observed positions in one context. Its `(0, 0)` is the first stored observation in that context, and all history positions use one WGS84 AEQD projection anchored there. These positions feed spatial RoPE. A forecast target instead uses an AEQD projection anchored at that query's origin, so the output describes displacement from the observation being forecast from. During all-context training, different queries in one history therefore have different target origins but share the history frame.

Both frames use meters with east/north axes. The difference is where each map is anchored, not a rotation into the animal's heading. Preserve the projection calculations; subtracting two positions in the history frame is not generally an exact replacement for reprojecting the target about its query origin. Keep scale and horizon inputs logarithmic with the reference precision.

### Minimal batch interface

The following is the proposed model-facing contract. Equivalent naming is acceptable if documented consistently. `B` is batch size, `O` is padded observation count, and `Q` is padded query count.

| Field | Shape and representation | Purpose |
| --- | --- | --- |
| `calendar_features` | `[B, O, 4]`, float32 | Observation token content |
| `observation_positions_m` | `[B, O, 2]`, preserve float64 geometry until model conversion | Spatial RoPE coordinates |
| `observation_times_hours` | `[B, O]`, elapsed hours derived after integer subtraction | Temporal RoPE coordinates |
| `observation_lengths` | `[B]`, integer | Padding and diagnostic metadata |
| `taxon_node_ids` | `[B, 7]`, int64 | Taxonomy prefix |
| `log_meters_per_pixel` | `[B, 1]`, float32 | Scale prefix and spatial normalization |
| `log_horizon_hours` | `[B, 1]`, float32 | Horizon prefix and temporal normalization |
| `query_indices` | `[B, Q]`, int64 | Forecast origins within observation tokens |
| `query_mask` | `[B, Q]`, boolean | Valid supervised queries |
| `target_cells` | `[B, Q]`, int64 | Cross-entropy labels |
| `target_xy_m` | `[B, 2]`, float64 for terminal evaluation | Continuous physical endpoint for energy scoring |

Study IDs and origin point IDs must accompany scored examples. Additional query identities may be exposed for equivalence diagnostics without becoming GPU model inputs. The trainer must not transfer unnecessary string metadata or obsolete feature arrays to the GPU.

The model returns grid logits for requested queries. Training loss and evaluation aggregation remain outside the model. The decoder accepts hidden queries directly; the broad historical `DecoderFeatures` container is unnecessary.

### Preparation boundary

Retain the existing compiled artifacts during the initial migration. In particular, the old compiler prunes evaluation context using horizon-linked predecessor traversal. A rewrite of that preparation could change the set of stored observations seen by the new raw-context loader.

The old compiler imports helpers from `steppy/data.py` to determine which historical rows to retain. `_past_index` finds an earlier observation near one requested horizon before an origin; `_continuous_predecessor` walks backward through eligible forecast steps. These functions helped the old step-based preparation retain context. They are not how the new transformer selects its latest 512 stored observations.

Keep those helpers with the preparation reference when removing their old runtime callers. In concrete terms, preserve the compiler and its relevant helper definitions together under `reference/preparation/`, with their source provenance and dependency notes. Any preparation entry point presented as executable must have intact imports into that reference code or neutral utilities, not into removed model classes. Keeping this snapshot does not require maintaining all the old data/model API or rebuilding the dataset during migration.

## Initialization and optimization contract

### Fresh initialization and controlled comparisons

Normal training starts from fresh seeded random weights using the ordinary PyTorch defaults of the actual cleaned modules, with seed 1 for the acceptance run. Initialize a new optimizer and copy the model into EMA before the first update. The production configuration has no required `initial_weights` path, and the trainer does not load `shared-initial-state.pt`.

The historical file contains saved random starting weights used to match experimental variants, rather than a pretrained model. Its provenance runs through the location/time input suite: that suite copied common initial tensors from its control and randomly initialized the new observation projection. The Gaussian experiment reused this backbone and constructed its Gaussian decoder separately. The old file's classifier is not the Gaussian decoder. Recreating that exact sequence is unnecessary for normal training.

Use the following simple initialization behavior:

- Let `Linear(4, 768)` use its normal initialization, including its default bias initialization. Do not override its scale to emulate the removed seven-input layer. The bound changes from about 0.378 to 0.5; this is a known initialization difference, not a change to the model's forward architecture.
- Use standard initialization for the remaining trainable layers and embeddings. If the retained PyTorch encoder constructor naturally clones a layer, its default behavior is acceptable; do not add special cloning or reset logic solely to reproduce old starting tensors or cross-layer correlations.
- Preserve the Gaussian frequency bank's specified dedicated seed, bandwidth, and distribution. This persistent, nontrainable feature bank is part of the decoder definition, distinct from trainable-weight initialization.
- Seed the new run reproducibly and keep the DataLoader's separate generator. No replay of the historical constructor order or special post-construction RNG reset is required. Save the actual random state for resumption and record the initialization scheme as standard PyTorch defaults for the cleaned model.

The same numeric seed need not generate the same tensors after constructors and unused parameters are removed. That is acceptable; this plan targets the same model and training recipe, not an identical historical trajectory.

For short computation tests, load the same mapped active weights into both implementations and use identical inputs with dropout disabled. These tests can use the converted trained checkpoint or a generated small random fixture. A targeted gradient check can use the same controlled setup. Exporting the complete historical step-zero state remains an optional diagnostic if a mismatch calls for it. It is not required for training, resumption, or performance acceptance, and does not justify an additional runtime checkpoint-compatibility mode.

Standard initialization is reasonable for this goal, but identical final scores cannot be inferred from the architecture alone. The single fresh training run and agreed performance gates establish whether the overall migration meets the intended outcome.

### Optimization settings

| Setting | Value |
| --- | --- |
| Seed | 1 |
| Completed optimizer updates | 1,000,000 |
| Automatic early stopping | Disabled |
| Windows per batch | 8 |
| Data workers | 16 |
| Pin memory | Enabled |
| Persistent training workers | Enabled |
| Prefetch factor | 2 |
| Optimizer | AdamW, fused on CUDA |
| Betas and epsilon | Reference PyTorch defaults: `(0.9, 0.999)` and `1e-8` |
| Learning rate | Constant `2.5e-5` |
| Weight decay | `0.01` |
| Weight-decay groups | Preserve the reference treatment of all active trainable parameters, including biases and normalization parameters |
| Gradient clipping | Disabled |
| Warmup and LR decay | Disabled |
| EMA decay | `0.999`, initialized before the first update |
| Gradient accumulation or microbatching | None |
| Training energy loss | None |
| Training precision | CUDA bfloat16 autocast, with specified float32 coordinate/rotary computations |
| Gradient scaling | No new scaler; preserve the reference bfloat16 behavior |
| Compilation | No movement-decoder compilation branch applies to this model |

Worker count, pinning, persistence, and prefetch are initial throughput defaults. They may be adjusted without changing the sampling definition or ordered sequence of batches. The eight-window training batch, optimizer/loss settings, and model precision remain part of the reference recipe.

The loss is the ordinary mean categorical cross-entropy over all valid queries across the batch. It is not an average of per-window means, a study-balanced loss, a terminal-only loss, or a continuous density loss. Study reweighting occurs through sampling.

Each update performs zero-grad, forward/loss, backward, optimizer step, then EMA update. Copy fixed buffers exactly; apply EMA to trainable state as appropriate. Do not introduce conventional exclusions from AdamW weight decay or change update ordering as incidental cleanup.

Keep the precision/backend settings unchanged for the first comparison. Do not silently enable different TF32, deterministic-algorithm, compilation, or attention-kernel settings. Record the actual backend settings and GPU model with test results.

## Configuration and command interfaces

Use one explicit schema, implemented with ordinary Python types and a small parser. No configuration framework, model registry, inheritance stack, alias resolution, or historical mode inference is needed.

Model dimensions and meaningful scalar hyperparameters may remain configurable for tests and future controlled changes. The reference preset fixes their values. Architecture selectors for unsupported alternatives must be absent.

A proposed preset is shown below. It is a schema sketch, not an executable configuration already installed by this specification. Artifact paths and the agreed training budget are explicit.

```yaml
schema_version: 1
data:
  train_dataset: ../steppy2-sandbox/data/compiled/movebench-all-train-20min-20260908
  evaluation_dataset: ../steppy2-sandbox/data/compiled/movebench-evaluation-20260913-all-studies
  validation_manifest: ../steppy2-sandbox/manifests/fixed_validation_v5.json
  taxonomy_csv: taxonomy_mappings.csv
  context_length: 512
  horizon_min_hours: 0.3333333333333333
  horizon_max_hours: 168.0
  horizon_power: 1.25
  study_sampling_alpha: 0.6
  target_time_tolerance_factor: 2.0
model:
  d_model: 768
  n_layers: 4
  n_heads: 12
  mlp_ratio: 4
  dropout: 0.1
  rope_temporal_dim: 16
  rope_spatial_base: 10000.0
  rope_temporal_base: 10000.0
  decoder_hidden_dim: 128
  fourier_num_frequencies: 256
  fourier_sigma: 4.0
  fourier_seed: 1
training:
  seed: 1
  batch_size: 8
  num_workers: 16
  pin_memory: true
  persistent_workers: true
  prefetch_factor: 2
  learning_rate: 0.000025
  weight_decay: 0.01
  ema_decay: 0.999
  max_steps: 1000000
  validation_interval: 20000
  validation_mode: inline
  validation_batch_size: 8
  log_interval: 50
  timing_interval: 50
evaluation:
  horizons: [1h, 12h, 1d, 7d]
  splits: [test_temporal, test_individual]
  full_normalizers: artifacts/full_evaluation_normalizers.json
logging:
  wandb_entity: justinkay
  training_project: steppy3
  validation_project: steppy3-validation
  full_evaluation_project: steppy3-results
```

Resolve relative paths against the repository root containing the top-level entry point, and accept explicit absolute paths for external artifacts. Use this single documented rule; do not infer locations from an experiment's old absolute paths. Save resolved locations together with artifact hashes. Paths may change without changing artifact identity.

The reference artifact hashes and expected geometry belong in a small versioned reference manifest, not scattered constants. The reference preset selects all studies in the verified training artifact, preserving manifest order. Do not add a specialist-training feature to express this selection.

Reject unknown configuration fields and missing required fields. Require a positive `max_steps` and a finite positive timing-tolerance factor. Fresh training uses seeded random initialization by design; resume requires the complete current checkpoint. Do not silently fall back from a failed resume to fresh training, from an unavailable dataset to a different archived artifact, or to defaults for another model.

`training.validation_mode` accepts exactly `inline` or `async_slurm`. Both invoke the same standalone validator against an immutable completed-step checkpoint. An async launch also supplies the maintained validation Slurm profile; inline mode needs no separate validation allocation. Avoid a second validator implementation or scheduler framework to support this switch.

Proposed entry points:

| Operation | Interface |
| --- | --- |
| Fresh training | `python train.py --config CONFIG --run-dir RUN` (budget comes from the explicit configuration) |
| Resume a new-format run | `python train.py --resume RUN/checkpoints/last.pt` |
| Fixed validation | `python validate.py --checkpoint CHECKPOINT` |
| Prepare full evaluation | `python full_evaluate.py prepare --run-dir RUN` |
| Score one study and horizon | `python full_evaluate.py score --manifest MANIFEST --horizon H --study-id STUDY` |
| Aggregate one horizon | `python full_evaluate.py aggregate --manifest MANIFEST --horizon H` |
| Launch training through Slurm | Thin wrapper around the fresh/resume training command |
| Launch full evaluation through Slurm | Prepare and pin once, submit scoring arrays, submit aggregators with successful-completion dependencies |

These are proposed new interfaces. Existing command-line spellings do not need aliases. A scorer's horizon/study selection is an execution shard, not a different model-training mode.

## Checkpoints and run lifecycle

### New checkpoint schema

Support a single current checkpoint version. A full resume checkpoint contains:

| Field | Requirement |
| --- | --- |
| Format/version | Explicit identity of the cleaned model's checkpoint schema |
| Completed step | Number of completed optimizer updates |
| Resolved configuration | Current schema with all model/training/evaluation settings |
| Model state | Raw trainable weights and persistent buffers |
| EMA state | Required for this recipe; same active tensor mapping |
| Optimizer state | Required for resumption |
| Torch RNG state | CPU state and CUDA states used by the run |
| Taxonomy | Vocabulary and node IDs, including source hash |
| Artifact identities | Training/evaluation/validation hashes and geometry identifier; initialization seed and scheme identity |
| Provenance | Source revision or source manifest, dependency versions, run identity, logging IDs |

Only state actually used by this implementation needs serialization. Per-step data sampling is reconstructed from the stored seed and completed step; do not add unused random-state machinery. A resume test must verify this assumption, including any DataLoader generator state that proves necessary in the implemented pipeline.

Use a separate current weights-artifact schema for evaluation. It contains model state, architecture, taxonomy/geometry identity, source checkpoint step/hash, EMA identity, selection metadata, and provenance, but no optimizer state. It is not a resume checkpoint. Small matched-state test fixtures do not require a production initialization-artifact interface.

The offline importer accepts the explicitly identified reference format and maps it into current weights artifacts. It does not become a branch in the production checkpoint loader. Load current model state strictly; do not use `strict=False` to hide missing or unexpected active parameters.

### Save and resume behavior

Write checkpoint files atomically. Maintain a completed-step snapshot and a `last.pt` reference suitable for resumption. Retain the selected best checkpoint and any checkpoint pinned by a pending evaluation. Other superseded snapshots may be removed after successful validation and reference checks.

On resume, restore raw weights, optimizer state, EMA state, random state, and sample index before the next update. Do not replace raw training weights with EMA weights. Dataset paths may be relocated only when their identities match. Changes to scientific configuration require an explicit new run or documented intervention, not silent resume overrides.

The new trainer must not automatically resume the historical reference run. It was marked stopped by the user. Reference conversion is read-only and produces separate artifacts.

### Validation and best selection

The named historical run explicitly set `validation_inline: true`; its frozen trainer ran a validation subprocess and waited for it. The current `steppy2/train.py` instead submits validation as separate Slurm jobs. Retain both execution options, with `training.validation_mode: inline` in this model's preset.

Every 20,000 completed optimizer updates, atomically save an immutable step checkpoint and invoke the shared validator. In `inline` mode, training waits for the validation subprocess in the current allocation, matching the reference. In `async_slurm` mode, training submits that same validator as a separate Slurm job and continues. Both use the checkpoint's EMA state, the frozen v5 cohort, and default evaluation batch size eight. At 1,000,000 updates there are 50 scheduled validation checkpoints, including the final update.

Best selection minimizes the finite `mean_normalized_study_macro_energy` metric. Ties select the earlier step. The cleaned recipe has no fallback to training loss, grid NLL, or raw weights. An incomplete validation does not produce a selectable best checkpoint.

Maintain a small per-step completion record, plus the submitted job identity for async mode. Pending and failed validations retain their checkpoints. Report validation or submission failures and allow retry of the same checkpoint; a retry must not generate a second selection opportunity. Resume reconciles existing records so already successful validations are not repeated. Validation failure is not a new performance-based stopping rule: preserve the reference's report-and-continue behavior after an unsuccessful inline call, retaining its checkpoint for retry. Final acceptance still requires the scheduled results to be complete.

Async validation jobs may finish out of step order. Select best from completed result files using `(score, step)`, with a serialized/locked update of selection metadata and `best.pt` so concurrent completions cannot overwrite a better result. Use the same selection function in inline mode. Provisional best results can be reported during training, but final selection requires successful results for the complete expected validation schedule. Full-evaluation preparation must report any missing or failed steps and wait for their resolution rather than selecting from an incomplete schedule.

Save a final resume checkpoint at the configured budget and finish outstanding validation before final best selection. Since 1,000,000 is divisible by 20,000, the last scheduled validation covers the final update. No extra off-cadence validation or new stopping rule is introduced. Slurm wall-time interruption may require resumption; it does not change the completed-update budget.

Switching validation execution mode on resume is an operational change and may be recorded without starting a new model run. It must not change the cohort, cadence, pending-checkpoint identities, or selection metric.

### Full-evaluation pinning

Preparation must select the actual validation-selected `best.pt`, verify its completed step and EMA identity, and record its checkpoint SHA-256. Export that EMA state to an immutable current evaluation-weights artifact and record the artifact's own SHA-256. The two hashes identify different files and must not be conflated. Workers read the pinned weights artifact, not a mutable `best.pt` path. Retain the selected source checkpoint for provenance and resumption.

An explicit step may only identify the selected best checkpoint. Missing best weights or missing successful selection metadata is a blocked evaluation, not a reason to use `last.pt` or infer a best step.

The offline reference importer produces this same evaluation-weights format and a current evaluation manifest from the verified historical selection. It labels the provenance as a reference import and retains the original checkpoint hash and step. It does not fabricate a cleaned training run, optimizer state, or new validation result. Thus both native runs and converted reference weights use the same scorer without a historical-checkpoint branch.

## Evaluation and reporting contract

### Fixed validation

The v5 manifest has 5,000 samples per split per horizon: 40,000 total cases. Preserve its identities, endpoint metadata, geometry, selection hash, and study normalizers. Some training studies have no cases in particular validation groups; do not invent cases to force every study into every group.

For each horizon and split:

1. Compute each example's energy score in meters from the model's grid probabilities and continuous target displacement.
2. Average model energy within each represented study.
3. Divide by that study's no-move mean energy from the fixed-validation manifest.
4. Average the ratios equally across represented studies.

Average the two split scores equally for a horizon, then average the four horizons equally for checkpoint selection. Keep grid NLL as a diagnostic, not the selection objective.

### Full model scoring

Evaluate the exact compiled forecast identities for all 147 studies in the evaluation artifact, recording empty study/split/horizon shards explicitly where applicable. Each case uses its latest available stored context and terminal forecast query. Start with evaluation batch size eight and 16 workers. These are throughput defaults; other evaluation batch sizes or worker counts are acceptable once batching/padding invariance and numerical tolerances are checked.

Reuse `grid_energy_scores` with float64 probabilities, geometry, and reduction. The model forward uses the reference inference precision. The energy score uses continuous target coordinates in meters, not a rounded target-cell center.

This agrees with local MoveBench's metric. Its [endpoint construction](../../movebench/movebench/bench/evaluation/runner.py) projects the actual observed longitude/latitude into the origin's AEQD frame; its [grid energy calculation](../../movebench/movebench/bench/evaluation/energy.py) evaluates distances to that continuous endpoint. The score is `E[||X - y||] - 0.5 * E[||X - X'||]`, where model samples `X` and `X'` lie on grid centers and observed endpoint `y` remains continuous. The cross-entropy training label is a cell index; the evaluation target is the measured endpoint. These two representations are intentionally different.

Keep per-example output keyed by study and origin point ID. Shard metadata must record horizon, split, count, identity hash, source checkpoint hash, evaluation-weights hash, dataset/study identity, geometry, and completion status. A cached shard is reusable only when those identities match.

Aggregation must fail on missing, duplicated, or unexpected identities, stale checkpoint/data identities, or incomplete required shards. Partial diagnostics may exist, but they must not be reported as a complete benchmark score.

### No-move normalization and optional benchmark comparisons

The model evaluator needs matched no-move normalizers, not live discovery of every other benchmark method. The existing `steppy/movebench_results.py` resolves seven method families from the `main_results` and `moveformer_full` experiment definitions, reads their result files, and requires identical case coverage across all seven. As a consequence, the present aggregation path can fail because an unrelated comparator's results are absent even when this model's predictions and no-move denominators are complete.

Separate those responsibilities. Export a small full-evaluation normalizer artifact from the verified no-move reference results. Each record must identify study, horizon, split, number of cases, case-identity hash, no-move mean energy in meters, and provenance, including source result hashes. Top-level metadata identifies the evaluation dataset, geometry, and eligibility definition. Preserve the original comparison adapter separately as reference/reporting code; do not make it an import dependency of core scoring or aggregation.

Fixed-validation normalizers must not be reused for full evaluation: they describe different case sets. Likewise, do not substitute an average of reference model scores for no-move normalization.

Verify exported full normalizers against the existing benchmark records before removing the live baseline dependency. Computing no-move values directly from target displacement is a possible later simplification, but it must first agree on identical cases and geometry.

For full evaluation, average each study's model/no-move ratio equally across nonempty eligible studies within a horizon/split. Keep the two splits separate. An overall split score is the unweighted mean of its four horizon scores. Pooling all examples before normalization is not equivalent.

Comparisons with constant velocity, random walk, SSF methods, or MoveFormer can live in a separate reporting tool. They must not be imported by the model, trainer, or basic evaluator. This separation retains the same metric, no-move denominator, geometry, and coverage checks. It does not remove MoveBench geometry or make benchmark comparisons impossible. The benefit is a smaller runtime dependency and a fixed, inspectable evaluation contract; the cost is maintaining a small derived normalizer artifact. Never reuse that artifact after the cohort or geometry changes.

### Historical performance targets

These are recorded full-evaluation results for the selected step-180,000 EMA checkpoint, not a new evaluation of the cleaned implementation.

| Horizon | Split | Cases | Nonempty studies | Normalized study-macro energy |
| --- | --- | ---: | ---: | ---: |
| 1h | Temporal | 750841 | 115 | 0.6643999618162767 |
| 1h | Individual | 412776 | 109 | 0.6901042450143222 |
| 12h | Temporal | 1030730 | 133 | 0.5764082726962820 |
| 12h | Individual | 561279 | 124 | 0.6045523546729010 |
| 1d | Temporal | 1022217 | 136 | 0.6709965083977336 |
| 1d | Individual | 559406 | 126 | 0.6922561242632518 |
| 7d | Temporal | 924746 | 132 | 0.6626199878039629 |
| 7d | Individual | 518421 | 122 | 0.6902720657526512 |

Total: 5,780,416 cases. The unweighted horizon means are 0.6436061826785637 for Temporal and 0.6692961974257815 for Individual. The separate fixed-validation selection score is 0.6550458922057623.

The historical maximum was configured as 1,000,000 updates, automatic early stopping was disabled, and the run was manually stopped around 287,000 updates. Its best step of 180,000 must not be hardcoded as the new training duration.

### Performance acceptance

Use one fresh seed-1 run for the agreed 1,000,000 updates. Select its checkpoint solely by the scheduled fixed-validation metric, then evaluate that selected EMA checkpoint over all 5,780,416 reference cases. Do not use the full-evaluation scores to choose among checkpoints or change the preset after inspecting those scores.

Require both split-level aggregate scores to be at most 1% worse than their historical values, and every one of the eight horizon/split scores to be at most 2% worse than its corresponding historical value. Lower is better. The percentages are relative score increases, not percentage points, and improvements in one split/group cannot compensate for a failure in another.

| Gate | Upper bound |
| --- | --- |
| Temporal mean across four horizons | `0.6436061826785637 * 1.01 = 0.6500422445053494` |
| Individual mean across four horizons | `0.6692961974257815 * 1.01 = 0.6759891594000393` |
| Each horizon/split separately | Its exact historical score in the table above multiplied by `1.02` |
| Coverage | Exactly the reference case identities/counts, with all required shards complete |

These are agreed engineering acceptance margins for a migration, not measured confidence intervals or an assertion about seed variance. The 1% aggregate limit keeps the overall result close; the 2% group limit prevents a stronger horizon from hiding a material regression elsewhere. A single run cannot establish across-seed statistical equivalence, which is not a requirement here. Report all per-study changes as diagnostics, without inventing unsupported per-study significance thresholds.

If a gate fails, report the migration as not yet meeting the performance criterion and investigate data, initialization rules, numerical behavior, training curves, and selection. Do not automatically launch repeated seeds, change the stopping policy, relax the tolerance, or select a checkpoint using full-evaluation performance. Imported-weight numerical equivalence has its own much tighter tolerances and cannot use these performance margins to excuse implementation differences.

## Repository structure and removal plan

Keep ordinary modules with clear responsibilities. Do not recreate the old generality through a plugin system, strategy hierarchy, compatibility layer, or a collection of one-use abstractions.

The following is a proposed end-state layout. Combining small adjacent responsibilities is acceptable; filenames are not a scientific requirement.

```text
configs/
  models/raw-gaussian-fourier.yaml
  slurm/                         # only useful maintained launch presets
docs/
  migration-spec.md
reference_results/
  raw-gaussian-fourier-reference.json
reference/
  preparation/                  # retained compiler/helpers and provenance notes
  reporting/                    # retained other-method comparison adapter
scripts/
  import_reference.py            # offline conversion/export only
steppy/
  config.py                     # explicit current schema and path resolution
  compiled_data.py               # current artifact reader
  data.py                        # raw context, target selection, collation
  taxonomy.py                    # local vocabulary and encoding
  model.py                       # prefixes, observations, transformer, RoPE
  decoder.py                     # Gaussian Fourier grid decoder only
  training.py                    # loss, EMA, current checkpoint helpers
  evaluation.py                  # shared scoring used by validation/full eval
  metrics.py                     # physical grid energy score
  wandb_logging.py               # scalar metrics and provenance only
tests/
  ...                           # tests for supported behavior
train.py
validate.py
full_evaluate.py
launch_slurm.py
launch_full_evaluation.py
taxonomy_mappings.csv
```

The shared evaluation module is justified by fixed validation and full evaluation using the same model-scoring behavior. It must not become a registry of model-specific evaluation adapters.

### File disposition

| Existing area | Migration action |
| --- | --- |
| `steppy/data.py` | Replace step-window and alternate-input branches with the raw-observation path. Preserve target-selection helpers and support semantics. |
| `steppy/sequence.py` plus frozen `observation_inputs.py` | Extract direct prefix/calendar encoding into the canonical model. Remove the inherited step-token layout and construct-then-delete modules. |
| `steppy/model.py` | Retain required transformer and attention operations; remove representation dispatch and alternative RoPE/bias modes. |
| `steppy/decoder.py` | Replace the decoder collection with Gaussian Fourier decoding. No generic factory is required. |
| `steppy/training.py` | Retain supported loss, state saving/restoration, and EMA; remove alternate-loss dispatch. |
| `train.py` | One continuous-horizon loop; remove task schedules, specialists, unused losses, warmup/cosine scheduling, and old configuration inference. |
| `validate.py` | Preserve cohort/metric/selection behavior; remove point/head-specific branches and fallback selection rules. |
| `full_evaluate.py` | Keep preparation, model scoring, and aggregation; separate other-method discovery. |
| `steppy/movebench_results.py` | Retain separately as reference/reporting code. Export and verify matched no-move normalizers; remove seven-method discovery from core scoring/aggregation imports. |
| `steppy/compiled_data.py` | Reuse the verified artifact reader, narrowing only interfaces that are actually unnecessary. |
| `steppy/metrics.py` | Reuse the matching energy-score implementation. |
| `steppy/taxonomy.py` | Keep local CSV/vocabulary serialization. Separate online taxonomy lookup from runtime imports. |
| `steppy/timescales.py` | Keep horizon math needed by the supported path; remove horizon-dependent context-length requirements from the raw model. Retain preparation helpers with the preparation reference. |
| `steppy/defaults.py` | Consolidate reference defaults into the explicit preset; avoid competing sources of scientific settings. |
| `steppy/wandb_logging.py` | Keep scalar logging and run identities; remove mixture-component preview/plot code. |
| `launch_slurm.py`, `launch_full_evaluation.py` | Keep thin operational wrappers using explicit environment and compute settings. |
| `scripts/compile_dataset.py`, `steppy/compile_dataset.py` | Keep as a separate preparation reference, with required helper definitions and dependency/provenance notes. No import from the new training runtime. |
| Old model configs and tests | Remove when their supported implementation is removed. Extract useful fixtures before deleting test modules. |
| `visualizations/`, old reference-result files | Exclude from the required runtime. Archive or remove obsolete callers in the cleanup branch after auditing their imports. |
| Sandbox reports, runs, sweep scripts, W&B history | Do not port. Preserve the source reference outside the cleaned runtime. |

In particular, do not import the sandbox's `moveformer_inputs`, `moveformer_decoder`, `moveformer_sampling`, `controlled_inputs`, or `kinematic_inputs` modules. Their unconditional imports currently bring unrelated dependencies into otherwise relevant files.

Do not create empty compatibility modules merely to satisfy old imports. Update retained callers and remove unsupported callers. A test that only exercises a removed decoder is not a requirement to keep that decoder.

## Geometry and software environment

The geometry contract remains `aeqd_wgs84_per_observation_v2`. Continue using the existing MoveBench WGS84/geodesic and local AEQD functions. There is no planned switch to latitude/longitude approximations, another projection, or a separately reimplemented geometry library.

Dependency packaging can change without changing the mathematics, but extraction into a smaller shared package is optional and deferred. If importing the required MoveBench functions remains straightforward, keep that arrangement.

The initial comparison environment is:

```text
/data/vision/beery/scratch/justin/micromamba/envs/movebench2
```

The production run recorded PyTorch 2.10.0+cu128, NumPy 2.4.4, pyproj 3.7.2, PyYAML 6.0.3, W&B 0.27.0, and einops 0.7.0. The original training launcher used one A100, 16 CPUs, 64 GB RAM, `OMP_NUM_THREADS=4`, and `OPENBLAS_NUM_THREADS=1`. Reuse that training resource profile initially; scheduling controls are detailed below.

The existing environment needs its library directory on `LD_LIBRARY_PATH`. The reference launcher also preloaded that environment's `libjpeg.so.8`. Preserve required launch setup during old/new comparisons; do not diagnose missing shared-library setup as a model failure or permanently add incidental preload requirements to the clean model package.

The repository's `movebench.lock.json` records `cb27ab6df47dcaf2d6f8ff436d3cb851546d02e6`, while the installed checkout inspected for this audit is `16b634e1c1e02eaef0b0e690f676e0cfbf14fcb9`. Geometry, trajectories, and study code were unchanged between those revisions in the comparison; benchmark result-loading code differed. Record and verify the dependency actually used rather than assuming the existing lock enforces it.

After code equivalence passes:

1. Enumerate the cleaned runtime's actual direct dependencies and test dependencies.
2. Create a project-specific environment with the same relevant tested versions.
3. Repeat numerical and GPU smoke checks there.
4. Make the resulting specification/lock the normal setup path.

Do not copy the entire research environment's package list. Conversely, do not promise a dependency can be removed merely because it is absent from one model file; verify the retained data and geometry imports. Version upgrades are separate, tested changes.

The reference executable can remain in the old environment. The smaller environment must not install removed experiment dependencies merely to import old test helpers; use exported fixtures or compare outputs from separate reference and cleaned processes.

### Scheduling and resource defaults

"Compute allocation" means Slurm resources and scheduling: which GPU/queue to request, CPUs and RAM, wall-time per job, and how many evaluation workers may run at once. It is separate from model architecture, batch size, training precision, and the 1M-update budget. It is not a required new design decision before implementation.

Use the existing `configs/slurm/beery-a100.yaml` as the initial training profile: one A100, 16 CPUs, 64 GB RAM, the existing account/partition/QoS, and a seven-day job wall-time. Seven days is a scheduler limit, not a promise that 1M updates finish in that time; resume as needed. Default inline validation uses the training allocation and pauses updates while it runs. If async mode is selected, use the corresponding existing A100 validation profile (one GPU, 16 CPUs, 64 GB RAM, eight-hour wall-time). These are operational defaults; other suitable allocations are allowed while keeping scientific settings fixed and checking numerical behavior when GPU types change.

Full evaluation already uses study arrays and a cap of 16 concurrent workers **per horizon**. Launching all four horizon arrays can therefore permit up to 64 GPU workers concurrently. Make that cap explicit in the Slurm launch configuration and display the total potential concurrency in a dry run; do not describe it as a 16-GPU global cap. Preserve the existing concurrency behavior unless an operational change is requested. The user need only specify a different GPU/resource limit if desired before a real launch. This document authorizes no job submission, and no compute decision blocks the code migration.

## Verification and acceptance tests

Tests must exercise scientific invariants and integration boundaries rather than mirror implementation details. Extract useful fixtures from old tests so the new suite does not depend on importing the ablation suite or the sandbox during ordinary CI runs.

### Data equivalence

For fixed seeds and global steps, compare the old and new loaders on selected real studies and small synthetic edge cases. Require identical horizons after nanosecond rounding, terminal identities, context row identities, valid query identities, target identities/cells, taxonomy IDs, and masks. Compare scale, time, and geometry tensors at the preserved precision.

Cases must cover short histories, full 512-row contexts, individual boundaries, gaps, timestamp ties, invalid/zero/unsupported displacement, sparse valid queries, and overlapping windows. Test timing acceptance exactly at and just outside the bounds, default-factor reference equivalence, a non-default factor, and rejection of nonpositive/nonfinite factors. Verify that changing the training factor leaves pinned evaluation cohorts unchanged. Verify that training queries are all eligible origins and evaluation queries are terminal-only. Verify that resumption continues at the same sample index.

### Model and decoder equivalence

Use imported trained EMA weights and small generated matched-state fixtures. Historical initial weights are optional. Test all four horizons, multiple studies/scales, padding, and short/full contexts. Compare logits, probabilities, loss, and energy scores with dropout disabled. Inspect prefix embeddings and intermediate transformer outputs if a mismatch needs localization. Verify reproducible fresh initialization under the new implementation's seed without imposing historical weight scales, layer correlations, or constructor ordering.

Explicit tests must cover:

- Causality under changes to future observations.
- Prefix tokens remaining effective while staying unable to read observations.
- Taxonomy ID mapping, missing-rank masking, pooling, and depth embedding.
- The unrotated-prefix attention formula, including scale and single softmax.
- Spatial and temporal origin shifts under the intended rotary behavior.
- Gaussian unit-square coordinate mapping, north/east ordering, and feature concatenation.
- Frequency-bank seed generation, checkpoint restore, and exact EMA preservation.
- Correct query gathering and loss masking with padded queries.
- Strict tensor mapping and the expected canonical parameter count.
- No model dependency on the removed movement/step feature arrays.

The existing focused tests `test_gaussian_fourier.py`, `test_fixed_raw_context.py`, and `test_context_rope.py` are source material for these checks. Reuse their meaningful assertions without importing unsupported models just to obtain a fixture helper.

### Numerical comparison policy

Integer identities, masks, hashes, taxonomy IDs, and copied fixed buffers must match exactly. Preserve source arrays directly where possible.

For CPU float32 forward outputs, use an initial comparison target of `atol=1e-5, rtol=1e-5`. For focused mapped-gradient comparisons with dropout disabled, start with `atol=1e-6, rtol=1e-4`. For float64 energy calculations fed identical probabilities and geometry, start with `atol=1e-8, rtol=1e-8`. These are test thresholds to validate against the actual reference operations, not permission to hide a systematic mismatch. Multi-update matching of stochastic old/new training runs is not required.

Report maximum absolute errors, relevant relative errors, nonfinite values, and the location of divergences. Check intermediate tensors when a comparison fails. Do not widen tolerances solely to make a changed computation pass.

Establish and record GPU bfloat16 tolerances separately on the chosen backend using matched weights, inputs, and evaluation mode. CPU inference equality does not establish correct GPU training: also exercise backward, optimizer updates, and EMA in the production-shape smoke. Do not require identical old/new dropout draws or an identical training trajectory across kernels or devices.

### Training correctness and resume equivalence

Verify mean loss over all valid queries when windows have different numbers of valid queries, finite gradients through the custom attention/decoder, active-parameter updates, EMA ordering, and unchanged fixed buffers. Use a short matched-weight backward check for the custom computation where useful. A full old/new optimizer trajectory comparison is an optional diagnostic for unexplained discrepancies, not a prerequisite for the ordinary training path.

Compare an uninterrupted cleaned run against a cleaned run saved and resumed at the same update. Check subsequent sampled identities, active model weights, optimizer state, EMA, and selection metadata. Historical optimizer-state conversion is not required.

### Evaluation equivalence

Check fixed-validation identities and metric aggregation against the reference. Check full normalizer export against existing benchmark records, including case sets and positive denominators. Compare the batched energy score to MoveBench on off-grid continuous targets. Verify that inline and async modes invoke the same validator and select the same best checkpoint for the same result set. Cover inline wait/continue behavior, async completion out of order, failed-job retry without duplicate results, retention of pending checkpoints, deterministic tie handling, and refusal to finalize selection until the scheduled validations are complete. Verify full-evaluation checkpoint pinning, stale-shard detection, zero-case shards, and refusal to aggregate missing or mismatched cases.

As an integration check, evaluate imported trained EMA weights through the cleaned evaluator on a fixed representative fixture spanning all four horizons, both splits, multiple studies/scales, and short/full/padded contexts. Compare per-case outputs and aggregation on identical cases. Exercise the fixed v5 validation cohort before the substantial run to check the end-to-end selection path against the recorded score. Re-evaluating the imported model over all 5,780,416 full-evaluation cases is optional, reserved for unresolved discrepancies or an explicitly requested exhaustive comparison. A representative check does not prove exhaustive equivalence, but exhaustive replay is not required as a prerequisite. The newly trained model still requires complete full evaluation for performance acceptance.

### Production shape smoke and performance run

The GPU smoke uses the production model, batch eight, context 512, and reference precision. A small number of updates or evaluation cases is acceptable for this smoke only. It must not silently replace the data recipe, batch size, context length, or precision for the substantial run.

After implementation equivalence and the smoke pass, train one fresh randomly initialized seed-1 run for 1,000,000 updates. Select its best EMA checkpoint through the complete fixed-validation schedule and run full evaluation on identical coverage. No additional training seeds are required.

Apply the agreed performance margins above; they must not be tuned after examining the substantial run's full-evaluation results. The imported-weight integration comparison isolates implementation differences; the fresh run checks practical training performance.

## Implementation stages and deliverables

| Stage | Work | Completion evidence |
| --- | --- | --- |
| 1 Reference capture | Record config/artifact identities, export selected trained weights and matched full normalizers, prepare small fixtures, preserve preparation/reference code. Historical initial-weight export is optional. | Verified provenance, explicit tensor mapping, no historical-run modifications. |
| 2 Canonical model | Implement direct calendar/prefix encoding, required transformer/RoPE, and Gaussian Fourier decoder. | Imported-weight forward and attention/decoder tests pass. |
| 3 Raw data path | Implement focused context construction, sampling, target selection, collation, and labels. | Data identities and tensors agree on edge cases and real samples. |
| 4 Training and checkpoints | Add the single loss/optimizer/EMA loop, strict config, checkpoint save/resume, and scalar logging. | Training correctness and cleaned-run resume checks pass. |
| 5 Validation and full evaluation | Preserve cadence, support inline/default and async validation through one validator, and retain deterministic selection, pinning, scoring, normalizers, aggregation, and thin Slurm wrappers. | Both validation-mode checks, evaluation contract tests, and representative imported-checkpoint comparison pass. |
| 6 Source cleanup | Remove replaced models, selectors, configs, tests, imports, and obsolete callers; document retained preparation tools. | No dead compatibility imports or unsupported CLI paths; maintained test suite passes. |
| 7 Environment isolation | Define and build the smaller tested environment. | CPU checks and production-shape GPU smoke pass in that environment. |
| 8 Performance reproduction | Run the agreed training budget and full evaluation. | Declared performance criteria met, with complete comparable coverage and provenance. |

Some implementation work can overlap, but acceptance dependencies remain: do not treat a training result as validation of an unverified data or evaluation path. Commit coherent changes with their relevant tests. Keep the reference immutable until the migration has completed.

The final handoff includes the cleaned source, one reference preset, environment specification, setup/train/resume/evaluate instructions, reference metadata, and test results. Large datasets and weights remain external artifacts with explicit locations and identities.

## Settled decisions

These choices are ready to implement. The verification simplifications distinguish code correctness from historical trajectory replay; they do not relax architecture, data, or final performance requirements.

| Item | Status and treatment |
| --- | --- |
| Preparation retention | Agreed: keep it separately for reference; do not retain old model/runtime interfaces to satisfy its imports. |
| Timing buffer | Agreed: configurable factor, reference/default 2.0. Benchmark cohort settings remain explicit and fixed. |
| Training budget | Agreed: 1,000,000 completed optimizer updates. |
| Stopping policy | Agreed: no new stopping policy; no automatic early stopping. |
| Repeated seeds | Agreed: not required. |
| Initialization | Ordinary seeded PyTorch initialization of the cleaned trainable layers, including the four-input projection's default scale; no historical init/RNG reconstruction. |
| Validation execution | Both inline and async Slurm options, default inline for this model; every 20,000 updates with identical scoring/selection. |
| Performance acceptance | At most 1% relative degradation in each split aggregate and 2% in each horizon/split, with identical coverage; one fresh run. |
| Compute allocation | Existing A100 profiles and explicit existing evaluation concurrency are starting defaults. Suitable alternative allocations are allowed without changing scientific settings. |

Dataset regeneration and comparisons against all other benchmark methods are deferred capabilities. They are not prerequisites for the specified model-training and evaluation functionality.

## Execution and context handoff

Use the current repository, `/data/vision/beery/scratch/justin/steppy2`. A fresh conversation means a new context in this same workspace, not a new repository. At this handoff the branch is `main`, HEAD is `462077c7338d852657f1de5ed5d49bf3f220f4ec`, and the working changes are this specification and the `.gitignore` exception that makes it trackable. No model/runtime implementation or production launch has been performed. Recheck status at implementation start and preserve any intervening user changes.

Recommended execution:

1. **Implement and verify the code.** Start a dedicated branch and complete stages 1–7 in coherent increments: reference fixtures and model/data computation; training/resume; both validation modes and full-evaluation tooling; removal of replaced code; environment/documentation. Reuse the recorded reference evidence and frozen source instead of repeating the entire discovery exercise. Run focused tests as each behavior becomes available. Prepare exact GPU and Slurm commands and use a bounded production-shape smoke when authorized by the execution prompt.
2. **Review and qualify for production.** Review the completed implementation against the scientific requirements and simplicity goals, preferably in a fresh review conversation. Fix concrete issues, verify the production-shape GPU path, and evaluate the imported reference checkpoint on fixed v5 before the substantial run. A full old-checkpoint benchmark replay is not a default prerequisite.
3. **Train and evaluate once.** On an explicit production-launch instruction, run seed 1 for 1M updates with default inline validation. Select best from the complete fixed-validation schedule, score the full reference cohort, and assess the agreed margins. Keep operational execution and result analysis in a conversation that reads the same specification and current status.

One fresh implementation context is recommended now because the planning conversation contains superseded recommendations. Further context changes are useful at completed milestones or for a fresh review; they are not required after every file or stage. Keep durable state in this specification and one short `docs/migration-progress.md`, created when implementation begins and made trackable despite the repository's Markdown ignore rule. The progress file should contain only completed stages, changed source/artifact identities, actual verification commands and outcomes, unresolved issues, and the next concrete step. It must not duplicate this specification or become a transcript. A failed check or an unrun GPU test remains explicitly incomplete.

Suggested implementation prompt, to use in a new conversation in the same workspace:

```text
Work in /data/vision/beery/scratch/justin/steppy2.
Implement docs/migration-spec.md through stages 1–7. Read the entire current
specification, applicable AGENTS.md files, and any migration-progress.md first.
Inspect the working tree, preserve existing changes, and use a dedicated branch.

The target is raw-gaussian-fourier-all-context-20260921-c512-s4. Use the frozen
source identified in the spec, not the sandbox's current top-level code. Treat
the sandbox, historical runs, and compiled datasets as read-only references.

Use ordinary PyTorch random initialization; do not recreate historical starting
weights or the old input-projection scale. Keep the specified fixed Gaussian
Fourier bank. Support inline and async_slurm validation, default inline for this
model. Preserve the agreed architecture, data semantics, optimizer/loss recipe,
metrics, and acceptance criteria. Do not add legacy compatibility or new modes.

Implement and verify coherent increments, continuing without asking me to
reapprove settled decisions. Maintain docs/migration-progress.md with actual
checks, remaining work, and the next step. Use focused computation/integration
tests; a full old-checkpoint benchmark replay is not required.

This task includes code changes, CPU tests, environment setup, and a bounded
production-shape GPU smoke (up to 10 updates and a small validation sample).
Prepare production launch commands, but do not start the 1M-update run or full
benchmark evaluation. Finish with an implementation report, test evidence,
remaining blockers, and exact commands for production qualification and launch.
```

If implementation later moves to another context, the continuation prompt can be short: "Read `docs/migration-spec.md`, `docs/migration-progress.md`, and the current diff. Continue the next incomplete implementation step within the recorded execution scope; preserve completed work and update the progress file with actual results." Do not infer production-job authorization from a progress note or from the specification alone.

## Existing verification evidence

The inspection preceding this specification established:

- The frozen experiment files matched all entries in `source-hashes.json`.
- Training, evaluation, and fixed-validation manifest hashes matched the reference records.
- The selected checkpoint bytes matched the recorded SHA-256 and loaded strictly into the frozen model.
- Eleven focused CPU tests passed in the experiment environment.
- Real 512-observation examples produced finite predictions, losses, and energy scores at all four evaluation horizons.
- On one real CPU example, replacing nine unused legacy batch fields with NaNs left logits identical.
- On that example, converting the observation projection to four inputs and the type table to three rows produced zero maximum logit/probability difference and the expected 28,677,376 parameters.
- On one normalized 101-by-101 distribution with an off-grid continuous target, the frozen batched metric and local MoveBench grid energy score differed by only `1.25e-12` meters. This is a formula/implementation smoke check, not a complete evaluator equivalence test.

These checks establish a usable reference and support the proposed simplifications. They do not constitute acceptance of a cleaned implementation or a fresh training result; those are the deliverables of the stages above.
