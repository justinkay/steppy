# Implement conditional movement kernels and trajectory/spatial encoders

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` must remain current as implementation proceeds.

This plan must be maintained in accordance with `PLANS.md` at the repository root. It was written against `main` commit `096e1fbaf0ad23cfea241a4d3f196f966c61b39e` on 2026-07-22. The plan deliberately covers only the production Step-LVM source, tests, data path, and launch surfaces described below.

## Purpose / Big Picture

Step-LVM currently predicts an animal's next grid cell with either an unconstrained linear classifier or a spatial U-Net. After this work, it will also be able to predict a structured, multimodal movement distribution made from a small bank of conditional movement kernels. Each kernel will combine a Gamma distribution over step length with a von Mises distribution over turning angle. The causal transformer state will predict every parameter of every kernel at every timestep, including the mixture weights, length parameters, mean turn, and angular concentration.

The same movement decoder will work with two encoder modes. The `trajectory` encoder will use taxon, spatial scale, time, movement history, and past observed locations without loading AlphaEarth pixels. The `spatial` encoder will preserve the current AlphaEarth stem and spatial tokens. Both modes will retain the same 768-dimensional, four-layer causal transformer by default, so a matched comparison isolates the value of environmental information rather than changing the temporal model at the same time.

The user will be able to run, for example:

    python train.py --encoder trajectory --decoder movement --num-filters 4 ...
    python train.py --encoder spatial --decoder movement --num-filters 4 ...

Both commands will produce the existing categorical output shapes `[B, T, 10,201]` and `[B, T, 101, 101]`, use the existing cross-entropy objective, and support the existing validation pipeline. The spatial version can use the current map to change the global movement modes and their directions. It will not yet assign arbitrary candidate-specific habitat scores; a future additive spatial residual can do that without changing the movement decoder's output convention.

## Progress

- [x] (2026-07-22 21:07Z) Read `PLANS.md`, repository instructions, all relevant production source, tests, configuration, training and validation paths, representative run metadata, and the installed MoveBench data and movement-kernel implementations.
- [x] (2026-07-22 21:07Z) Verified the clean tracked baseline at commit `096e1fbaf0ad23cfea241a4d3f196f966c61b39e`; pre-existing untracked paths remain user-owned and out of scope.
- [x] (2026-07-22 21:07Z) Ran the required movebench2 environment's complete test suite: 13 tests passed with no failures.
- [x] (2026-07-22 21:07Z) Traced the target-grid coordinate convention, causal token layout, teacher-forced history, raster loading, checkpoint format, and both current decoder paths end to end.
- [x] (2026-07-22 21:07Z) Reviewed the primary movement-mixture, step-selection, conditional-density, numerical-integration, and trajectory-transformer literature summarized below.
- [x] (2026-07-22 21:07Z) Resolved scope with the user: condition all kernel parameters, remove the proposed habitat-summary encoder, retain matched transformer capacity, and design only trajectory and spatial encoder modes.
- [x] (2026-07-23 00:37Z) Reconfirmed the exact pre-edit baseline: branch `main`, commit `096e1fbaf0ad23cfea241a4d3f196f966c61b39e`, no tracked or staged changes, the relevant pre-existing untracked plan/test paths listed in `Artifacts and Notes`, and 13 tests passing in 1.691 seconds.
- [x] (2026-07-23 00:44Z) Added the independent MoveBench/SciPy one-component cell-probability oracle test; before production implementation it fails for the intended reason, because `MovementKernelDecoder` does not yet exist.
- [x] (2026-07-23 01:03Z) Implemented the standalone float32 conditional Gamma-von Mises movement decoder with non-persistent 2 by 2 quadrature geometry; all four focused mathematical, orientation, normalization, permutation, and gradient tests pass.
- [x] (2026-07-23 00:52Z) Moved the existing image stems, taxon/token embedding, and mask construction into `step_lvm/encoder.py`; added concrete spatial and zero-image trajectory encoders; preserved spatial linear and U-Net behavior in 11 focused regressions and direct finite forward probes.
- [x] (2026-07-23 00:57Z) Added shared AEQD target geometry, target-only trajectory items, conditional collation, encoder-specific cache version 9, and trajectory-safe validation; proved exact target parity and zero raster loads in focused tests.
- [x] (2026-07-23 01:14Z) Integrated movement decoding with both encoders, raw bearing features, positive filter-count validation, the final CLI/default surface, and version-4 model/optimizer restore for trajectory and spatial movement.
- [x] (2026-07-23 01:14Z) Added all ten planned focused test methods, bringing discovery from the 13-test baseline to 23 tests; the complete suite passes.
- [x] (2026-07-23 01:30Z) Ran all eight real-data movement smokes at 1h, 12h, 1d, and 7d; every run had finite step-1 loss and version-4 checkpoints, and trajectory plus spatial 1h checkpoints resumed through step 2.
- [x] (2026-07-23 01:30Z) Ran CUDA validation for one checkpoint from each encoder and exact production-shape A100 training probes at `B=4, T=128`; both modes had finite losses and gradients and stayed below 80 GB.
- [x] (2026-07-23 01:30Z) Recorded final local, smoke, validation, profiling, checkpoint, Git, and independent read-only audit evidence in this living plan. Every implementation acceptance criterion is demonstrated; the later matched scientific comparison remains separate.

## Surprises & Discoveries

- Observation: The proposed parametric head must model cell probability, not merely evaluate a one-dimensional step-length density at each cell center.
  Evidence: A polar density `p(r, theta)` becomes a Cartesian area density `p(r, theta) / r`; omitting the `1/r` Jacobian overweights distant rings because they contain more area. The installed MoveBench reference in `movebench/bench/executors/ssf_grid.py` performs this correction and integrates each cell with subcell quadrature.

- Observation: The center cell is both important and numerically special.
  Evidence: Existing repository analysis over the training windows found about 29% of valid targets in the center cell and a median target radius of about 2.24 pixels. Evaluating the polar density exactly at `r=0` would be undefined, whereas four subcell centers place all evaluations at positive radius and assign finite mass to the center cell.

- Observation: Making the encoder trajectory-only required a data-boundary branch, not merely discarding image tokens in `forward_batch`.
  Evidence: The pre-implementation `AllStudyStepSequenceDataset.__getitem__` always loaded and reprojected AlphaEarth. The new unit test configures `LayerIO.load_layer` to raise, then successfully materializes and collates a trajectory item whose high-latitude target and all non-raster metadata exactly match the spatial item.

- Observation: The current causal layout already contains the needed movement history.
  Evidence: Each timestep is `[TIME, MOVE, image tokens, STEP_QUERY, NEXT_LOC]`. The current query cannot attend to its own `NEXT_LOC`, while later queries can attend to earlier `NEXT_LOC` tokens. The target token also carries actual step duration, and `MOVE` carries start bearing, previous length, and a discontinuity feature.

- Observation: The current spatial tokens can condition a movement kernel without a candidate-level habitat head.
  Evidence: The query attends to row/column-positioned current image tokens and past history. It can therefore change mixture weights, length modes, and preferred turning directions based on the map as a whole. A small set of smooth kernels still cannot reproduce arbitrary patch boundaries or multiple irregular habitat regions as faithfully as the U-Net.

- Observation: The installed MoveBench source provides a valuable independent numerical oracle but is not suitable as the trainable implementation.
  Evidence: `movebench.bench.executors.ssf_grid._parametric_raw_cell_mass` uses NumPy and SciPy, two-dimensional subcell quadrature, the polar-to-Cartesian Jacobian, and grid mass accounting. The differentiable PyTorch decoder now agrees with its normalized fixed-parameter probabilities to maximum absolute error `5.96046448e-08` and maximum relative error `1.06854554e-06`.

- Observation: Existing checkpoints do not provide a useful compatibility constraint for this reorganization.
  Evidence: The representative `runs/slurm/steppy2_12h/checkpoints/last.pt` is checkpoint version 2, while the current loader already accepts only version 3. The new unified encoder module will change state-dictionary namespaces again, so this plan uses version 4 without a migration shim.

- Observation: The current production spatial U-Net already has a measured resource baseline.
  Evidence: The earlier exact-shape A100 measurement at `B=4, T=128` used 22.8268 GiB and a 0.5072-second median training step for U-Net, versus 11.2836 GiB and 0.2095 seconds for the linear decoder. The movement decoder is much smaller in parameter count, but its `[BT, K, 4, H, W]` quadrature tensor still requires measurement rather than assumption.

- Observation: The movement-density intermediates fit comfortably on the requested production A100 without an equivalent-calculation optimization.
  Evidence: Slurm job `1147950` ran exact `B=4, T=128, H=W=101, d_model=768`, four-layer, 12-head, `K=4` forward/backward/AdamW probes on an NVIDIA A100-SXM4-80GB. Trajectory movement peaked at 3.0989 GiB with a 0.0459-second median step, and spatial movement peaked at 11.9118 GiB with a 0.1638-second median step; both losses and all gradients were finite.

- Observation: The local execution host exposed no CUDA device, but the repository's existing Slurm path supplied the required hardware rather than leaving the gate pending.
  Evidence: The submitted A100 job completed with exit code 0, and the same allocation successfully wrote finite trajectory and spatial validation JSONs. No production shape, study, batch size, sequence length, or data volume was reduced for profiling.

## Decision Log

- Decision: Add one `movement` decoder whose first implementation is a paired mixture of Gamma step-length and von Mises turning-angle distributions.
  Rationale: Gamma-von Mises kernels are standard and interpretable in animal movement models, already have an independent repository-adjacent reference, and directly encode the scientific quantities of interest. Length and turn remain conditionally independent within one component, but pairing them lets the mixture associate, for example, long steps with directional persistence and short steps with tortuous movement. Independent radial and angular mixtures would create every Cartesian product of their modes and could not preserve those associations.
  Date/Author: 2026-07-22, user and Codex.

- Decision: Condition all parameters on the current causal query state.
  Rationale: Every timestep, taxon, individual history, timescale, and optional environment may require different movement modes. The linear parameter head's bias still supplies a learned global starting bank, while its weights provide context-dependent changes.
  Date/Author: 2026-07-22, user.

- Decision: Use `num_filters=4` as the default, while keeping it as one explicit integer CLI option.
  Rationale: One component is a useful unimodal baseline but cannot express common mixtures of resting, area-restricted, and directed movement. Four paired components give a comparable modal budget to deepSSF's two radial and two angular mixtures while retaining length-turn associations. The head has only `5 * K` outputs, so four components add 15,380 parameters at `d_model=768`. Larger banks increase non-identifiability and component-collapse risk without current evidence. Component labels are not biological state labels unless separately validated.
  Date/Author: 2026-07-22, Codex recommendation following the user's request for a default.

- Decision: Express Gamma distances in raster-pixel units.
  Rationale: Every output has the same 101 by 101 cell geometry, while meters per pixel varies substantially by study and timescale. Pixel units keep the numerical range stable and align directly with the categorical target; the existing logarithmic scale token lets the query account for physical resolution. A component's physical mean remains recoverable as `mean_pixels * exp(scale_feature)`. Predicting raw meters would force one head to span much larger numeric ranges without changing the grid likelihood.
  Date/Author: 2026-07-22, Codex recommendation.

- Decision: Parameterize each component by mixture logit, Gamma mean, Gamma shape, mean turn, and von Mises concentration.
  Rationale: Mean and shape are easier to inspect than shape and scale; derive Gamma scale as `mean / shape`. Apply `softplus` to mean, shape, and concentration, `log_softmax` to mixture weights, and leave mean turn unconstrained because it enters only through a periodic cosine.
  Date/Author: 2026-07-22, Codex.

- Decision: Integrate cell mass with a fixed 2 by 2 subcell rule, include `-log(r)`, and normalize across the finite grid in log space.
  Rationale: This matches the semantics and geometry of the MoveBench reference, avoids the `r=0` singularity, and yields a proper categorical distribution over the represented chip. Log-space `logsumexp` operations and stable `log(I0(kappa))` prevent avoidable overflow. Normalizing over the grid means the prediction is conditional on the endpoint lying in the represented support, matching the current target and loss.
  Date/Author: 2026-07-22, Codex.

- Decision: Perform the movement-density calculation in float32 even when the transformer is under bfloat16 automatic mixed precision.
  Rationale: Gamma log densities, Bessel functions, narrow von Mises modes, and multiple log-sum-exp reductions are numerically more sensitive than ordinary linear layers. The resulting tensor is small enough relative to the spatial model to justify this localized precision boundary; the exact memory impact must still pass the A100 gate.
  Date/Author: 2026-07-22, Codex.

- Decision: Do not implement Weibull, log-normal, wrapped-Cauchy, Cartesian Gaussian or Student-t, normalizing-flow, or discrete stationary kernels in this change.
  Rationale: Gamma/Weibull and von Mises/wrapped-Cauchy are all established choices, but a family registry would broaden the first experiment and obscure whether the structured decoder itself works. A Cartesian mixture is a worthwhile less-interpretable comparator if the polar factorization fails. A center point mass is warranted only if exact-zero versus subpixel diagnostics show that continuous Gamma mass cannot fit the heavily occupied center cell. These are evidence-triggered follow-ups, not dormant abstractions to add now.
  Date/Author: 2026-07-22, Codex.

- Decision: Provide exactly two encoder modes, `trajectory` and `spatial`; remove `habitat_summary` from scope.
  Rationale: A chosen-location-minus-map-average summary is historical target information, not candidate-level current habitat information. Without current candidate features it does not provide the intended habitat-selection mechanism. The user explicitly removed this encoder.
  Date/Author: 2026-07-22, user.

- Decision: Keep the same transformer width, depth, heads, dropout, taxon input, time input, scale input, movement input, and teacher-forced location history for both encoder modes.
  Rationale: This makes the primary comparison an information ablation. The trajectory model is simpler because it has four tokens per timestep and no raster stem, not because its temporal capacity is artificially reduced.
  Date/Author: 2026-07-22, user and Codex.

- Decision: Move image stems, hierarchical taxon embedding, token construction, and attention-mask construction from `step_lvm/model.py` to `step_lvm/encoder.py`, then expose two small concrete encoder modules around the shared token builder.
  Rationale: These concerns create model inputs and belong together. `step_lvm/model.py` can then contain only transformer execution and output decoding. A private shared token builder prevents duplication, while two concrete wrappers avoid a registry, abstract base class, or configuration framework.
  Date/Author: 2026-07-22, Codex.

- Decision: Make the model-part keys `encoder` and `step_lvm_model`, increment checkpoint format to 4, and provide no old-checkpoint migration.
  Rationale: A unified encoder key cleanly supports an encoder with or without an image stem. Dummy modules and variable checkpoint key lists would complicate the normal path solely for compatibility that the current repository already does not provide.
  Date/Author: 2026-07-22, Codex.

- Decision: Increment the checkpoint format to 4 in the same milestone that changes `MODEL_KEYS`, rather than deferring the version constant until decoder integration.
  Rationale: Saving the new `encoder` namespace under version 3 would mislabel an incompatible checkpoint, while retaining the old model-key tuple would break every checkpoint save between milestones. Moving the already-approved version bump with the namespace change keeps every committed production state internally coherent.
  Date/Author: 2026-07-23, Codex.

- Decision: Tighten the numerical oracle comparison to `rtol=2e-6` and `atol=1e-8`.
  Rationale: The initial prescribed `rtol=1e-4`, `atol=1e-7` comparison passed with `5.96e-08` maximum absolute and `1.07e-06` maximum relative error. The tighter values retain a small float32-versus-float64 margin while making the regression more sensitive, as required by the plan.
  Date/Author: 2026-07-23, Codex.

- Decision: Preserve `spatial` plus `unet` as the fresh-run default and require explicit flags for new experiments.
  Rationale: The new implementation should not silently change the current production default. Add `ENCODER = "spatial"` and `NUM_FILTERS = 4`, leaving `DECODER = "unet"` unchanged.
  Date/Author: 2026-07-22, Codex.

- Decision: Keep the same AlphaEarth-availability study filter in both encoder datasets, but skip all raster reads for trajectory items.
  Rationale: Using extra studies only in the trajectory run would confound the environmental comparison. Checking the existing tile index is metadata access, not loading environmental values; it preserves identical study/window membership while removing per-item raster I/O.
  Date/Author: 2026-07-22, Codex.

- Decision: Do not implement the additive movement-plus-spatial hybrid now.
  Rationale: Returning normalized per-cell movement log scores preserves the exact seam needed later: normalize a habitat surface separately, add it to the movement log surface, and normalize again. Implementing and evaluating that residual is a separate model question.
  Date/Author: 2026-07-22, Codex, consistent with the user's future-facing scope.

- Decision: Keep all 10,201 output cells legal and do not mask movement logits with AlphaEarth validity.
  Rationale: The validity layer describes environmental-data coverage, not whether an animal endpoint is physically possible. The trajectory encoder has no raster validity field, and sharing the same output support is required for the controlled comparison.
  Date/Author: 2026-07-22, Codex.

## Outcomes & Retrospective

All six milestones and every implementation acceptance criterion are complete. The conditional movement decoder is independently validated and integrated with both encoders, trajectory datasets omit environmental tensors and raster reads while preserving spatial dataset membership and targets, the final CLI and checkpoint contracts are active, and all 23 tests pass. The existing spatial sequence, attention, linear decoder, U-Net, projection, loss, and W&B behavior remain green.

Immediately before implementation, the approved baseline was independently reconfirmed against the unchanged commit and complete current test suite. No production source had been edited at that point; only this living-plan baseline record was added.

Milestone 1 established the independent numerical oracle in `tests/test_movement_decoder.py`. Its public decoder import failed before the implementation, proving that the acceptance test preceded the implementation rather than merely describing existing behavior.

Milestone 2 preserved the controlled comparison: both encoders use the same sequence builder and transformer width, while trajectory mode has no image tokens and uses ordinary dense masked attention. Existing spatial regression tests all pass, and direct wrapper-level probes produced finite linear and U-Net losses.

Milestone 3 moved target computation behind shared AEQD geometry and made raster materialization conditional on encoder mode. High-latitude and antimeridian fixtures produce the same row-major target through both paths, a complete trajectory item performs no raster call, and the broader 14-test non-movement suite remains green.

Milestone 4 produced a 15,380-parameter production movement head whose normalized PyTorch cell probabilities match the independent SciPy quadrature, rotate north/east with the supplied bearing, keep the center finite and positive, remain invariant to component permutation, and propagate finite nonzero gradients through every predicted parameter group.

Milestone 5 connected raw start-bearing features to every causal query in the same flattened timestep order, demonstrated the complete compatibility matrix, preserved trajectory and spatial causality, and round-tripped version-4 encoder/model plus AdamW state for both movement configurations. The CLI exposes exactly the approved encoder, decoder, and filter-count choices.

Milestone 6 completed all eight real-data smokes. Trajectory/spatial step-1 losses were 2.3816829/2.4726539 at 1h, 4.0650063/4.5571041 at 12h, 2.3861053/2.4773617 at 1d, and 2.1566560/2.2955101 at 7d. Every run wrote `step_1.pt` and `last.pt`; one trajectory and one spatial checkpoint resumed to step 2 with checkpoint version 4 and unchanged configuration. CUDA validation produced finite temporal, individual, and mean losses for both encoders without requiring a trajectory raster preview.

The exact A100 production probes completed below 80 GB with finite forward and backward values: trajectory movement used 3.0989 GiB and 0.0459 seconds per median measured step, while spatial movement used 11.9118 GiB and 0.1638 seconds. The independent numerical oracle agreed at maximum absolute error `5.96046448e-08` and maximum relative error `1.06854554e-06`, inside the committed `rtol=2e-6`, `atol=1e-8` tolerance. Center-cell outputs and bfloat16-autocast execution were finite and normalized. One-step smokes cannot diagnose long-training component collapse, and none is claimed.

Three delegated read-only audits found no concrete defect in the causal/modeling path, target-only data and validation path, or final resource/test evidence. No audit modified files or Git state. The later matched full-training and held-out scientific comparison is intentionally not part of implementation acceptance, and no claim of environmental benefit is made here.

## Context and Orientation

### Current pipeline

`step_lvm/data.py` builds windows of movement steps across MoveBench studies. Each step has a start position, endpoint, timestamp, taxon, individual, start bearing, length metadata, and a 101 by 101 prediction grid. One shared geometry path produces spatial and trajectory targets. Spatial items also load 64 AlphaEarth embedding bands and a validity mask; trajectory items omit those tensors and perform no raster read.

The prediction grid is centered on the step start in a local azimuthal-equidistant coordinate reference system. Column increases eastward, row increases southward, and cell `(50, 50)` is the origin. The current `scale_features` value is `log(meters_per_pixel)`. The categorical target is the row-major index `row * 101 + column` of the endpoint.

`step_lvm/encoder.py` owns both AlphaEarth stems, taxon and spacetime embedding, attention-mask construction, and the concrete spatial and zero-image trajectory encoders. `step_lvm/model.py` owns transformer execution, gathers every step-query state, and invokes the configured decoder. Spatial sequences retain query-split transformer layers; zero-image trajectory sequences use ordinary masked transformer layers with the same width, depth, heads, and feed-forward settings.

The current token sequence starts with `[TAXON, SCALE]`. Each timestep then contributes `[TIME, MOVE, IMAGE..., STEP_QUERY, NEXT_LOC]`. `MOVE` contains `sin(start_bearing)`, `cos(start_bearing)`, `log1p(previous_step_length_m)`, and a gap indicator. `NEXT_LOC` contains the observed endpoint token and actual-duration feature. The attention mask lets `STEP_QUERY_t` read the prefix, previous timestep blocks, and current observed inputs, but not `NEXT_LOC_t` or any future token. Thus current and future targets cannot leak into a prediction, while an earlier observed choice can affect later predictions.

`step_lvm/decoder.py` contains `LinearCellDecoder`, `QueryConditionedUNetDecoder`, and `MovementKernelDecoder`. All return `[BT, 1, H, W]`; the movement decoder returns normalized float32 log cell probabilities. The transformer reshapes the selected output to `[B, T, H, W]`, flattens it to `[B, T, H*W]`, and uses the same masked categorical cross entropy.

`step_lvm/training.py` constructs a `ModuleDict` with `encoder` and `step_lvm_model`, moves batches to the device, caches attention masks, and saves exact-version checkpoints. `train.py` defines the encoder/decoder/filter CLI and training loop. `validate.py` rebuilds the configured dataset and model, scores only the final real timestep of each window, derives batch size without `x`, and collects W&B raster previews only when environmental tensors exist.

### The new movement probability

Let `k` identify one of `K` filters. For a candidate subpoint, let `r > 0` be its distance from the grid center in pixels, let `phi = atan2(east, north)` be its compass bearing, and let `b = atan2(sin_bearing, cos_bearing)` be the observed start bearing. The candidate turning angle is `theta = phi - b`; wrapping is unnecessary inside a cosine because cosine is periodic.

For each query state `h`, one linear layer predicts five raw values per component. After parameter transforms they are a mixture probability `pi_k(h)`, Gamma mean `m_k(h)`, Gamma shape `a_k(h)`, mean turn `mu_k(h)`, and von Mises concentration `kappa_k(h)`. Gamma scale is `s_k = m_k / a_k`.

The polar component density is:

    p_k(r, theta | h) = Gamma(r; a_k, s_k) * VonMises(theta; mu_k, kappa_k)

The Cartesian area density used on the raster is:

    q_k(east, north | h) = p_k(r, theta | h) / r

For each cell, evaluate `q_k` at the four centers of a 2 by 2 subdivision, mix components with `pi_k`, and average the four densities. In pixel units the cell area is one, so no additional area factor changes the result. Finally subtract `logsumexp` across all cells. The returned heatmap is therefore normalized log cell probability. It is still a valid input to the existing cross-entropy loss; cross entropy's additional log-softmax changes nothing except roundoff.

Use the stable formulas directly rather than constructing Python distribution objects for every component. Gamma log density is:

    (a - 1) * log(r) - r / s - lgamma(a) - a * log(s)

Von Mises log density is:

    kappa * cos(theta - mu) - log(2*pi) - log(I0(kappa))

Compute `log(I0(kappa))` as `log(torch.special.i0e(kappa)) + abs(kappa)`. All positive parameters use `softplus`; add a small positive constant only to Gamma mean and shape, where exact zero is invalid. Use `log_softmax` for mixture weights and `logsumexp` first across components, then quadrature points, then cells.

### Why Gamma-von Mises first

Bishop's mixture-density-network work established the general pattern used here: a neural network predicts mixture weights and component parameters to represent a multimodal conditional density. Bishop and Legleye separately demonstrated conditional mixtures for periodic outputs with circular-normal, or von Mises, kernels. The present decoder applies that idea to a joint step-length/turn-angle endpoint distribution. See [Mixture Density Networks](https://www.microsoft.com/en-us/research/publication/mixture-density-networks/) and [Estimating Conditional Probability Densities for Periodic Variables](https://proceedings.neurips.cc/paper/1994/hash/74bba22728b6185eec06286af6bec36d-Abstract.html).

Animal movement models commonly use Gamma or Weibull step lengths and von Mises or wrapped-Cauchy turns. Multi-state models interpret different combinations as movement modes, although statistical mixture components must not automatically be called behavioral states. Relevant primary references include [Morales et al., 2004, mixtures of random walks](https://doi.org/10.1890/03-0269), [Langrock et al., 2012, flexible HMM movement models](https://doi.org/10.1890/11-2241.1), and [McClintock and Michelot, 2018, momentuHMM](https://doi.org/10.1111/2041-210X.12995).

Integrated step-selection analysis separates a movement kernel from habitat weighting and estimates them jointly. This motivates making the movement surface independently normalized and composable rather than embedding an unexplained free grid into the new head. See [Avgar et al., 2016](https://doi.org/10.1111/2041-210X.12528). Michelot and colleagues show that grid or quadrature evaluation is a direct numerical form of the step-selection normalization integral; this supports evaluating the continuous kernel on the same candidate grid used by the categorical model. See [Understanding step selection analysis through numerical integration](https://arxiv.org/abs/2308.15678).

The closest neural precedent is deepSSF. Its context network predicts two Gamma components and two von Mises components, converts them to a grid movement surface with the `1/r` Jacobian, separately normalizes movement and habitat surfaces, and combines them in log space. The proposed Step-LVM decoder differs in three deliberate ways: it pairs radial and angular components, uses the same 2 by 2 cell quadrature as the local MoveBench grid evaluator, and conditions on a causal trajectory transformer rather than only a small scalar context. See [Forrest et al., Predicting animal movement with deepSSF](https://doi.org/10.1111/2041-210X.70136). MoveFormer supplies a separate precedent for using a causal transformer over movement history for next-step candidate prediction; see [Cífka et al., 2023](https://doi.org/10.1101/2023.03.05.531080).

### Alternatives and the evidence required to add them

A Weibull radial distribution is the first alternative if held-out radial calibration shows a systematic Gamma mismatch. A log-normal is reasonable if a much heavier right tail remains after conditioning. A wrapped Cauchy turn distribution is reasonable if von Mises consistently underestimates broad angular tails. These should be implemented by replacing the five-parameter component formula only after a controlled likelihood comparison; do not create a kernel-family registry in anticipation.

A mixture of bivariate Gaussians or Student-t distributions in an animal-relative Cartesian frame is the strongest structurally different comparator. It avoids the polar Jacobian and can express elliptical within-component covariance, but its parameters are less directly interpretable as length and turn. Use it only if the paired polar mixture cannot reproduce observed joint length-turn patterns.

A discrete center-cell component could explicitly model stationary behavior. Do not add it merely because center-cell occupancy is high: the center cell represents a finite square of subpixel displacements, not only exact zero movement. First compare exact physical step lengths and center-cell assignments, then inspect held-out center probability. Add a point mass only if a distinct exact-zero process remains.

Normalizing flows, learned polar histograms, component-transition HMMs, diversity regularizers, and filter-label supervision are outside this plan. They add complexity or scientific assumptions that are not needed to test the conditional movement-bank idea.

## Plan of Work

### Milestone 1: Establish the implementation baseline and numerical oracle

Immediately before editing, record the branch, commit, tracked status, relevant untracked test/plan paths, and full test result. Do not modify or include unrelated changes. The baseline should still report 13 passing tests; if it has changed, update this plan before proceeding.

Create `tests/test_movement_decoder.py` with a fixed-parameter numerical test before integrating the decoder. The test may import the installed MoveBench private reference `movebench.bench.executors.ssf_grid._parametric_raw_cell_mass` because MoveBench is already a project dependency and the test's purpose is specifically cross-implementation agreement. Use `pixel_size_m=1`, one component, a nonzero start bearing, an odd test grid, and fixed Gamma/von Mises parameters. Normalize the reference raw cell masses and compare them with the decoder probabilities once Milestone 4 supplies the decoder. This test must fail because the decoder is absent before that implementation and pass afterward.

The oracle comparison must exercise the public decoder path. Set its parameter-head weights to zero and set its biases through the inverse softplus transform so the public forward call produces the chosen mean, shape, mean turn, and concentration. Do not copy the SciPy formula into the test; the independence of the reference is the value of the test.

At the end of this milestone, the baseline is documented and the exact mathematical acceptance test exists. No production behavior has changed.

### Milestone 2: Separate encoder code without changing the spatial model

Create `step_lvm/encoder.py`. Move, rather than duplicate, `VITC_MODEL`, `VITC_HIDDEN_DIM`, `AlphaEarthViTCStem`, `AlphaEarthViTPatchStem`, `HierarchicalTaxonEmbedding`, `StepLVMSpacetimeEmbedding`, and `make_step_lvm_attention_mask` from `step_lvm/model.py` into the new file. Update imports in `step_lvm/training.py`, `tests/test_model.py`, and `tests/test_unet_decoder.py`. Leave `QuerySplitTransformerEncoderLayer` and `StepLVMAutoregressiveTransformer` in `step_lvm/model.py`.

Extend `StepLVMSpacetimeEmbedding` minimally so `image_grid_hw=(0, 0)` and `image_tokens=None` represent zero image tokens. In that case derive `B`, `T`, and device from `target_loc_rowmajor`, create an empty `[B, T, 0, D]` image-token block, and do not construct row or column embedding tables. Preserve the current spatial behavior and token positions exactly when image tokens are provided.

In `step_lvm/encoder.py`, add two concrete modules around the shared sequence builder. `SpatialEncoder` owns the selected image stem and the sequence builder. It reproduces the current concatenation of 64 AlphaEarth channels and the validity channel, flattens `B*T`, creates image tokens, and optionally returns the ViT-C skips and raw input needed by U-Net. `TrajectoryEncoder` owns only a zero-image-token sequence builder and consumes no `x` or `map_valid` keys. Both return a small dictionary with `sequence` and `step_query_positions`; only the spatial U-Net call adds `image_skips` and `image`.

Do not create an encoder base class, registry, factory module, result dataclass, or generic configuration object. A private function that extracts the shared time, movement, duration, scale, taxon, and target arguments from the batch is justified because both concrete encoders use it.

Change `build_model_parts` to return a `ModuleDict` with `encoder` and `step_lvm_model`. For `spatial`, construct and probe the selected current stem exactly as today, then build `SpatialEncoder`. For `trajectory`, use `VITC_HIDDEN_DIM` as `d_model`, `(0, 0)` as the image grid, and build `TrajectoryEncoder`; do not construct or probe an image stem.

When `num_image_tokens` is positive, retain `QuerySplitTransformerEncoderLayer`. When it is zero, use the ordinary `nn.TransformerEncoderLayer` with the same `d_model`, heads, feed-forward width, dropout, GELU, batch-first, and pre-normalization settings. The split layer is an optimization for many restricted image query rows; using it with an empty image slice adds edge cases without saving work. The existing dense-versus-split regression remains the proof that this choice does not change attention semantics.

Refactor `forward_batch` to call the chosen encoder, build the cached mask from `parts["encoder"].num_image_tokens`, and pass the returned fields into `step_lvm_model`. Keep device transfer, automatic mixed precision, real-timestep loss masking, and final-only validation masking unchanged.

At the end of this milestone, `spatial` with `linear` and `spatial` with `unet` must match their pre-refactor shapes, causal tests, loss tests, and ViT-C pyramid tests. Checkpoint namespaces are allowed to differ because version 4 is introduced later.

### Milestone 3: Add a target-only data path for the trajectory encoder

In `step_lvm/data.py`, factor the local azimuthal-equidistant grid construction in `ChipDataset.__getitem__` into one private method used by both raster and target-only paths. It must preserve the current spherical Earth radius, antimeridian handling, east/north orientation, half-pixel edge, bilinear raster reprojection, and row-major target convention.

Add `ChipDataset.target_rowmajor(idx)`, returning the target index and performing no `LayerIO.load_layer` call. It should transform the endpoint with the same local projection and use the same destination transform as the spatial `__getitem__`. The spatial method should use the factored geometry too, so there is one target-coordinate implementation.

Add an `include_environment` constructor argument to `AllStudyStepSequenceDataset`. Keep resolving the AlphaEarth layer plan and checking the AlphaEarth tile index for both modes so study and window membership stay identical. In `__getitem__`, load and stack raster values only when `include_environment` is true. Otherwise call `target_rowmajor` for each record and omit `x` and `map_valid` from the returned item. All time, movement, duration, target, scale, taxon, study, individual, and identifier fields remain identical.

Make `collate_step_sequences` pad `x` and `map_valid` only when they exist in the first item. The other temporal and metadata fields remain unconditional. This is an internal guarantee: all items in one dataset have the same encoder mode, so no mixed-batch validation is needed.

Pass `include_environment=(args.encoder == "spatial")` from `load_dataset`, include `encoder` in the cache digest, and increment `DATASET_CACHE_VERSION`. The two dataset objects are not interchangeable because their item schemas and serialized contents differ.

Update `validate.py` to obtain batch size from `real_mask`, not `x`. Collect W&B image previews only when `x` is present; trajectory validation should still log all scalar losses and simply omit raster previews. Do not add dummy raster tensors or a second trajectory-specific plotting system.

At the end of this milestone, a mocked `LayerIO.load_layer` that raises on invocation must not affect a trajectory item. On the same high-latitude and antimeridian fixtures, `target_rowmajor` must equal the nonzero cell from the spatial target exactly.

### Milestone 4: Implement the conditional movement-kernel decoder

Add `MovementKernelDecoder` to `step_lvm/decoder.py`. Its only trainable mapping is one `nn.Linear(d_model, 5 * num_filters)` parameter head. Reshape its output to `[BT, K, 5]` in the documented order: mixture logit, Gamma mean raw value, Gamma shape raw value, mean turn, and von Mises concentration raw value.

Register the four subcell radii and bearings for the requested output grid as non-persistent buffers. For a cell centered at east coordinate `col - (W-1)/2` and north coordinate `(H-1)/2 - row`, add east and north offsets `-0.25` and `+0.25`. Compute radius with `sqrt(east^2 + north^2)` and compass bearing with `atan2(east, north)`. Non-persistent buffers follow the existing U-Net coordinate-grid convention and avoid checkpointing deterministic geometry.

Initialize the four-component default as a usable learned bank rather than four nearly identical subpixel kernels. Use equal mixture logits, Gamma shape 2, mean turn 0, and concentration 1. Initialize component mean lengths in log-spaced pixel units from 1 pixel through half of the smaller grid half-width; use the single value 1 pixel when `K=1`. Set the parameter-head weight from a zero-centered normal distribution with standard deviation 0.01 so the bias describes the initial global bank while context dependence is present from the first forward pass. Store inverse-softplus values in the positive-parameter bias positions. Use `1e-4` as the positive offset for Gamma mean and shape. Record any change to these values in the Decision Log; do not introduce data-dependent initialization in this milestone.

In `forward`, explicitly disable automatic mixed precision around the parameter head and density calculation, cast `query_hidden` and the two bearing features to float32, and use only PyTorch differentiable operations. Recover start bearing as `atan2(movement_features[..., 0], movement_features[..., 1])`. Apply the formulas in the context section, average four subpoints with `logsumexp - log(4)`, and normalize over all cells. Return `[BT, 1, H, W]` float32 log probabilities.

Do not import SciPy in production, sample endpoints, estimate off-grid mass, add component regularizers, sort components, expose component labels as behavioral states, or create a generic distribution interface. Keep any small parameter-transform method private and used directly by `forward` and tests.

Complete the oracle test from Milestone 1. Start with `rtol=1e-4` and `atol=1e-7` for normalized float32 PyTorch probabilities versus float64 SciPy probabilities, record the observed maximum error, and tighten rather than loosen those tolerances if the implementation permits. Add tests showing that north-facing zero-turn kernels peak north and east-facing zero-turn kernels peak east; the center probability is finite and positive; probabilities sum to one; permuting complete component parameter blocks leaves the distribution unchanged; and a selected-cell negative log likelihood backpropagates to the query and every parameter group without non-finite gradients.

At the end of this milestone, the movement decoder works independently of the transformer and agrees with MoveBench's SciPy calculation for a fixed one-component case.

### Milestone 5: Integrate encoder and decoder configuration

Extend `StepLVMAutoregressiveTransformer` with `num_filters`. Select `MovementKernelDecoder` when `decoder == "movement"`. Pass the flattened `[BT, 4]` `movement_features` to that decoder so the exact start bearing defines the animal-relative coordinate frame. The same movement features remain embedded in the sequence; this explicit use is deterministic geometry, not a second learned information path.

Keep the decoder return contract common. Linear and movement decoders receive the query; movement additionally receives movement features. U-Net continues to receive the contextualized image grid, skips, and raw image. Do not create a common decoder base class or force every decoder to accept unused arguments.

Add `ENCODER = "spatial"` and `NUM_FILTERS = 4` to `step_lvm/defaults.py`. Add these CLI surfaces in `train.py`:

    --encoder {trajectory,spatial}
    --decoder {linear,unet,movement}
    --num-filters INTEGER

Keep `--image-stem` for the spatial encoder. It may remain present but unused in trajectory configurations rather than adding conditional argument parsing. At the user-input boundary reject `unet` unless `encoder == "spatial"`, and retain the existing rejection of U-Net with `vit_patch`. Linear and movement decoders support both encoders; spatial movement supports both current image stems subject to their existing grid-size constraints.

Reject `num_filters < 1` during model construction with a clear `num_filters must be positive` error. This validation belongs at the CLI-to-model boundary; internal density code may then assume at least one component.

Set `MODEL_KEYS = ("encoder", "step_lvm_model")` and `CHECKPOINT_VERSION = 4` in `step_lvm/training.py`. Save the new configuration normally. Reject every earlier version with the existing clear `unsupported checkpoint format` error. Test a complete version-4 save and restore for trajectory movement and spatial movement, including optimizer state when used; do not add key rewriting or missing-config defaults.

Update existing tests to import moved encoder symbols from `step_lvm.encoder`. Preserve the exact spatial causal-leakage tests. Add trajectory causal tests with block length four: changing current or future `NEXT_LOC` must not change the current or earlier query/logits, while changing a past `NEXT_LOC` must change a later query/logits in a multi-layer model.

At the end of this milestone, all six meaningful encoder/decoder combinations either run or fail exactly as documented:

    trajectory + linear: supported
    trajectory + movement: supported
    trajectory + unet: rejected
    spatial + linear: supported
    spatial + movement: supported
    spatial + unet: supported only with vitc

### Milestone 6: Complete focused and end-to-end verification

Keep the test organization small. Add one movement-decoder test file and one encoder test file; extend `tests/test_data.py` for target-only behavior; update existing imports rather than cloning existing spatial tests. The intended additions are ten focused test methods, bringing the current 13-test baseline to 23 tests. If the baseline changes before implementation, update this count in the living plan.

The focused suite must cover all of the following observable claims:

- Fixed parameters match MoveBench/SciPy cell probabilities, including quadrature and the Jacobian.
- The grid uses north-up/east-right compass orientation and rotates with the supplied start bearing.
- The center is finite, every output is finite, probabilities sum to one, and gradients reach query-conditioned parameters.
- Complete component permutation does not change the mixture distribution.
- The movement decoder emits and trains on every real timestep with the existing categorical loss.
- The trajectory sequence has exactly `2 + 4*T` tokens and the documented query positions.
- Both encoders preserve target causality and allow prior observed choices to affect later predictions.
- The trajectory dataset calls no raster loader, yet its targets and window metadata match the spatial dataset.
- The compatibility matrix and checkpoint version behavior are exact.
- Existing ViT-C, U-Net, linear, attention, projection, loss, and W&B tests remain green.

Run one-step real-data smokes with `--smoke` for trajectory movement and spatial movement at 1h, 12h, 1d, and 7d. The smoke flag is the only place in this plan where reduced batch size, sequence length, study selection, or training length is allowed. Each run must produce finite loss and a version-4 checkpoint. Resume at least one trajectory and one spatial checkpoint for a second step. Run validation on a CUDA host for one checkpoint of each encoder; trajectory validation must produce scalar results without requiring a raster preview.

Finally, profile the exact production dimensions `B=4`, `T=128`, `H=W=101`, `d_model=768`, four layers, and 12 heads on an A100. Use all 512 timesteps as real in the synthetic resource probe. Measure both trajectory movement and spatial movement with `K=4`, including forward, backward, optimizer step, peak allocated GPU memory, and median step time after warm-up. Do not substitute smaller production shapes. Acceptance requires finite loss and gradients and memory below the available 80 GB; record the measured numbers rather than setting an unsupported speed target.

### Controlled scientific comparison after implementation

The primary experiment is a matched pair, not a large architecture sweep:

    encoder=trajectory, decoder=movement, num_filters=4
    encoder=spatial,    decoder=movement, num_filters=4

Use identical study selection, timescale, train/validation splits, window length, transformer settings, optimizer settings, seed, step budget, and checkpoint-selection rule. Train a separate matched pair per timescale. Compare the existing temporal and held-out-individual validation negative log likelihood at the best checkpoint. Report both splits rather than selecting whichever favors one encoder.

Use `K=1` as the unimodal structured baseline and `K=2` as a small multimodal sensitivity check if compute permits. `K=4` remains the primary model. Do not run `K=8` unless K=4 shows evidence that all components are used and held-out likelihood is still limited by unresolved multimodality. Do not interpret component index across samples as a stable behavior label because mixture components are permutation-invariant.

The existing spatial U-Net and linear decoder results are useful external baselines, but they do not replace the matched movement-decoder pair. A spatial advantage in this experiment means current environment information improves prediction under the same structured movement head. It does not yet prove candidate-level habitat selection, because the movement head can only express `K` smooth modes. That stronger claim requires the future additive spatial residual.

## Concrete Steps

Run all commands from `/data/vision/beery/scratch/justin/steppy2`. Direct commands on this host require the movebench2 library path:

    cd /data/vision/beery/scratch/justin/steppy2
    STEP_LVM_ENV=/data/vision/beery/scratch/justin/micromamba/envs/movebench2
    export LD_LIBRARY_PATH="$STEP_LVM_ENV/lib:${LD_LIBRARY_PATH:-}"

Before editing, record the baseline:

    git branch --show-current
    git rev-parse HEAD
    git status --short --untracked-files=no
    "$STEP_LVM_ENV/bin/python" -m unittest discover -s tests -v

Expected baseline excerpt:

    Ran 13 tests in ...
    OK

After the encoder-only reorganization, run the existing focused regressions before adding new behavior:

    "$STEP_LVM_ENV/bin/python" -m unittest tests.test_model tests.test_unet_decoder tests.test_data -v

After the new implementation, compile and run focused tests:

    "$STEP_LVM_ENV/bin/python" -m compileall -q step_lvm train.py validate.py launch_slurm.py tests
    "$STEP_LVM_ENV/bin/python" -m unittest tests.test_movement_decoder tests.test_encoders tests.test_data tests.test_model tests.test_unet_decoder -v

Then run complete discovery:

    "$STEP_LVM_ENV/bin/python" -m unittest discover -s tests -v

Expected final excerpt if the 13-test baseline is unchanged:

    Ran 23 tests in ...
    OK

Confirm the CLI surface:

    "$STEP_LVM_ENV/bin/python" train.py --help

The help text must list `--encoder {trajectory,spatial}`, `movement` among decoder choices, and `--num-filters` with default 4.

For real-data smokes, create a unique temporary parent so reruns do not collide with the training loop's nonempty-directory protection:

    STEP_LVM_SMOKE_ROOT=$(mktemp -d /tmp/steppy2-movement-smoke.XXXXXX)

For each timescale in `1h 12h 1d 7d`, run both commands, replacing `TIMESCALE` and giving each run a distinct directory:

    "$STEP_LVM_ENV/bin/python" train.py --smoke --no-val --wandb-project "" --timescale TIMESCALE --encoder trajectory --decoder movement --num-filters 4 --run-dir "$STEP_LVM_SMOKE_ROOT/trajectory_TIMESCALE"
    "$STEP_LVM_ENV/bin/python" train.py --smoke --no-val --wandb-project "" --timescale TIMESCALE --encoder spatial --decoder movement --num-filters 4 --run-dir "$STEP_LVM_SMOKE_ROOT/spatial_TIMESCALE"

Each command should print a finite step-1 loss and create `checkpoints/step_1.pt` plus `checkpoints/last.pt`. Resume one of each mode with `--resume .../last.pt --max-steps 2`; it must write step 2 without changing the restored configuration.

On a CUDA validation host, run:

    "$STEP_LVM_ENV/bin/python" validate.py --checkpoint PATH_TO_TRAJECTORY_STEP_1
    "$STEP_LVM_ENV/bin/python" validate.py --checkpoint PATH_TO_SPATIAL_STEP_1

Each must write a finite validation JSON. The trajectory run may omit the W&B prediction image but must log the same scalar loss keys.

Use the existing Slurm rendering and submission helpers for the A100 resource probe. The probe must construct both encoder modes with exact production settings, build an all-real synthetic batch of the correct schema, run one warm-up plus at least three measured training steps, synchronize CUDA around timings, and print for each mode:

    encoder=trajectory decoder=movement batch=4 timesteps=128 finite_loss=True finite_gradients=True peak_gib=... median_step_s=...
    encoder=spatial decoder=movement batch=4 timesteps=128 finite_loss=True finite_gradients=True peak_gib=... median_step_s=...

Store the short Slurm output path and job ID in `Artifacts and Notes`. Temporary profiling scripts belong under `/tmp`, not in the repository.

At every milestone, inspect only relevant diffs and update this plan:

    git diff -- step_lvm/encoder.py step_lvm/model.py step_lvm/decoder.py step_lvm/data.py step_lvm/training.py step_lvm/defaults.py train.py validate.py step_lvm/wandb_logging.py tests execplans/conditional_movement_kernel_decoder.md
    git status --short

## Validation and Acceptance

The implementation is accepted only when all of the following are observable.

First, the old model paths remain intact. Fresh `spatial + linear` and `spatial + unet` models produce the same output shapes and causal behavior as the baseline, and all pre-existing tests pass after imports move to `step_lvm.encoder`.

Second, `trajectory + movement` consumes batches with no `x` or `map_valid`, performs no raster read, and still produces `[B, T, 10,201]` logits, `[B, T, 101, 101]` heatmaps, and finite categorical loss. Its targets, scale, movement features, times, taxon values, and window membership match the spatial dataset for the same configuration.

Third, a one-component fixed decoder agrees with the independent MoveBench/SciPy grid mass after normalization within a tolerance justified by float32 versus float64. The test must be sensitive to removal of `-log(r)` and to using cell centers instead of 2 by 2 subcells. Every predicted grid sums to one in probability space, including the center-heavy case.

Fourth, all movement parameters are truly conditional. A selected-cell loss must produce nonzero gradients in the query input and parameter-head weights, and changing causal context must change at least one kernel grid. No current or future target may change an earlier or current prediction; a prior target must be able to change a later prediction.

Fifth, configuration behavior is explicit. The five supported combinations run, trajectory U-Net fails at construction with a clear message, spatial patch U-Net retains its clear rejection, `num_filters` is stored in configuration and checkpoint, and version-3 or earlier checkpoints are rejected rather than partially loaded.

Sixth, all eight real-data movement smokes are finite, checkpoint save and resume work for both encoders, and CUDA validation works without requiring trajectory raster previews. Reduced smoke settings must not be presented as production performance evidence.

Seventh, exact production-shape A100 probes for both encoders finish below 80 GB with finite forward and backward values. Record measured peak memory and time. If either fails, do not reduce `B`, `T`, studies, or sequence length as the production fix; update `Surprises & Discoveries`, diagnose the `[BT, K, quadrature, H, W]` intermediates, and optimize the equivalent log-density calculation before accepting the implementation.

The later scientific result is separate from implementation acceptance. A spatial model need not beat the trajectory model in a smoke test. The claim of environmental benefit may be made only after matched full training and held-out comparison as specified above.

## Idempotence and Recovery

All source edits are ordinary tracked-file changes and can be applied incrementally. Run tests after each milestone so the last passing state is clear. Never reset or overwrite unrelated worktree changes. If a touched file changes concurrently, stop, inspect its current diff, and merge only the scoped edits.

Dataset cache versioning makes spatial and trajectory caches safe to rebuild. Do not delete old caches; the changed version and encoder digest naturally choose new cache files. Failed smoke runs use unique `mktemp` directories, so retry in a new directory rather than deleting an uncertain run directory.

The deterministic quadrature buffers are non-persistent and are recreated when a model is constructed. A checkpoint interrupted during save remains protected by the existing atomic temporary-file and hard-link logic. Version-4 restore is exact; earlier versions intentionally fail before model state is applied.

If the MoveBench oracle test fails, compare one component and one sample before debugging mixtures. Check, in order, north/east coordinate orientation, start-bearing convention, subcell offsets, Gamma mean-to-scale conversion, von Mises normalization, `1/r`, component mixing, quadrature averaging, and final grid normalization. Do not loosen tolerance until the discrepancy is understood.

If mixed precision produces non-finite output, confirm that autocast is disabled around both the parameter head and all density operations and that the geometry buffers are float32. Do not clamp logits or silently replace non-finite values. If very large learned concentration is the cause despite the stable `i0e` formula, record evidence before adding a justified parameter bound.

If component collapse occurs during long training, first compare K=1, K=2, and K=4 held-out likelihood and inspect effective mixture weights. Component collapse is not an implementation failure if the data support fewer modes. Do not add entropy or diversity losses unless a separate experiment shows they improve held-out prediction without inventing modes.

## Artifacts and Notes

The initial full-suite evidence from the required environment was:

    Ran 13 tests in 1.662s
    OK

The exact implementation-start state recorded at 2026-07-23 00:37:12Z was:

    branch: main
    HEAD: 096e1fbaf0ad23cfea241a4d3f196f966c61b39e
    git status --short --untracked-files=no: no output
    git diff --exit-code: exit 0, no output
    git diff --cached --exit-code: exit 0, no output

The relevant pre-existing untracked source and plan paths were `AGENTS.md`, `PLANS.md`, `execplans/conditional_movement_kernel_decoder.md`, `tests/test_data.py`, `tests/test_model.py`, and `tests/test_wandb_logging.py`. Other pre-existing untracked caches, run outputs, logs, and scratch artifacts remain user-owned and out of scope. `tests/test_unet_decoder.py` and all production source files were tracked and unchanged.

The required movebench2 baseline command and result were:

    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib \
        /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python \
        -m unittest discover -s tests -v

    Ran 13 tests in 1.691s
    OK

The only diagnostic was PyTorch's existing `norm_first=True` nested-tensor warning from `step_lvm/model.py`; it did not fail a test.

Milestone 1's pre-implementation oracle command and expected failure were:

    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib PYTHONDONTWRITEBYTECODE=1 /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python -m unittest tests.test_movement_decoder -v

    ImportError: cannot import name 'MovementKernelDecoder' from 'step_lvm.decoder'
    Ran 1 test in 0.000s
    FAILED (errors=1)

Milestone 2's spatial regression and wrapper-level results were:

    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib PYTHONDONTWRITEBYTECODE=1 /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python -m compileall -q step_lvm train.py validate.py launch_slurm.py tests
    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib PYTHONDONTWRITEBYTECODE=1 /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python -m unittest tests.test_model tests.test_unet_decoder tests.test_data -v

    Ran 11 tests in 1.565s
    OK
    spatial linear: (1, 2, 289), finite_loss=True
    spatial unet: (1, 2, 289), finite_loss=True

Milestone 3's target-only data evidence was:

    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib PYTHONDONTWRITEBYTECODE=1 /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python -m unittest tests.test_data -v

    Ran 3 tests in 0.072s
    OK
    high-latitude and antimeridian target_rowmajor: 5145
    trajectory LayerIO.load_layer calls: 0
    broader non-movement regressions: 14 tests passed in 1.613s

Milestone 4's standalone decoder evidence was:

    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib PYTHONDONTWRITEBYTECODE=1 /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python -m unittest tests.test_movement_decoder -v

    Ran 4 tests in 0.049s
    OK
    maximum absolute SciPy oracle error: 5.96046448e-08
    maximum relative SciPy oracle error: 1.06854554e-06
    committed oracle tolerances: rtol=2e-6, atol=1e-8
    MovementKernelDecoder(768, (101, 101), 4) parameters: 15,380
    persistent state keys: parameter_head.weight, parameter_head.bias
    output under bfloat16 autocast: float32, finite, normalized
    component permutation and all five parameter-group gradient checks: passed
    complete discovery after Milestone 4: 18 tests passed in 1.634s

Milestone 5's integration and checkpoint evidence was:

    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib PYTHONDONTWRITEBYTECODE=1 /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python -m unittest tests.test_encoders -v

    Ran 5 tests in 1.940s
    OK
    supported: trajectory linear/movement; spatial linear/movement/unet; spatial vit_patch movement
    rejected: trajectory unet; spatial vit_patch unet; num_filters=0
    version-4 trajectory/spatial movement model and AdamW restore: passed

    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib PYTHONDONTWRITEBYTECODE=1 /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python -m unittest discover -s tests -v

    Ran 23 tests in 2.313s
    OK
    train.py --help: --encoder {trajectory,spatial}, --decoder {linear,unet,movement}, --num-filters

Milestone 6's final local verification commands and results were:

    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib PYTHONDONTWRITEBYTECODE=1 /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python -m compileall -q step_lvm train.py validate.py launch_slurm.py tests
    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib PYTHONDONTWRITEBYTECODE=1 /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python -m unittest tests.test_movement_decoder tests.test_encoders tests.test_data tests.test_model tests.test_unet_decoder -v
    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/steppy2-final-mpl /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python -m unittest discover -s tests -v
    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib PYTHONDONTWRITEBYTECODE=1 /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python train.py --help

    compileall: exit 0, no output
    focused suite: 21 tests passed in 2.289s
    complete discovery: 23 tests passed in 2.290s
    CLI contract: present with the approved choices and defaults

A delegated auditor independently reran complete discovery with the same movebench2 Python, `PYTHONDONTWRITEBYTECODE=1`, and `MPLCONFIGDIR=/tmp/steppy2-verification-mpl`: 23 tests passed in 2.389 seconds. A separate causal audit reran 23 tests successfully in 2.731 seconds. Only the pre-existing `norm_first=True` nested-tensor warning appeared.

The real-data smoke parent was `/tmp/steppy2-movement-smoke.6rSEQe`. The exact command pair was run for each `TIMESCALE` in `1h 12h 1d 7d`:

    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python train.py --smoke --no-val --wandb-project "" --timescale TIMESCALE --encoder trajectory --decoder movement --num-filters 4 --run-dir /tmp/steppy2-movement-smoke.6rSEQe/trajectory_TIMESCALE
    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python train.py --smoke --no-val --wandb-project "" --timescale TIMESCALE --encoder spatial --decoder movement --num-filters 4 --run-dir /tmp/steppy2-movement-smoke.6rSEQe/spatial_TIMESCALE

    timescale    trajectory step-1 loss    spatial step-1 loss
    1h           2.381682872772217          2.472653865814209
    12h          4.065006256103516          4.557104110717773
    1d           2.3861052989959717         2.4773616790771484
    7d           2.15665602684021           2.2955100536346436

All eight commands exited 0 and wrote `checkpoints/step_1.pt` plus `checkpoints/last.pt`. Each checkpoint is version 4 with `encoder`, `step_lvm_model`, and optimizer state; paired trajectory/spatial dataset sizes match at each timescale. The 7d smoke fixture supplied one real timestep in its sampled window. This was the plan-authorized smoke path, not a production-shape profile.

Resume used:

    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python train.py --resume /tmp/steppy2-movement-smoke.6rSEQe/trajectory_1h/checkpoints/last.pt --max-steps 2
    env LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python train.py --resume /tmp/steppy2-movement-smoke.6rSEQe/spatial_1h/checkpoints/last.pt --max-steps 2

Both commands exited 0, wrote `step_2.pt`, advanced optimizer state from step 1 to 2, and left `last.pt` hard-linked to step 2. Checkpoint version 4 and the original encoder, movement decoder, and four-filter configuration were preserved; only the requested resume/max-step run fields changed.

CUDA validation used one copied step-1 checkpoint from each 1h smoke:

    /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python validate.py --checkpoint /data/vision/beery/scratch/justin/steppy2/.cache/step_lvm_cuda_validation/trajectory_1h/checkpoints/step_1.pt
    /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python validate.py --checkpoint /data/vision/beery/scratch/justin/steppy2/.cache/step_lvm_cuda_validation/spatial_1h/checkpoints/step_1.pt

Both commands exited 0 and wrote `validation/step_1.json`. Trajectory losses were `test_temporal=4.6691542863845825`, `test_individual=2.5035048127174377`, and mean `3.58632954955101`; spatial losses were `test_temporal=5.125871777534485`, `test_individual=2.7697619795799255`, and mean `3.947816878557205`. Each split scored two smoke examples. W&B was disabled; scalar validation was independent of previews, and the trajectory path requested no raster preview.

Slurm job `1147950` (`steppy2-movement-profile`) completed with exit code 0 in 1 minute 51 seconds on `NVIDIA A100-SXM4-80GB` (79.3 GiB, PyTorch 2.10.0+cu128). Its output is `.cache/step_lvm_profiles/conditional-movement-1147950.out`. The submitted temporary probe constructed both encoders at exact `B=4, T=128, H=W=101, d_model=768`, four layers, 12 heads, and `K=4`; marked all 512 timesteps real; and synchronized one warm-up plus three measured forward/backward/AdamW steps. The retained output prints:

    encoder=trajectory decoder=movement batch=4 timesteps=128 finite_loss=True finite_gradients=True peak_gib=3.0989 median_step_s=0.0459
    encoder=spatial decoder=movement batch=4 timesteps=128 finite_loss=True finite_gradients=True peak_gib=11.9118 median_step_s=0.1638

The retained log does not itself print every construction dimension or iteration count, so the exact submitted construction is recorded above for provenance. The local host had no CUDA device; both production profiling and validation ran on the A100 allocation. No production dimension or dataset was reduced to pass the resource gate.

The current production geometry and empirical target summary are:

    output grid: 101 x 101
    center: row 50, column 50
    row direction: south
    column direction: east
    valid training targets: 826,372 / 832,096 windows (about 99.3%)
    median target radius: about 2.24 pixels
    center-cell targets: about 29%

A real smoke-study item from `Batbayar_26c82518_raw_merged`, 1h, sequence length 8 had 64 AlphaEarth bands, 1,145.67 meters per pixel, and targets concentrated near the center. These values justify explicit center-cell tests but do not justify a discrete zero-movement component without checking physical zero lengths.

The primary literature informing the design is embedded in `Context and Orientation`. The most direct local numerical source is the installed MoveBench file:

    /data/vision/beery/scratch/justin/movebench/movebench/bench/executors/ssf_grid.py

Its private SciPy routine is a test oracle only. Production code remains in this repository and uses PyTorch.

Final evidence above includes the parameter count, oracle error, focused and full tests, all-timescale smoke losses, version-4 resume, CUDA validation JSON values, and exact A100 job, GPU, memory, and timing results.

## Interfaces and Dependencies

Use existing dependencies only: PyTorch, einops, MoveBench, NumPy/SciPy in tests through MoveBench, pandas, pyproj, rasterio, and the current W&B/matplotlib validation stack. Do not add a package dependency.

In `step_lvm/decoder.py`, define:

    class MovementKernelDecoder(nn.Module):
        def __init__(self, d_model, output_hw, num_filters=4):
            ...

        def forward(self, query_hidden, movement_features):
            ...

The input contracts are:

    query_hidden: [BT, d_model]
    movement_features: [BT, 4]
    return: [BT, 1, H, W] float32 normalized log cell probabilities

`movement_features[:, 0]` is sine of start bearing and `movement_features[:, 1]` is cosine. The other two columns remain part of the transformer context but are not used directly in coordinate rotation.

In `step_lvm/encoder.py`, retain these moved public names:

    VITC_MODEL
    VITC_HIDDEN_DIM
    AlphaEarthViTCStem
    AlphaEarthViTPatchStem
    HierarchicalTaxonEmbedding
    StepLVMSpacetimeEmbedding
    make_step_lvm_attention_mask

Add:

    class TrajectoryEncoder(nn.Module):
        num_image_tokens: int
        image_grid_hw: tuple[int, int]

        def forward(self, batch, *, return_spatial_features=False):
            ...

    class SpatialEncoder(nn.Module):
        num_image_tokens: int
        image_grid_hw: tuple[int, int]

        def forward(self, batch, *, return_spatial_features=False):
            ...

Both return at least:

    {
        "sequence": Tensor[B, sequence_length, d_model],
        "step_query_positions": Tensor[T],
    }

When `return_spatial_features` is true, `SpatialEncoder` also returns the existing flattened `image_skips` tuple and `image` tensor for U-Net. Configuration prevents that request for `TrajectoryEncoder`.

In `step_lvm/data.py`, add:

    class ChipDataset(...):
        def target_rowmajor(self, idx):
            ...

    class AllStudyStepSequenceDataset(...):
        def __init__(..., include_environment, ...):
            ...

`target_rowmajor` returns one scalar long-compatible row-major target without reading a raster. A trajectory item omits `x` and `map_valid`; every other current key remains.

Extend `StepLVMAutoregressiveTransformer.__init__` with `num_filters`. Extend its `forward` with `movement_features`, required only by the movement branch. Preserve the returned dictionary keys `hidden`, `query_hidden`, `next_step_logits`, `next_step_heatmaps`, optional `target_loc_rowmajor`, and optional `loss`.

The final checkpoint contract is version 4 with top-level model-state keys:

    encoder
    step_lvm_model

The final fresh-run CLI contract is:

    --encoder {trajectory,spatial}       default: spatial
    --decoder {linear,unet,movement}     default: unet
    --num-filters INTEGER                default: 4

No kernel-family flag, habitat-summary encoder, hybrid residual decoder, old-checkpoint adapter, component regularizer, or component-state interpretation belongs in this implementation.

Revision note, 2026-07-22: Initial plan created after a complete production-code and MoveBench trace, primary-literature review, numerical-reference audit, and user alignment. It specifies fully context-conditioned paired Gamma-von Mises filters, recommends four filters in pixel units, removes the habitat-summary encoder, retains matched trajectory and spatial transformers, and preserves a future additive habitat seam without implementing it. No production code was changed.

Revision note, 2026-07-22 review pass: Clarified the conditional independence inside paired filters, corrected the deepSSF comparison, made initialization and oracle tolerances prescriptive, required positive filter count, and explicitly preserved all output cells. No production code was changed.

Revision note, 2026-07-23 implementation start: Re-read the repository instructions, `PLANS.md`, the complete approved plan, current production source, and all current tests; recorded the exact clean tracked/staged Git state, relevant user-owned untracked paths, and the independently rerun 13-test baseline before any production edit. No production code was changed.

Revision note, 2026-07-23 Milestone 1: Added the fixed-parameter MoveBench/SciPy oracle test and recorded its intended pre-implementation import failure. Production code remains unchanged.

Revision note, 2026-07-23 Milestone 2: Moved encoder construction to `step_lvm/encoder.py`, introduced the zero-image trajectory path and ordinary transformer layer for that path, updated the spatial wrapper and imports, moved checkpoint namespace/version together, and recorded passing spatial regressions and direct forward evidence.

Revision note, 2026-07-23 Milestone 3: Factored one AEQD geometry path for spatial and target-only chips, made environment loading and collation conditional, versioned and keyed dataset caches by encoder, made validation scalar-only when rasters are absent, and recorded exact target parity plus zero-raster-read evidence.

Revision note, 2026-07-23 Milestone 4: Implemented the single-head conditional Gamma-von Mises mixture with four-point cell quadrature, the polar Jacobian, stable float32 log densities, non-persistent geometry, prescribed initialization, and normalized grid output; tightened and passed the independent oracle plus orientation, center, permutation, and gradient tests.

Revision note, 2026-07-23 Milestone 5: Integrated the movement head with both concrete encoders and raw bearing features, completed the CLI/default and positive-filter validation surfaces, verified all supported and rejected combinations, added exact trajectory causality tests, and demonstrated optimizer-inclusive version-4 save/restore for both movement encoders with a 23-test green suite.

Revision note, 2026-07-23 Milestone 6 and completion: Ran all eight real-data smokes, resumed both encoder modes, validated both on CUDA, measured exact production-shape forward/backward/optimizer memory and timing on an A100, reran focused and full tests, corrected stale context, incorporated three independent read-only audits, and recorded every acceptance result. All implementation gates passed; the matched long-training scientific comparison remains future work rather than an implementation claim.
