# Add a causal per-timestep query-conditioned U-Net decoder

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` must remain current as implementation proceeds.

This plan must be maintained in accordance with `PLANS.md` at the repository root. It was written against commit `577b073`, initially investigated on 2026-07-21, and refreshed against the working tree on 2026-07-22.

## Purpose / Big Picture

Step-LVM currently predicts each animal endpoint with a linear classifier over 10,201 independent grid cells. After this change, a fresh model can instead use a shared U-Net/FPN-style spatial decoder that combines the current map’s spatial feature pyramid with the causal transformer state for that timestep. “FPN” means feature pyramid network: a top-down decoder that adds projected encoder features at matching spatial resolutions.

Every timestep in every context window will be decoded. Given a batch with shape `[B, T, ...]`, the model will produce categorical logits with shape `[B, T, 10,201]` and a corresponding spatial view `[B, T, 101, 101]`. Training will continue to supervise every real, non-padding timestep. The decoder will be shared across timesteps; there will not be a separate set of decoder parameters for each position in the context window.

Past observed choices remain teacher-forced categorical location tokens during training. “Teacher-forced” means that the ground-truth choices from prior timesteps, rather than the model’s sampled predictions, are placed in the context. Those earlier choices continue to condition later queries and represent evidence about the individual animal’s preferences. Recursive rollout and multi-step generation are explicitly outside this plan.

The user will be able to choose `--decoder linear` or `--decoder unet`. Both choices will preserve the same output and loss interface, allowing controlled comparisons without duplicating training or evaluation code.

## Progress

- [x] (2026-07-21 21:57Z) Read `PLANS.md`, the model, attention mask, data pipeline, training path, checkpoint logic, validation path, launcher, current tests, output-head notes, and representative run configuration.
- [x] (2026-07-21 21:57Z) Confirmed the requested semantics: categorical output, one-step prediction, all-timestep decoding and supervision, all intended timescales, legal invalid-map output cells, selectable decoder, and no old-checkpoint compatibility.
- [x] (2026-07-21 21:57Z) Derived the exact ViT-C feature pyramid, causal information paths, proposed decoder widths, and initial compute and memory estimates.
- [x] (2026-07-21 21:57Z) Recorded the test failures and dirty working-tree changes present during the initial investigation; the refreshed baseline is documented below.
- [x] (2026-07-22 15:28Z) Corrected the multi-layer causal analysis: past choices reach later contextualized image-token grids through current `TIME`/`MOVE` states, while current and future targets remain blocked.
- [x] (2026-07-22 15:28Z) Compared the design with primary U-Net, TransUNet, DPT, FPN, FiLM, guided-diffusion, and CoordConv sources and recorded the architectural precedents in this plan.
- [x] (2026-07-22 15:28Z) Received user approval for the final contextualized-bottleneck, per-stage FiLM, additive-skip, coordinate-aware design and for placing both decoder implementations in `step_lvm/decoder.py`.
- [x] (2026-07-22 15:28Z) Refreshed the repository baseline: no tracked source diff remained after Git refreshed its index, validation now uses `forward_batch(..., loss_final_only=True)`, and all five current tests pass.
- [x] (2026-07-22 18:59Z) Re-checked the implementation baseline at `main` commit `649576516ce74852c7f51b8788cf3e8cf63e172b`: staged and unstaged tracked diffs were empty, 451 pre-existing untracked paths were present, the focused attention test passed 1/1, and full discovery passed 5/5. The exact status fingerprint and commands are recorded below; all pre-existing untracked paths remain out of scope.
- [x] (2026-07-22 19:08Z) Added `LinearCellDecoder`, the fixed-width contextualized query-conditioned U-Net, its five per-resolution FiLM blocks, projected additive skips, and one non-persistent east/north coordinate grid in `step_lvm/decoder.py`; standalone shape and autograd checks reached the query, bottleneck, all three skips, and raw input.
- [x] (2026-07-22 19:08Z) Reorganized `AlphaEarthViTCStem` by resolution and added `forward_with_skips` while preserving the ordinary two-value `forward` contract and the exact 2,719,680-parameter count; a production-shape probe returned skips at `51 × 51`, `26 × 26`, and `13 × 13`.
- [x] (2026-07-22 19:14Z) Integrated both decoders after the causal transformer, converged them on one all-timestep heatmap/logit/loss path, wired ViT-C spatial inputs only for U-Net, added the exact patch-stem rejection, exposed `--decoder` with U-Net as default, and incremented checkpoints to version 3.
- [x] (2026-07-22 19:23Z) Added exactly the eight approved `unittest` behaviors in the new `tests/test_unet_decoder.py`; no existing test file was modified. The focused suite passes 8/8, including two-layer causal blocking and prior-target conditioning probes.
- [x] (2026-07-22 19:32Z) Ran exact compilation, focused 8/8 tests, existing 1/1 attention regression, full 13/13 discovery, finite one-step linear and U-Net smokes, and a U-Net checkpoint resume from step 1 through step 2 with decoder selection and checkpoint version 3 preserved.
- [x] (2026-07-22 19:32Z) Ran fresh one-step U-Net smokes for 1h, 12h, 1d, and 7d at the permitted smoke shape `batch_size=1`, `sequence_len=2`; every run saved a version-3 checkpoint and reported finite loss.
- [x] (2026-07-22 19:32Z) Profiled both decoders on an A100-SXM4-80GB at the unchanged production shape `B=4,T=128` with bfloat16 forward, backward, and AdamW step after warm-up; both produced all 512 maps with finite loss and gradients and fit in memory.
- [ ] Train linear and U-Net models from scratch in distinct run directories and compare existing temporal and held-out-individual validation NLL. This remains the explicitly eventual long-running experiment; no long training run was submitted by this implementation task.

## Surprises & Discoveries

- Observation: The existing attention mask already has the correct causal semantics for both decoder inputs.
  Evidence: For timestep `t`, `STEP_QUERY_t` can directly read the prefix, all earlier timestep blocks, and the current `TIME`, `MOVE`, and image tokens. It cannot read `NEXT_LOC_t` or future blocks. Current image-token rows cannot directly read earlier blocks, the current target, or future blocks.

- Observation: Final transformer image-token states do contain causally valid trajectory history in a multi-layer transformer, despite their restricted direct-attention rows.
  Evidence: At the first transformer layer, current `TIME_t` and `MOVE_t` states can absorb all earlier timestep blocks, including earlier `NEXT_LOC` choices. At the second and later layers, current image-token rows can read those updated `TIME_t` and `MOVE_t` states. The path is therefore `past NEXT_LOC -> current TIME/MOVE after layer 1 -> current IMAGE after layer 2+`. The production model has four layers. In a four-layer synthetic perturbation probe, changing a past target changed the later image grid and query (`max |difference|` approximately `0.0667` and `0.1249`), while changing the current or future target produced exact zero differences in both.

- Observation: The contextualized image-token grid and query state carry complementary information and both are needed.
  Evidence: The 49 final image-token states retain spatial identity while incorporating global current-map context and causal history through the multi-layer path. `STEP_QUERY_t` directly aggregates current observations and prior choices into a global decision state. Replacing the contextualized grid with the raw stem bottleneck would discard a verified causal spatial pathway; omitting the query would weaken the direct conditioning path.

- Observation: The input and target grids are exactly aligned.
  Evidence: `step_lvm/data.py` creates a start-centered, north-up azimuthal-equidistant grid. Increasing column means east, increasing row means south, and cell `(50, 50)` is the current location in a `101 × 101` chip. The target is the endpoint’s row-major cell on that same grid.

- Observation: The model input contains 65 spatial channels in production.
  Evidence: The data supplies 64 AlphaEarth embedding bands. `forward_batch` appends one validity channel formed from `map_valid`, producing `[B, T, 65, 101, 101]`.

- Observation: The same cell-space architecture must handle broad physical pixel-scale ranges, but each timescale is trained as a separate model and scale is explicit conditioning.
  Evidence: Current training metadata uses the same `101 × 101` grid for every timescale. Measured pixel scales range from about 0.91 to 1,217 metres per cell for 1h, 1.94 to 11,564 metres for 12h, 2.17 to 18,503 metres for 1d, and 2.76 to 64,955 metres for 7d. The logarithmic pixel-scale prefix reaches both contextualized image states and the query; per-stage FiLM then exposes the query conditioning throughout the decoder. This range is a modeling challenge to validate, not by itself a reason to add timescale-specific decoder branches or experts.

- Observation: Sequence occupancy differs sharply by timescale.
  Evidence: Approximately 93.9% of 1h windows are full length 128, compared with 68.4% for 12h, 47.7% for 1d, and 0.9% for 7d. The decoder must operate on arbitrary padded `T` and rely on `real_mask`, not assume every batch element has 128 real steps.

- Observation: Additive skip fusion is materially cheaper than concatenation at the production context size.
  Evidence: With `B=4` and `T=128`, concatenating a 64-channel decoder feature, 65-channel raw input, and two coordinates at `101 × 101` would create roughly 1.27 GiB of values in bfloat16 for that tensor alone. Projecting each source to 32 channels and adding them avoids that expansion.

- Observation: Replacing the classifier need not increase parameter count.
  Evidence: The current stem has 2,719,680 parameters and the current linear output head has 7,844,569. The proposed fixed-width decoder is approximately 4.28 million parameters, making the estimated complete U-Net model about 43.6 million parameters versus 47.2 million currently. This does not imply lower runtime: dense high-resolution convolutions are substantially more expensive than the current linear head.

- Observation: The implemented decoder matches the planned parameter estimate and all approved inputs are differentiable in a direct probe.
  Evidence: `QueryConditionedUNetDecoder(768, 65, (101, 101))` has 4,279,457 parameters. A reduced `17 × 17` squared-logit backward pass produced nonzero gradients for the query, contextualized bottleneck, each of the three encoder skips, and the raw image. The registered coordinate buffer was absent from `state_dict`, and its center, west, and north values were exactly `(0,0)`, `(-1,0)`, and `(0,1)`.

- Observation: Production feasibility must be measured rather than inferred from parameter count.
  Evidence: The proposed decoder’s principal feature maps occupy roughly 630 MiB in bfloat16 at `B=4, T=128`, before residual-block intermediates, gradients, convolution workspaces, and optimizer state. Its estimated decoder work is approximately 500 billion multiply-accumulates per full batch.

- Observation: The current process has no CUDA-visible GPU, while the configured Slurm cluster advertises the exact A100 80 GB hardware required by the production gate.
  Evidence: On host `beery-l40s-1.csail.mit.edu`, PyTorch 2.10.0+cu128 reported `cuda_available=False` and zero devices, and `nvidia-smi` reported no devices. The corrected Slurm job `1144817` then completed with exit `0:0` on `beery-a100-1`, reporting an `NVIDIA A100-SXM4-80GB` with 79.2507 GiB. At `B=4,T=128`, linear peaked at 11.2836 GiB with a 0.2095-second median step, while U-Net peaked at 22.8268 GiB with a 0.5072-second median step. Both had finite loss and gradients and produced all 512 heatmaps.

- Observation: The first A100 submission did not execute the profiler, but the corrected resubmission completed normally.
  Evidence: Job `1144813` exited at Python parse time because literal diff `+` markers remained in the inline script, so it provided no model evidence. The exact payload was corrected before job `1144817`; that job completed in 80 seconds and produced both warm-up-plus-three-measurement results.

- Observation: The smoke dataset and all four timescale raster indices are readable, but direct training CLI invocations need the movebench2 library directory prepended on this host.
  Evidence: The configured `/archive/vision/beery/movebench/` root, smoke study `Batbayar_26c82518_raw_merged`, taxonomy CSV, and 1h, 12h, 1d, and 7d AlphaEarth index files all exist. Invoking `train.py --help` with only the environment Python failed because system `libstdc++.so.6` lacks `CXXABI_1.3.15`; prepending `/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib` made the command pass. `launch_slurm.py` already exports this same library path.

- Observation: Every real-data smoke and the version-3 U-Net resume completed on CPU with finite loss.
  Evidence: Linear 1h loss was 9.195381; U-Net losses were 9.478197 at 1h, 9.767063 at 12h, 9.557610 at 1d, and 9.126407 at 7d. Each fresh run used configuration `batch_size=1`, `sequence_len=2`, saved a version-3 step-1 checkpoint, and preserved `decoder=unet` where selected. Resuming the U-Net 1h checkpoint wrote step 2 successfully. The sampled 7d batch contained one real timestep, consistent with the previously measured sparse 7d sequence occupancy; padded/all-timestep behavior is covered independently by the focused tests.

- Observation: The current test and validation baselines changed after the initial investigation and are now clean.
  Evidence: On 2026-07-22, `python -m unittest discover -s tests -v` ran five tests and all passed. `validate.py` now imports and calls `forward_batch(..., loss_final_only=True)` directly. The implementation must refresh these baselines again rather than relying on the earlier failure count.

- Observation: The approved causal information paths remain observable after the U-Net is integrated.
  Evidence: With two transformer layers and dropout disabled, changing current and future `NEXT_LOC` inputs left the current contextualized image grid, current-or-earlier queries, and current-or-earlier logits exactly equal. Changing a past `NEXT_LOC` left the earlier grid, query, and logits exactly equal while changing all three later tensors. The focused suite passed all eight tests in 1.437 seconds, and full discovery passed all thirteen tests in 2.109 seconds.

- Observation: Worktree state can change while this living plan is being discussed.
  Evidence: The initial investigation saw tracked edits in the training and validation path. On 2026-07-22, a refreshed `git status --short --untracked-files=no` reported no tracked changes, and the validation refactor was complete. The implementer must treat the status and diffs observed immediately before editing as authoritative and preserve any changes then present.

- Observation: The exact implementation-start baseline differs from the commit against which this plan was approved, but the relevant tracked source still matches the approved interfaces.
  Evidence: Immediately before the first plan edit on 2026-07-22 at 18:59Z, the branch was `main` at `649576516ce74852c7f51b8788cf3e8cf63e172b`; both `git diff` and `git diff --cached` were empty. `git status --porcelain=v1 --untracked-files=all` contained 451 pre-existing untracked paths and its NUL-delimited SHA-256 fingerprint was `74860bd8b227c8d6248dee28bf3e58e20072d8f9e294edea0e06c42a1017b645`. Relevant untracked files included this ExecPlan and the three existing test files, so they must be preserved and excluded from feature commits unless explicitly changed by this plan.

## Decision Log

- Decision: Apply one shared U-Net decoder to every `B × T` timestep, not only the final timestep.
  Rationale: Every real timestep remains supervised, and every timestep must produce a spatial categorical map.
  Date/Author: 2026-07-21, user and Codex.

- Decision: Preserve a single categorical distribution over all 10,201 cells.
  Rationale: The decoder changes how logits are produced, not the target representation or likelihood.
  Date/Author: 2026-07-21, user.

- Decision: Preserve teacher-forced prior `NEXT_LOC` tokens exactly as they are.
  Rationale: Prior decisions already provide causal individual-level preference evidence. Spatially redesigning their input embedding would broaden the experiment and confound the output-decoder comparison.
  Date/Author: 2026-07-21, user clarification and Codex.

- Decision: Limit inference scope to one-step prediction.
  Rationale: Recursive sampling, feeding predicted choices back into context, and rollout calibration are separate questions.
  Date/Author: 2026-07-21, user.

- Decision: Leave data generation, sequence construction, attention masking, taxonomy conditioning, movement features, loss targets, and sampling unchanged.
  Rationale: The experiment is intended to isolate the decoder.
  Date/Author: 2026-07-21, Codex.

- Decision: Use current-timestep final contextualized image-token states as the deepest `7 × 7` spatial representation and `STEP_QUERY_t` as global causal conditioning.
  Rationale: The image grid preserves spatial identity and, in the four-layer production transformer, also receives past-choice information through updated current `TIME`/`MOVE` states. The query provides the direct global causal decision state. Using both preserves complementary verified pathways; substituting the raw stem bottleneck would discard contextualized spatial history.
  Date/Author: 2026-07-22, user and Codex.

- Decision: Use ViT-C skips at `51 × 51`, refined `26 × 26`, and refined `13 × 13`, plus the raw `101 × 101` input.
  Rationale: These are the natural resolution boundaries already present in the current stem and require no new encoder.
  Date/Author: 2026-07-21, Codex.

- Decision: Fuse projected skips by addition instead of concatenation.
  Rationale: Addition keeps activation memory bounded across all 512 production timestep instances. It follows the FPN pattern of adding separately projected top-down and lateral features. Before the following nonlinear residual block, concatenation followed by a linear projection can be written as the sum of separate learned projections, so concatenation does not justify its much larger activation here.
  Date/Author: 2026-07-22, user and Codex.

- Decision: Inject the causal query with feature-wise linear modulation, abbreviated FiLM, at every decoder resolution.
  Rationale: FiLM predicts one scale and offset per feature channel from the query. It conditions every stage without allocating a broadcast `768 × H × W` query tensor and prevents high-resolution, pre-transformer skips from bypassing the direct animal-history signal. Additive query bias is a less expressive special case; final-only conditioning is too weak for the intended causal role.
  Date/Author: 2026-07-22, user and Codex.

- Decision: Provide normalized east/north coordinate channels at every resolution.
  Rationale: A convolutional decoder is otherwise approximately translation-equivariant, but this output is an absolute displacement grid with a meaningful center, direction, and boundary. The learned `7 × 7` positional embeddings are coarse. Reintroducing exact deterministic coordinates at every level lets the scale-conditioned query interact with spatial position throughout the expanding path rather than only in the final local block.
  Date/Author: 2026-07-22, user and Codex.

- Decision: Use fixed decoder widths `256, 256, 128, 64, 32` from deepest to full resolution.
  Rationale: This is a single narrow first design, not a hyperparameter sweep. It reduces channels as spatial area grows and avoids adding decoder configuration that has not been requested.
  Date/Author: 2026-07-21, Codex.

- Decision: Use the same cell-space decoder architecture for 1h, 12h, 1d, and 7d, while training a separate model for each timescale.
  Rationale: The user requires one architecture across the intended timescales. Each model already receives logarithmic pixel scale through the transformer, and per-stage FiLM carries that conditioning into the decoder. Timescale-specific branches, experts, or metric-coordinate pathways would broaden the experiment without evidence that they are needed.
  Date/Author: 2026-07-22, user and Codex.

- Decision: Keep invalid AlphaEarth regions as legal output cells.
  Rationale: The validity channel remains available as evidence, but logits will not be masked or set to negative infinity.
  Date/Author: 2026-07-21, user.

- Decision: Support `--decoder linear` and `--decoder unet`, with `unet` as the fresh-run default.
  Rationale: The requested architecture becomes the default new model, while the existing head remains available as the controlled baseline through an explicit option.
  Date/Author: 2026-07-21, Codex.

- Decision: Reject `unet` with `vit_patch` at model construction.
  Rationale: The requested skip pyramid exists only in the ViT-C stem, and `vit_patch` is explicitly out of scope. A clear error at this user-configurable boundary is preferable to inventing a second encoder path.
  Date/Author: 2026-07-21, user and Codex.

- Decision: Increment the checkpoint format to version 3 with no migration or compatibility shim.
  Rationale: The new decoder and reorganized ViT-C stem have different state dictionaries, and the user explicitly does not require old checkpoint compatibility.
  Date/Author: 2026-07-21, user.

- Decision: Put both `LinearCellDecoder` and `QueryConditionedUNetDecoder` in one new `step_lvm/decoder.py` module and avoid decoder base classes, factories, registries, configuration dataclasses, or generic utility packages.
  Rationale: Both output heatmaps with shape `[BT, 1, H, W]` and belong to the same model concern. Two concrete classes plus one conditioned residual block and one repeated decoder-stage block are sufficient; a common base or artificially identical call signature would add structure without removing meaningful duplication.
  Date/Author: 2026-07-22, user and Codex.

- Decision: Reject the later raw-bottleneck, final-only query-conditioning, query-pixel dot-product, broadcast-query concatenation, decoder-attention, and auxiliary-spatial-loss alternatives for the first model.
  Rationale: The raw bottleneck discards a verified causal spatial pathway. Final-only conditioning weakens the direct history signal. A dot-product head adds an unrequested low-rank compatibility constraint. Broadcast concatenation and decoder attention add substantial activation or architectural cost, while the transformer and FiLM already provide global interaction. Spatial regularizers and auxiliary losses would change the categorical objective and confound the decoder comparison.
  Date/Author: 2026-07-22, user and Codex.

- Decision: Prepend the movebench2 `lib` directory for direct CLI, smoke, and profiling commands on this host.
  Rationale: This is the environment activation already encoded by `launch_slurm.py` and is required for the installed `pyproj`/`libproj` to load the environment's compatible `libstdc++`; it does not change model behavior.
  Date/Author: 2026-07-22, Codex.

- Decision: Use an all-real synthetic production-shape batch for the isolated A100 memory and step-time gate after separately completing real-data smokes.
  Rationale: Resource feasibility depends on exact tensor and model shapes, not map values. The profiling batch retained all production dimensions—`B=4`, `T=128`, 64 AlphaEarth channels plus validity, `101 × 101`, four transformer layers—and marked all 512 timesteps real. This avoids making data loading part of the GPU timing while the real data path is demonstrated independently at every timescale.
  Date/Author: 2026-07-22, Codex.

- Decision: Leave the plan's controlled linear-versus-U-Net long training comparison for the eventual experiment rather than submit it as part of implementation verification.
  Rationale: All implementation acceptance criteria, including the A100 gate that must precede a long run, are demonstrated. The plan explicitly labels full training as the eventual experiment; launching two costly experiments is a separate operational action, not required to prove the implementation works.
  Date/Author: 2026-07-22, Codex.

## Outcomes & Retrospective

Implementation and every implementation acceptance criterion are complete. Fresh models can select the preserved linear categorical decoder or the approved contextualized query-conditioned U-Net. The U-Net consumes the post-transformer `7 × 7` image grid, all three refined ViT-C skips, the raw 65-channel map, deterministic east/north coordinates, and per-resolution query FiLM, then emits one categorical `101 × 101` map for every timestep. The common loss still supervises every real timestep and excludes padding.

The exact eight-test focused suite passes, the one-test attention regression passes, and full discovery passes all thirteen tests. Linear and U-Net real-data smokes are finite; version-3 U-Net checkpoint resume reaches step 2; and fresh U-Net smokes succeed at 1h, 12h, 1d, and 7d. Version 2 is explicitly rejected and U-Net with the patch stem fails with the prescribed message.

The production memory risk is resolved for the approved fixed widths. On an A100-SXM4-80GB, the unchanged `B=4,T=128` U-Net run produced all 512 maps with finite forward/backward results, peaked at 22.8268 GiB allocated, and had a 0.5072-second median step after warm-up. Linear peaked at 11.2836 GiB and had a 0.2095-second median step. No production dimension was reduced.

The only remaining Progress item is the explicitly eventual controlled accuracy experiment: train both choices from scratch and compare temporal and held-out-individual validation NLL. No acceptance gap or implementation blocker remains.

## Context and Orientation

`step_lvm/data.py` builds variable-length histories of animal movement steps. Each real timestep contains a `101 × 101` AlphaEarth map, a validity mask, time features, movement features, duration information, and one target endpoint cell. `collate_step_sequences` pads histories to the longest item in a batch and supplies `real_mask` to distinguish observations from padding.

`step_lvm/model.py` contains the image stems, sequence embedding, causal attention mask, transformer layer, and current output classifier. The ViT-C stem applies six convolutional blocks with strides `2, 2, 1, 2, 1, 2`, followed by a `1 × 1` projection. For a production input, its spatial progression is:

    [BT, 65, 101, 101]
      -> [BT, 64, 51, 51]
      -> [BT, 128, 26, 26]
      -> [BT, 128, 26, 26]
      -> [BT, 256, 13, 13]
      -> [BT, 256, 13, 13]
      -> [BT, 512, 7, 7]
      -> [BT, 768, 7, 7]

The final grid is flattened row-major into 49 image tokens per timestep.

`StepLVMSpacetimeEmbedding` creates a two-token taxonomy/scale prefix followed by one block per timestep:

    TIME_t, MOVE_t, 49 IMAGE_t tokens, STEP_QUERY_t, NEXT_LOC_t

`NEXT_LOC_t` is the observed target location. It is after `STEP_QUERY_t`, so the current query cannot read it. Later timesteps can read earlier `NEXT_LOC` tokens.

The direct attention restriction on current image-token rows does not make their final states history-free. In layer 1, current `TIME_t` and `MOVE_t` can read earlier timestep blocks. In layer 2 and beyond, current image tokens can read those updated states. The production four-layer transformer therefore produces a causally history-conditioned `7 × 7` image grid. There is still no path from `NEXT_LOC_t` or a future token into either the current image grid or `STEP_QUERY_t`. The spatial decoder must use this final contextualized grid rather than the raw `7 × 7` stem feature map.

`StepLVMAutoregressiveTransformer.forward` currently gathers every query state into `[B, T, 768]`, applies `Linear(768, 10201)`, reshapes the result to `[B, T, 101, 101]`, and computes one-hot cross entropy on `loss_mask`.

`step_lvm/training.py` constructs the three model parts and contains `forward_batch`. Training calls `forward_batch` with the default `loss_final_only=False`, so every real timestep contributes to loss. The intended validation policy uses only the final real timestep in each history, but the model still computes outputs for all timesteps.

`train.py` owns CLI configuration, fresh/resumed run behavior, optimization, and checkpoint creation. Its configuration dictionary already serializes every parsed argument, so adding `decoder` to argparse automatically stores it in run configuration and checkpoints.

`validate.py` reconstructs model arguments from checkpoint configuration and calls `forward_batch(..., loss_final_only=True)`. No decoder-specific validation argument is needed, and the model still computes every timestep map even when validation includes only the final real timestep in the loss.

`launch_slurm.py` passes remaining training arguments through to `train.py`, so it already supports `--decoder unet` without code changes. Its currently restricted timescale tuple is an operational setting and is not part of this decoder change.

## Research Basis

The sources in this section are architectural precedents, not evidence that this decoder will improve Step-LVM. Their relevant ideas are embedded here so implementation does not depend on reading them.

The original U-Net combines a contracting path that captures context with an expanding path and matching high-resolution encoder features that recover precise localization. Step-LVM already has the contracting ViT-C stem, so this plan adds only the expanding path. Reference: “U-Net: Convolutional Networks for Biomedical Image Segmentation,” https://arxiv.org/abs/1505.04597.

TransUNet is the closest structural analogue. It tokenizes a CNN feature map, uses a transformer for global context, reshapes the transformer output into a spatial decoder input, and combines the expanding decoder with high-resolution CNN skips. This supports using Step-LVM’s final contextualized image-token grid as the bottleneck rather than substituting the raw stem output. Reference: “TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation,” https://arxiv.org/abs/2102.04306. DPT independently reassembles transformer tokens into image-like representations and progressively combines them with convolutional decoding for coherent dense prediction. Reference: “Vision Transformers for Dense Prediction,” https://arxiv.org/abs/2103.13413.

Feature Pyramid Networks, abbreviated FPN, use a top-down path with learned lateral projections and elementwise addition to combine semantically strong coarse features with accurately localized fine features. This is the precedent for projected additive skips. It also notes that concatenating features before a linear prediction is equivalent to summing separately transformed features. Reference: “Feature Pyramid Networks for Object Detection,” https://arxiv.org/abs/1612.03144.

Feature-wise linear modulation, abbreviated FiLM, conditions spatial features with a learned per-channel affine transform. The condition predicts scale and offset values, making `(1 + gamma) * normalized_feature + beta` a compact way for `STEP_QUERY_t` to control every decoder resolution. Reference: “FiLM: Visual Reasoning with a General Conditioning Layer,” https://arxiv.org/abs/1709.07871. OpenAI’s guided-diffusion U-Net provides a mature implementation precedent for applying scale-shift conditioning inside residual U-Net blocks at multiple resolutions: https://github.com/openai/guided-diffusion/blob/main/guided_diffusion/unet.py.

CoordConv gives convolutions explicit coordinate channels when a task requires mapping between spatial coordinates and a one-hot pixel location. Step-LVM predicts exactly one cell on a start-centered displacement grid, so deterministic east/north channels are appropriate even though the bottleneck already has learned coarse positional embeddings. Reference: “An Intriguing Failing of Convolutional Neural Networks and the CoordConv Solution,” https://arxiv.org/abs/1807.03247.

## Plan of Work

### Milestone 1: Preserve the working tree and establish focused baselines

Before editing, inspect `git status --short` and `git diff`. Save no stash, reset nothing, and do not overwrite any unrelated changes. Record every tracked file already modified at implementation time; the 2026-07-22 refresh was clean but is not a guarantee about future state.

Run the current focused attention test and full test discovery once. The 2026-07-22 baseline is one passing focused attention test and five passing tests in full discovery, with no errors. If the baseline has changed, update this living section before editing. This milestone is complete when the implementer can distinguish the current repository baseline from decoder regressions.

### Milestone 2: Expose the ViT-C feature pyramid

In `step_lvm/model.py`, reorganize only `AlphaEarthViTCStem` enough to expose resolution-stage outputs cleanly. Use convolutional blocks grouped by downsampling resolution rather than relying on fragile numeric indexes into the current flat `nn.Sequential`.

Add `forward_with_skips(x)`. It must execute the stem once and return:

    image_tokens
    final_feature_map
    (skip_2x, skip_4x, skip_8x)

For a `101 × 101` input, those skips must be `[BT,64,51,51]`, `[BT,128,26,26]`, and `[BT,256,13,13]`. The `26 × 26` and `13 × 13` skips must be taken after their stride-one refinement blocks.

Keep `AlphaEarthViTCStem.forward(x)` returning exactly the existing two values, `image_tokens, final_feature_map`, by delegating to `forward_with_skips` and discarding the skips. This avoids forcing unrelated direct stem users to change.

Do not modify `AlphaEarthViTPatchStem`.

### Milestone 3: Add the minimal decoder module

Create `step_lvm/decoder.py`. It must contain exactly two public model classes, `LinearCellDecoder` and `QueryConditionedUNetDecoder`, plus the private `_ConditionedResidualBlock` and `_DecoderStage` building blocks used repeatedly by the U-Net path. Do not add a base class, factory, registry, configuration object, or generic decoder utility.

`LinearCellDecoder` receives flattened query states with shape `[BT, d_model]`, applies the existing `Linear(d_model, H * W)` classifier unchanged in modeling capacity, and reshapes its result to `[BT, 1, H, W]`. Relocating the current head into this module is code organization only.

`QueryConditionedUNetDecoder` receives the flattened `BT` dimension. Its deepest input must be the final contextualized transformer image-token grid, never the raw final stem feature map. Its architecture is:

    contextualized 7x7 image grid, 768 channels
      -> project to 256 channels
      -> add projected 7x7 east/north coordinates
      -> query-conditioned residual block

      -> bilinear resize to 13x13
      -> project decoder feature to 256
      -> add projected 256-channel skip
      -> add projected coordinates
      -> query-conditioned residual block

      -> bilinear resize to 26x26
      -> project to 128
      -> add projected 128-channel skip
      -> add projected coordinates
      -> query-conditioned residual block

      -> bilinear resize to 51x51
      -> project to 64
      -> add projected 64-channel skip
      -> add projected coordinates
      -> query-conditioned residual block

      -> bilinear resize to 101x101
      -> project to 32
      -> add a 65-to-32 projection of the raw input
      -> add projected coordinates
      -> query-conditioned residual block

      -> 1x1 convolution from 32 channels to one logit channel

Use `torch.nn.functional.interpolate` with each skip tensor’s exact spatial size and `mode="bilinear", align_corners=False`. Do not compute target sizes with multiplication because odd input sizes produce `7, 13, 26, 51, 101`, not exact powers of two.

Each residual block uses:

    GroupNorm
    FiLM scale and offset predicted from query_hidden
    GELU
    3x3 convolution
    GroupNorm
    GELU
    3x3 convolution
    residual addition

Use 32 GroupNorm groups for the fixed widths, all of which are divisible by 32. Apply FiLM as `(1 + gamma) * normalized_feature + beta`.

Register one deterministic full-resolution coordinate grid as a non-persistent buffer so it moves with the module but is not duplicated in checkpoints. Its channels are east and north:

    east  = (column - 50) / 50
    north = (50 - row) / 50

At other resolutions, resize this single grid with bilinear interpolation using aligned endpoints. Coordinate projection can operate on batch size one and rely on broadcasting when it is added to the `BT` features.

Do not add dropout, attention, multiscale auxiliary losses, deep supervision, output smoothing, extra decoder flags, or configurable channel widths.

### Milestone 4: Integrate both decoders behind one output contract

In `StepLVMAutoregressiveTransformer.__init__` in `step_lvm/model.py`, replace the scalar `num_image_tokens` argument with `image_grid_hw`, from which the model can retain height, width, and token count. Add `decoder` and `input_channels` constructor arguments.

For `decoder == "linear"`, construct `LinearCellDecoder` from `step_lvm/decoder.py`.

For `decoder == "unet"`, construct `QueryConditionedUNetDecoder` from the same module. Keep one simple branch; do not introduce an abstract decoder interface or factory. Both decoders return `[BT, 1, H, W]` heatmap logits, but they do not need artificially identical input signatures.

Expose a read-only boolean such as `requires_spatial_features` so `forward_batch` can decide whether to request stem skips without inspecting module types.

After the transformer runs, always gather every query state. For the U-Net path, also reshape transformer output after the two-token prefix into `[B, T, N + 4, D]`, select image-token offsets `2 : 2 + N`, and reshape them row-major to `[BT, D, image_h, image_w]`. This uses the same spatial order established by the stem and positional embeddings.

Flatten query states to `[BT, D]` for both paths. The linear path calls `LinearCellDecoder` with only those states. The U-Net path additionally extracts the contextualized image grid and passes the ViT-C skips and raw current map to `QueryConditionedUNetDecoder`. Call the selected decoder once across all timesteps, then reshape its common `[BT, 1, H, W]` result to `[B, T, H, W]` and flatten it to `[B, T, H*W]`.

Both decoder branches must converge before output dictionary and loss construction. Preserve these keys and meanings:

    hidden: full transformer state
    query_hidden: [B, T, D]
    next_step_logits: [B, T, 10201]
    next_step_heatmaps: [B, T, 101, 101]
    target_loc_rowmajor: unchanged when targets are supplied
    loss: one common cross-entropy implementation

Do not apply softmax inside the model. Cross entropy consumes unnormalized logits. Callers can obtain the categorical distribution with `softmax(next_step_logits, dim=-1)`.

### Milestone 5: Wire model construction and batch forwarding

In `step_lvm/training.py`, update `build_model_parts` to read `args.decoder`.

If `args.decoder == "unet"` and `args.image_stem != "vitc"`, raise:

    ValueError: decoder 'unet' requires image_stem 'vitc'

This is validation at a user-configurable boundary. Do not add fallback behavior.

Continue using the existing stem shape probe. Pass `(grid_h, grid_w)`, decoder choice, and the number of input channels into `StepLVMAutoregressiveTransformer`.

In `forward_batch`, retain the current image construction, device movement, autocast block, sequence embedding, attention mask, target handling, and loss-mask logic.

When `requires_spatial_features` is false, call the stem exactly as today.

When it is true, call `forward_with_skips`, then pass `image_bchw` and the skip tuple to the transformer model. Do not reshape skips into `[B,T,...]`; the decoder intentionally consumes the existing flattened `BT` dimension.

The resulting loss must continue to use `real_mask` during training. Padded timesteps may be decoded because batching already computes them, but they must not contribute to loss.

Increment `CHECKPOINT_VERSION` from 2 to 3. Keep `MODEL_KEYS` unchanged because the spatial decoder lives inside `step_lvm_model`. Add no compatibility branch for version 2.

### Milestone 6: Add the decoder option without configuration sprawl

In `step_lvm/defaults.py`, add:

    DECODER = "unet"

In `train.py`, add:

    --decoder
    choices=("linear", "unet")
    default=defaults.DECODER

No manual changes are needed in `config_dict`, checkpoint saving, checkpoint restoration, W&B configuration, or validation reconstruction; those paths already consume the argparse namespace or saved configuration.

Do not edit `launch_slurm.py`. It already forwards extra training arguments.

### Milestone 7: Add isolated tests

Create `tests/test_unet_decoder.py`. Do not modify the existing untracked test files as part of this feature.

Use `unittest`, which is already available. Do not introduce pytest or another dependency.

Add exactly these eight focused behaviors:

1. `test_vitc_stem_returns_expected_pyramid` verifies the production `101 × 101` stem output and the three skip shapes.
2. `test_unet_returns_logits_for_every_timestep` verifies `[B,T,10201]` logits and `[B,T,101,101]` heatmaps, including more than one timestep.
3. `test_decoder_uses_query_and_all_spatial_inputs` backpropagates one loss and verifies nonzero gradients reach the causal query, contextualized image grid, every encoder skip, and raw input.
4. `test_coordinates_match_map_orientation` verifies west/east, north/south, and zero-valued center coordinates.
5. `test_categorical_loss_matches_flattened_heatmaps` verifies heatmap flattening, probability sums of one, and equality with manual masked cross entropy.
6. `test_current_and_future_targets_do_not_leak` changes current and future target tokens and verifies that the current contextualized image grid, current query, and current-or-earlier logits remain identical with dropout disabled.
7. `test_past_target_conditions_future_prediction` changes a prior target and verifies that a later contextualized image grid, later query, and later logits change while earlier states and logits do not.
8. `test_decoder_selection_preserves_linear_and_rejects_patch_unet` verifies the linear output contract and the exact unsupported-combination error.

Use reduced spatial dimensions and a small transformer width for causal integration tests where possible. This is allowed only as a unit-test speed optimization. Retain one production-shape stem test and do not infer production memory feasibility from small tests.

### Milestone 8: Smoke, resume, and profile

Run a one-step smoke training job for both decoder choices. Confirm finite loss, checkpoint creation, and `decoder` in `config.json`.

Resume the U-Net smoke checkpoint for one additional step. This proves that version-3 state dictionaries and saved decoder selection reconstruct correctly.

Run one-step U-Net smoke jobs for 1h, 12h, 1d, and 7d. Sequence length two and batch size one are permitted here only because these are smoke tests.

Before any production training, profile both decoder choices on an A100 80 GB using the real `batch_size=4`, `sequence_len=128`, bfloat16 autocast, forward pass, backward pass, and optimizer step. Record peak allocated GPU memory and median step time after warm-up.

The production gate is behavioral:

- No out-of-memory error at `B=4, T=128`.
- Finite loss and gradients.
- All 512 timestep maps are produced.
- No reduction in production batch size, sequence length, study set, or data volume is made silently.
- If the fixed decoder does not fit, stop and revise the decoder widths as a new explicit design decision.

## Concrete Steps

Run all commands from:

    cd /data/vision/beery/scratch/justin/steppy2

Use the required environment directly, with its libraries first on this host:

    export LD_LIBRARY_PATH=/data/vision/beery/scratch/justin/micromamba/envs/movebench2/lib:${LD_LIBRARY_PATH:-}
    /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python

Before editing:

    git status --short
    git diff
    /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python \
        -m unittest discover -s tests -p 'test_model.py' -v
    /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python \
        -m unittest discover -s tests -v

After implementation:

    /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python \
        -m compileall step_lvm train.py validate.py launch_slurm.py

    /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python \
        -m unittest discover -s tests -p 'test_unet_decoder.py' -v

    /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python \
        -m unittest discover -s tests -p 'test_model.py' -v

    /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python \
        -m unittest discover -s tests -v

The new focused suite should report:

    Ran 8 tests
    OK

The existing attention suite should report:

    Ran 1 test
    OK

If no unrelated tests are added or removed during implementation, full discovery should report:

    Ran 13 tests
    OK

Run linear smoke training in a new empty directory:

    /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python train.py \
        --smoke \
        --decoder linear \
        --timescale 1h \
        --num-workers 0 \
        --no-persistent-workers \
        --no-val \
        --wandb-project "" \
        --run-dir /tmp/steppy2-linear-smoke-v1

Run U-Net smoke training:

    /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python train.py \
        --smoke \
        --decoder unet \
        --timescale 1h \
        --num-workers 0 \
        --no-persistent-workers \
        --no-val \
        --wandb-project "" \
        --run-dir /tmp/steppy2-unet-smoke-v1

Resume it for one more step:

    /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python train.py \
        --resume /tmp/steppy2-unet-smoke-v1/checkpoints/last.pt \
        --max-steps 2 \
        --wandb-project ""

The first run should print a finite step-1 loss and create `checkpoints/last.pt`. The resumed run should begin at step 1, complete step 2, and preserve `decoder: unet` from the saved configuration.

Exercise every intended timescale:

    for decoder_timescale in 1h 12h 1d 7d; do
        /data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python train.py \
            --smoke \
            --decoder unet \
            --timescale "$decoder_timescale" \
            --num-workers 0 \
            --no-persistent-workers \
            --no-val \
            --wandb-project "" \
            --run-dir "/tmp/steppy2-unet-${decoder_timescale}-smoke-v1"
    done

Each run must complete one optimizer step with a finite loss and a `[B,T,101,101]` heatmap contract.

Run full test discovery again after the focused suites and require it to pass. The 2026-07-22 pre-change baseline is five passing tests, so adding the eight planned tests yields thirteen passing tests if no unrelated test files change. If the test inventory changes independently, update the count in this living plan; do not accept any new failure.

## Validation and Acceptance

The implementation is accepted only when all of the following are directly demonstrated:

- `--decoder linear` retains the existing categorical output and common cross-entropy path.
- `--decoder unet` produces one `101 × 101` logit map for every timestep, not only the final timestep.
- For `B=2, T=3`, outputs have shapes `[2,3,10201]` and `[2,3,101,101]`.
- Flattening `next_step_heatmaps` exactly equals `next_step_logits`.
- Softmax over 10,201 cells sums to one for every timestep.
- Every `True` element in training `real_mask` contributes to the common loss; padding does not.
- Changing `NEXT_LOC_t` or a future `NEXT_LOC` cannot change the contextualized image grid, query, or prediction at timestep `t`.
- Changing a prior `NEXT_LOC` changes a later contextualized image grid, query, and prediction, proving that previous individual choices remain conditioning context through both approved decoder inputs.
- Gradients reach every spatial skip and every query-conditioning projection.
- A fully invalid input map still produces finite logits over all 10,201 legal output cells.
- U-Net construction with `vit_patch` fails with the prescribed error and no fallback.
- A version-3 U-Net checkpoint saves and resumes for another optimizer step.
- A version-2 checkpoint is rejected as unsupported.
- Smoke training succeeds at 1h, 12h, 1d, and 7d.
- The full production shape fits on an A100 80 GB and produces finite forward and backward results before a long run is submitted.

For the eventual experiment, train both decoder choices from scratch with identical data selection, timescale, sequence length, batch size, random seed, transformer configuration, optimizer, and validation schedule. Use distinct run directories. Compare the existing temporal and held-out-individual validation NLL. Do not add new metrics or baselines in this implementation; those can be a separate experiment-design task.

## Idempotence and Recovery

Source edits and focused tests are safe to rerun. No dataset format, cache version, or external data is changed.

Never reset, checkout, stash, or rewrite user modifications. Re-read `git status --short` and `git diff` before every overlapping edit and preserve every unrelated hunk, regardless of which files are dirty at implementation time.

Smoke commands require empty run directories. If a listed `/tmp` directory already exists, use a new suffix such as `-v2`; do not delete or reuse a populated run directory.

Version-3 runs must use new run directories. Do not point a fresh U-Net experiment at an existing linear run directory, and do not attempt to resume a version-2 checkpoint. No migration utility should be created.

If a smoke run fails after writing a partial directory, retain it for diagnosis and retry in a new directory. If full-shape profiling runs out of memory, record the exact peak or allocation failure and leave the production configuration unchanged pending a revised design decision.

Validation currently uses `forward_batch(..., loss_final_only=True)` and is not a pre-existing blocker. Preserve that completed path. Decoder work must not create a separate validation-only decoding implementation.

## Artifacts and Notes

The core information flow after implementation will be:

    per-timestep map
      -> shared ViT-C stem
      -> high-resolution skips -----------------------------+
      -> 7x7 image tokens                                   |
      -> causal transformer                                 |
          -> contextualized current 7x7 image-token grid    |
          -> causal STEP_QUERY containing prior choices     |
                                                            v
                          shared query-conditioned U-Net decoder
                                                            |
                                                            v
                                  [B, T, 101, 101] logits
                                                            |
                                                            v
                             flatten to 10,201-way categorical CE

The causal boundary is:

    prediction at t may depend on:
      taxonomy and scale
      all earlier observed timestep blocks
      all earlier NEXT_LOC choices
      current TIME, MOVE, and map

    prediction at t may not depend on:
      current NEXT_LOC
      future maps
      future features
      future NEXT_LOC choices

The verified multi-layer path into the spatial bottleneck is:

    past NEXT_LOC
      -> current TIME/MOVE state after transformer layer 1
      -> current IMAGE grid after transformer layer 2 or later

A four-layer synthetic connectivity probe produced:

    changed token    current image max difference    current query max difference
    past target      0.066689491                     0.124920726
    current target   0.000000000                     0.000000000
    future target    0.000000000                     0.000000000

These values prove graph connectivity and causal blocking for that probe; they are not accuracy or effect-size measurements.

The current measured baseline is:

    implementation start: 2026-07-22 18:59:35Z
    branch and HEAD:       main at 649576516ce74852c7f51b8788cf3e8cf63e172b
    tracked/staged diff:   empty
    untracked paths:       451 pre-existing paths, preserved
    status fingerprint:    74860bd8b227c8d6248dee28bf3e58e20072d8f9e294edea0e06c42a1017b645
    focused baseline:      Ran 1 test in 0.483s, OK
    full baseline:         Ran 5 tests in 0.644s, OK

    Milestones 2-3 verification:
    stem skips:            [1,64,51,51], [1,128,26,26], [1,256,13,13]
    ordinary stem parity:  token and feature outputs exactly equal
    stem parameters:       2,719,680
    U-Net output probe:    [2,1,17,17]
    U-Net input gradients: query, bottleneck, three skips, raw image all nonzero
    U-Net parameters:      4,279,457
    attention regression:  Ran 1 test in 0.525s, OK

    Milestones 4-6 verification:
    linear reduced output: [1,2,289] logits and [1,2,17,17] heatmaps
    U-Net reduced output:  [1,2,289] logits and [1,2,17,17] heatmaps
    both reduced losses:   finite with one real and one padded timestep
    flattened heatmaps:    exactly equal to logits in both branches
    unsupported pairing:   decoder 'unet' requires image_stem 'vitc'
    checkpoint constant:   3
    CLI:                   --decoder {linear,unet}

    Milestone 7 verification:
    compileall:             passed
    focused decoder suite: Ran 8 tests in 1.437s, OK
    attention regression:  Ran 1 test in 0.509s, OK
    full discovery:        Ran 13 tests in 2.109s, OK
    causal no-leak:        exact equality at current and earlier outputs
    causal history:        later image grid, query, and logits all changed
    existing tests edited: none

    Milestone 8 smoke and resume verification:
    linear 1h step 1:      loss 9.195381, checkpoint v3
    U-Net 1h step 1:      loss 9.478197, checkpoint v3
    U-Net resume:          loaded step 1 and saved step 2
    U-Net 12h step 1:     loss 9.767063, checkpoint v3
    U-Net 1d step 1:      loss 9.557610, checkpoint v3
    U-Net 7d step 1:      loss 9.126407, checkpoint v3

    A100 profile job:      1144817, COMPLETED, exit 0:0
    GPU:                   NVIDIA A100-SXM4-80GB, 79.2507 GiB
    shape:                 B=4, T=128, 512 maps, bfloat16 autocast
    measured steps:        one warm-up, then three timed fwd/bwd/AdamW steps
    linear output:         [4,128,101,101], finite loss and gradients
    linear peak/median:    11.2836 GiB / 0.2095 s
    U-Net output:          [4,128,101,101], finite loss and gradients
    U-Net peak/median:     22.8268 GiB / 0.5072 s

    stem tokens:          [1, 49, 768]
    stem feature map:     [1, 768, 7, 7]
    stem parameters:      2,719,680
    current output head:  7,844,569 parameters
    current full model:   approximately 47.17 million parameters
    proposed full model:  approximately 43.60 million parameters

The parameter numbers remain design evidence rather than an accuracy claim. Dense convolutional runtime and activation memory are now measured above at the unchanged production batch and sequence shape.

## Interfaces and Dependencies

Use only existing dependencies: PyTorch and einops. Add no package dependency.

In `step_lvm/decoder.py`, define the two concrete decoders and only the two repeated private U-Net blocks:

    class LinearCellDecoder(nn.Module):
        def __init__(self, d_model, output_hw):
            ...

        def forward(self, query_hidden):
            ...

    class _ConditionedResidualBlock(nn.Module):
        ...

    class _DecoderStage(nn.Module):
        ...

    class QueryConditionedUNetDecoder(nn.Module):
        def __init__(self, d_model, input_channels, output_hw):
            ...

        def forward(
            self,
            image_hidden,
            query_hidden,
            image_skips,
            image,
        ):
            ...

`LinearCellDecoder.forward` receives `query_hidden: [BT, d_model]` and returns `[BT, 1, H, W]`.

`QueryConditionedUNetDecoder.forward` uses:

    image_hidden: [BT, d_model, image_h, image_w]
    query_hidden: [BT, d_model]
    image_skips:
        [BT, 64, approximately H/2, approximately W/2]
        [BT, 128, approximately H/4, approximately W/4]
        [BT, 256, approximately H/8, approximately W/8]
    image: [BT, input_channels, H, W]
    return: [BT, 1, H, W]

Do not define a common decoder base class. The shared contract is the returned heatmap shape, not an identical argument list.

In `AlphaEarthViTCStem`, define:

    def forward_with_skips(self, x):
        ...

Its return contract is:

    image_tokens, final_feature_map, (skip_2x, skip_4x, skip_8x)

Keep the existing ordinary call contract:

    image_tokens, final_feature_map = stem(x)

Extend `StepLVMAutoregressiveTransformer.__init__` with:

    image_grid_hw
    decoder
    input_channels

Its external forward result remains unchanged. Spatial inputs may be optional keyword arguments because only the U-Net branch consumes them; internal call sites guarantee their presence.

Add the CLI interface:

    --decoder {linear,unet}

Store the selected string in the normal run configuration and checkpoint configuration. Use checkpoint format version 3. Add no decoder-specific checkpoint files or model-part keys.

Revision note, 2026-07-21: Initial plan created after confirming that the shared U-Net decoder must run for every timestep in the context window while preserving causal prior-choice conditioning and all-timestep training supervision.

Revision note, 2026-07-22: Revised after a complete causal-path audit, primary-source review, and user approval. Corrected the false claim that final image tokens are history-free; retained the contextualized `7 × 7` transformer grid, per-resolution FiLM, additive projected skips, and east/north coordinates; moved both linear and U-Net decoder implementations into `step_lvm/decoder.py`; added U-Net, TransUNet, DPT, FPN, FiLM, guided-diffusion, and CoordConv references; recorded rejected model alternatives; and refreshed the clean five-test and completed-validation baselines. No production code was changed.

Revision note, 2026-07-22 18:59Z: Began implementation by recording the exact pre-edit Git and test baseline required by Milestone 1. The tracked and staged tree was clean at `main` commit `649576516ce74852c7f51b8788cf3e8cf63e172b`; 451 pre-existing untracked paths were fingerprinted and left untouched; the required focused and full test commands passed 1/1 and 5/5 respectively. No production code was changed in this revision.

Revision note, 2026-07-22 19:08Z: Completed and verified Milestones 2 and 3. The ViT-C stem exposes the exact approved skip pyramid while retaining its ordinary return contract and parameter count. The new fixed decoder implements the approved contextualized bottleneck, per-stage FiLM, projected additive skips, aligned east/north coordinates, and categorical heatmap output; direct probes verified shapes, non-persistent coordinate state, exact parameter count, and gradient flow through every input. Transformer/training integration is intentionally left for the next milestone.

Revision note, 2026-07-22 19:14Z: Completed Milestones 4 through 6. Both decoder branches now share one all-timestep post-transformer heatmap/logit/loss contract; U-Net receives the contextualized image grid, exact flattened ViT-C skips, raw map, and query, while linear receives only the query. Model construction, `forward_batch`, U-Net/patch rejection, checkpoint version 3, default configuration, and CLI selection are wired and verified with reduced finite forwards. Resource auditing also confirmed available smoke data, no CUDA in the current process, advertised A100 80 GB Slurm nodes, and the direct-command library-path requirement. Focused tests and runtime gates remain pending.

Revision note, 2026-07-22 19:23Z: Completed Milestone 7 by adding exactly eight focused tests in one new file without touching any pre-existing test. The focused 8-test suite, existing 1-test attention regression, exact compile command, and full 13-test discovery all pass. The tests directly cover the production pyramid, all-timestep `B=2,T=3` U-Net contract, every spatial and FiLM gradient path, coordinate orientation, masked categorical loss, both causal directions, the linear branch, unsupported U-Net/patch construction, and version-2 checkpoint rejection. Runtime gates remain pending.

Revision note, 2026-07-22 19:32Z: Completed Milestone 8 and all implementation acceptance gates. Linear and U-Net real-data smokes produced finite losses and version-3 checkpoints; U-Net resumed from step 1 through step 2; fresh U-Net smokes succeeded at all four timescales. Corrected Slurm job `1144817` completed on an A100-SXM4-80GB at the unchanged `B=4,T=128` shape with all 512 timesteps real: linear used 11.2836 GiB and 0.2095-second median steps, while U-Net used 22.8268 GiB and 0.5072-second median steps, with finite loss and gradients for both. The first job `1144813` failed at script parse time and supplied no evidence. The only unfinished Progress item is the explicitly eventual controlled long-training comparison; no implementation acceptance criterion remains pending.
