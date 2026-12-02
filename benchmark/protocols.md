# Evaluation protocols

Each suite is a separate data root with `benchmark.jsonl`, `export.json`,
`cases/`, and `eval/`. Same-Pose also provides `prompts/`. Cross-View omits the
`protocol` field in its export receipt. Same-Pose declares
`"protocol":"exact_revisit"`. `selection_sha256` is the SHA-256 of the released
`benchmark.jsonl` bytes. Report the suites independently.

## Cases and generation

The JSON Lines index contains `case_id`, `map_id`, `trajectory_id`, `tier`,
`fps`, and `frames`. `case.json` repeats these fields and adds a half-open
`[crop_start, crop_stop)` and an inclusive `clean_span`. Cross-View uses the
original render's timeline for those bounds. A Cross-View `camera_model.json`
may count the original render in `frame_count`, so use `case.frames` to size
the submission. Same-Pose case bounds use the constructed clip's timeline.

Each case includes `proxy_white.mp4`, `gt_rgb.mp4`, `first_frame.png`,
`proxy_depth.zip`, `cameras.npz`, `camera_model.json`, `captions.json`, and
`case.json`. The source videos run at 24 FPS with a 1344×768 canvas. The PNG
is decoded GT crop frame zero. The optional depth download contains one local
`NNNNN.exr` per output frame. The camera archive has `source_frame_indices`
`(frames,)`, `pose` `(frames,4,4)` and `intrinsics` `(frames,4)`. See
`camera_model.json` for coordinate and pixel conventions. Same-Pose camera
source indices follow the original render forward and then in reverse.

The caption list partitions the output using half-open intervals with
`segment_id`, `source_start`, `source_stop`, `local_start`, `local_stop`, and
`caption`. Same-Pose also provides case-keyed `narrative_prompts.json`,
`rollout_captions.json`, and `crop_captions.json`. The rollout windows are
`[0,158)`, `[157,315)` and `[314,433)`. Reference-derived captions provide
appearance conditioning shared by compared runs.

Each run declares `setting` and `tiers` in `meta.json`. The tiers must be a
nonempty sorted unique subset of `[0,1,2]` for Cross-View and exactly `[0]` for
Same-Pose. Submit one `<case_id>.mp4` per declared case. Use the exact decoded
frame count and strictly increasing timestamps. Same-Pose additionally
requires the source canvas and 24 FPS time grid.

- `i2v_self_rollout` starts with the shared PNG and uses previously generated
  frames for subsequent references.
- `self_rollout` omits the PNG and uses previously generated references.
- `gt_memory` is a teacher-forced experiment. When generating `[a,b)`, it
  can retrieve GT frames with indices below `a`. At zero it has no history.

All settings keep `eval/` out of generation and use boundaries independent of
scoring times. Same-Pose compares each run's own output frames under all
settings. Cross-View's virtual `oracle` uses GT endpoints as its output.

## Cross-View Revisit

For a history index `h` and revisit index `r`, strict support contains surfaces
visible at both endpoints and invisible throughout the interior absence
interval from `h + δ` through `r − δ` in time units. The shared first frame's
visible support is also removed. Tiers use `Δ = (r − h)/24 − 2δ` seconds,
with cutoffs `[7,15)`, `[15,30)` and at least 30 seconds.

`eval/<case_id>/endpoints.json` binds `history_frame`, `revisit_frame`, their
`history_local_frame` and `revisit_local_frame` counterparts, `target_samples`,
`support_count`, `patch_pair_count`, and `search`. Search fields are `delta_s`,
`endpoint_stride_frames`, `min_support`, `depth_atol_m`, and `depth_rtol`.
Local indices subtract the crop start, and endpoint candidates lie on the
clean-span-anchored search grid. The Cross-View receipt records `search`,
`case_count` and `first_frame_excluded` in addition to the selection hash.

`correspondences.npz` contains `patch_pairs` `(N,4)`, `history_xy` and
`revisit_xy` `(S,2)`, `sample_indices` `(S,)` and scalar `target_samples`.
Patch pairs are unique integer `(hx,hy,rx,ry)` tuples on a 14-pixel grid.
Two JPEG sheets visualize the endpoints and correspondences.

For self-rollout, compare generated `h` and `r`. For `gt_memory`, compare
reference `h` to generated `r`. Decode by frame index and resize to 1344×768
with bilinear interpolation as needed.

- **Bidirectional DINOv2.** For each correspondence, take the largest cosine
  similarity between the source feature and the clipped 3×3 neighborhood
  around the target patch, including the center. Average over the fixed
  pairs, repeat in the opposite direction, and average the two directions.
- **Reprojected SigLIP.** Quantize the projected coordinates into the SigLIP
  grid and deduplicate the pairs. Compute forward neighborhood maxima and
  keep the best result per revisit grid position. Average over those positions.
- **GT-memory query metrics.** Compare reference and generated `r` on the
  paired target support, with same-position DINOv2/SigLIP and mean spatial
  LPIPS over supported target pixels.

Reports group runs by setting. Tier means use the shared valid cases of runs
declaring that tier. The paper's All (55) score is the equal-event mean.
`macro_average` is the mean of the three tier means. Baseline deltas use the
two runs' common scored cases and are reported as run minus baseline.
Cross-View stores per-case JSON reports and evidence JPEGs under
`<results>/<run>/cases/` and writes `summary.json`.

## Same-Pose Revisit

The 433-frame controls traverse 217 forward frames and return through the
preceding 216. Each case provides 12 fixed pairs in `eval/<case_id>/pairs.json`.
The record declares `protocol: exact_revisit`,
`comparison: generated_history_vs_generated_revisit`, and
`pixel_alignment: identity`. Each pair gives `history_output_frame`,
`revisit_output_frame`, `source_frame`, and `gap_seconds`. Output indices sum
to 432, share a source frame, and are 12–16 seconds apart in this release.
Tier 0 is the execution group for all Same-Pose cases.

- **PSNR.** Compute RGB MSE in float64 with values normalized to `[0,1]`.
  Convert mean pair MSE to case PSNR using `−10 log10(MSE)`, then average
  case PSNR over the scored cases. Zero MSE gives
  `{"value":null,"status":"positive_infinity"}`.
- **LPIPS.** Use calibrated VGG v0.1 from LPIPS 0.1.4, `spatial=False`,
  float32, and RGB in `[-1,1]`.
- **DINOv2.** Average same-position cosine similarities over the 55×96
  patch grid. Bottom-row tokens get a weight of 12/14 to reflect the real
  image rows, and all other tokens get weight 1.
- **SigLIP.** Average same-position cosine similarities over the 27×27 grid.

Each pair contributes equally to its case. Each case contributes equally to
the summary. Reports retain pair MSE/PSNR, equal-map sensitivity statistics, and
weights and configuration for reproducibility. Compare runs under the same
setting. Paired PSNR wins follow inverse MSE order, and numeric paired dB
differences require finite values. Same-Pose writes per-case evidence under
`<results>/exact_revisit/<run>/` and summaries as `summary.json`,
`models.csv`, `per-case.csv`, and `per-pair.csv`.

The aligned scores can reward static or replayed output. Inspect motion,
camera following, and seams alongside the scores. A pair gap measures time
between aligned views and leaves visibility between those views unconstrained.

## Shared feature preprocessing

DINOv2 large (`facebook/dinov2-large`)
uses ImageNet RGB normalization, replicated bottom padding to 770 pixels,
and L2-normalized patch tokens. SigLIP
(`google/siglip-so400m-patch14-384`)
uses bicubic resize to 378×378, RGB normalization to `[-1,1]`, and L2-normalized
vision patch tokens. Square resizing changes the input aspect ratio.
