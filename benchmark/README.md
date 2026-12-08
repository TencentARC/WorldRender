# WorldRender Memory Benchmark

WorldRender Memory Benchmark measures whether proxy-conditioned video models
recover earlier appearances when the camera revisits a scene. The package
downloads inputs, validates submitted videos, and scores them. Model inference
runs separately.

| Suite | Coverage | Metrics |
| --- | --- | --- |
| Cross-View Revisit (`cross_view`) | 55 events, 11 scenes, 29/20/6 short/middle/long events, 29,457 frames | Bidirectional DINOv2 and reprojected SigLIP |
| Same-Pose Revisit (`same_pose`) | 12 trajectories, 9 scenes, 433 frames per trajectory, 144 scoring pairs | Full-frame PSNR and LPIPS, same-position DINOv2 and SigLIP |

[Repository](https://github.com/TencentARC/WorldRender) ·
[Dataset](https://huggingface.co/datasets/abc235/WorldRender-bench) ·
[Evaluation protocols](protocols.md) · [Paper citation](#citation-and-license)

## Install and download

Use Linux x86-64, Python 3.12, and [uv](https://docs.astral.sh/uv/). The lockfile targets CUDA 12.8 for GPU scoring. Run the commands from the repository root.

```sh
uv sync --frozen
uv run --frozen worldrender-bench download --suite all --data-dir data --skip-depth
```

The combined download is about 10.5 GB with `--skip-depth` and 52 GB with depth.
Omit `--skip-depth` if your generator uses depth for retrieval. Read EXR entries in
`proxy_depth.zip` with `from worldrender_bench.depth_exr import depth_z`.

## Cross-View Oracle smoke test

Install the scoring dependencies with `uv sync --frozen --extra benchmark`.

```sh
uv run --frozen --extra benchmark worldrender-bench evaluate --runs oracle --data-dir data/cross_view --output results/oracle
uv run --frozen worldrender-bench summarize --runs oracle --data-dir data/cross_view --results-dir results/oracle
```

The Cross-View Oracle scores the reference RGB on the fixed correspondences.
Feature weights are fetched separately on first use. Evaluation defaults to CUDA.
For a one-case CPU check, add `--device cpu --case-ids cv_001` to `evaluate`.
A restricted evaluation writes individual reports. Use `--allow-incomplete`
if you also summarize those reports.

## Evaluate your own model

1. In `i2v_self_rollout`, start with `first_frame.png`. Later generation may
   retrieve frames only from that run's already generated history.
2. Read the case index and `case.json` for IDs and timelines. Allowed conditioning
   inputs are `first_frame.png`, `proxy_white.mp4`, `proxy_depth.zip`,
   `cameras.npz`, `camera_model.json`, and `captions.json`. Same-Pose also
   provides suite-level `prompts/`. Keep `gt_rgb.mp4` and `eval/` out of
   the generator and set chunk boundaries independently of scoring pairs.
3. Submit exactly the declared number of frames in increasing timestamp order.
   Same-Pose requires 1344×768 at 24 FPS and lossless RGB is recommended for
   pixel metrics. Cross-View accepts other resolutions and resizes for scoring.
4. Generate the Same-Pose return leg under its reverse camera controls.
   Reversing the generated outbound RGB is invalid.

Create one MP4 per declared case and a `meta.json` under
`<suite_root>/submissions/<run_id>/`. The following example assumes your own
`my_model.generate_video` writes the complete MP4 under the rules above.
Use `same_pose` and `tiers = [0]` for that suite.

```python
import json
from pathlib import Path

from my_model import generate_video

root = Path("data/cross_view")
run = root / "submissions" / "my-run"
run.mkdir(parents=True, exist_ok=True)
tiers = [0, 1, 2]
for line in (root / "benchmark.jsonl").read_text(encoding="utf-8").splitlines():
    case = json.loads(line)
    if case["tier"] in tiers:
        inputs = root / "cases" / case["case_id"]
        generate_video(
            inputs / "proxy_white.mp4",
            inputs / "first_frame.png",
            inputs / "captions.json",
            case["frames"],
            run / (case["case_id"] + ".mp4"),
        )
(run / "meta.json").write_text(json.dumps({"setting": "i2v_self_rollout", "tiers": tiers}))
```

## Validate, evaluate, and summarize

```sh
uv run --frozen worldrender-bench validate --runs my-run --data-dir data/cross_view
uv run --frozen --extra benchmark worldrender-bench evaluate --runs my-run --data-dir data/cross_view --output results/cross_view
uv run --frozen worldrender-bench summarize --runs my-run --data-dir data/cross_view --results-dir results/cross_view

uv run --frozen worldrender-bench validate --runs my-run --data-dir data/same_pose
uv run --frozen --extra benchmark worldrender-bench evaluate --runs my-run --data-dir data/same_pose --output results/same_pose
uv run --frozen worldrender-bench summarize --runs my-run --data-dir data/same_pose --results-dir results/same_pose
```

Use distinct `--shard-index` values from zero through one less than `--shard-count` for parallel
evaluation. Combine all case reports in the same results directory before
summarizing. `--resume` reuses existing reports when the scorer's checks pass.
Summaries require complete coverage by default. For interim reports, use
`--allow-incomplete` and report the resulting coverage.

For paired comparisons, evaluate both runs under the same setting and include
both in the summary command.

```sh
uv run --frozen worldrender-bench summarize --data-dir data/same_pose --results-dir results/same_pose --runs my-run baseline-run --baseline baseline-run
```

This benchmark covers the two memory evaluations. The paper's five auxiliary
video quality and proxy alignment metrics use separate evaluation code.

## Citation and license

```bibtex
@misc{luo2026worldrender,
  title = {{WorldRender}: A Multi-Modal and Multi-Fidelity Dataset for Proxy-Conditioned World Modeling},
  author = {Luo, Chaofan and Yang, Zihao and Yu, Wangbo and Hu, Wenbo and Li, Xiao-Lei and Wang, Yiran and Zhong, Zhihang and Zhang, Shaofeng and Shan, Ying and Zhang, Yanyong},
  year = {2026},
  eprint = {2612.11702},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.11702}
}
```

The code and documentation in this directory use the [Apache License 2.0](LICENSE). Dataset terms are
listed in the [Dataset Card](https://huggingface.co/datasets/abc235/WorldRender-bench).
DINOv2, SigLIP, and the VGG weights used by LPIPS are downloaded from their
respective sources and follow their upstream terms.
