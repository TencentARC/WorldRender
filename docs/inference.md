# Inference guide

Install the environment and download the model weights using the [quick start](../README.md#quick-start). Run the commands below from the repository root.

## Demos and inference modes

| Mode | Inputs | How memory frames are selected |
| --- | --- | --- |
| Demo | `--demo` | Traces memory using the packaged proxy, depth, cameras, and captions. |
| Custom trajectory | `--proxy`, `--depth`, `--cameras`, and a caption input | Traces upcoming target surfaces into earlier views and retrieves frames from the current run. |
| Short clip | `--proxy` and a caption input | Fits in a single window (up to 158 frames by default, or 360 frames with `--window-frames 362`). |

Use `--demo <name> --download-demo-assets` to fetch missing demo data (`glassfront-promenade`, `service-corridors`, or `skybridge-court`) into `demos/<name>/`, or pre-download a demo without running inference:

```sh
uv run --frozen python inference.py download-demo glassfront-promenade
```

Each demo directory holds `proxy.mp4`, `first.png`, `depth.npy`, `cameras.npz`, and `captions.json`. Existing complete directories are reused automatically.

## Render a custom trajectory

Export all inputs from the same camera path and align them by frame index. The terminal reports the selected historical frames for each window.

```sh
uv run --frozen --extra inference python inference.py \
  --model weights/h3 \
  --task-adapter weights/worldrender/worldrender-h3-ref2va-proxy-control-lora.safetensors \
  --sampler-adapter weights/dmad/minimax_h3/dmad_minimax_h3_4step_lora_critic.safetensors \
  --proxy scene/proxy.mp4 --depth scene/depth.npy --cameras scene/cameras.npz \
  --first scene/opening.png --prompt "Sunlight falls across a courtyard of pale limestone." \
  --output outputs/courtyard.mp4
```

| Input | Format |
| --- | --- |
| Proxy | Constant 24 FPS, 7:4 aspect ratio, one frame per pose. RGB frames are resized to 1344 × 768. |
| Depth | Floating-point NumPy array `[N, 768, 1344]` on the model canvas. Each element is camera-space **Z in meters**. Use zero or NaN for missing depth. |
| Cameras | NumPy archive with `c2w[N, 4, 4]` (or the benchmark's `pose` key) and `intrinsics[N, 4]`. Camera axes point right, down and forward. Rigid poses map camera coordinates to world coordinates in meters. Each intrinsics row contains `fx, fy, cx, cy` on the 1344 × 768 canvas, with pixel centers at `(x + 0.5, y + 0.5)`. |
| Appearance | An optional 7:4 opening image with `--prompt`, `--prompt-file`, or `--captions`. Use one caption input. Omit `--first` for a text-guided opening. |
| Interval captions | `--captions` accepts a JSON list with `local_start`, `local_stop`, and `caption` fields. Start and stop are zero-based frame indices in a half-open interval. The renderer joins descriptions that cover newly generated frames in each window. |

The exported depth must be linear camera Z. If your exporter gives a ray distance, convert it into camera-space Z before writing the array. Camera axes and translation units must match the depth. WorldRender reads the aligned inputs directly, so export depth and intrinsics at the same target canvas used for the resized proxy.

Output is a silent H.264 MP4 at 1344 × 768 and 24 FPS. For the full argument list, run `uv run --frozen --extra inference python inference.py --help`.

## Generate benchmark submissions

Download both suites with depth enabled and install inference and scoring from the
same lockfile.

```sh
uv sync --frozen --extra inference --extra runner --extra benchmark
uv run --frozen worldrender-bench download --suite all --data-dir data
uv run --frozen --extra inference --extra runner python scripts/run_benchmark.py preflight \
  --data data
```

For one machine, start the local Labtasker server and submit the cases. Add
`--pilot` for `cv_009` and `sp_001`, or repeat `--case` to select cases. For a
single-suite download, pass the matching `--suite` to each command.

```sh
uv run --frozen --extra inference --extra runner labtasker --auto-start-local-server queue list
uv run --frozen --extra inference --extra runner python scripts/run_benchmark.py submit --data data
CUDA_VISIBLE_DEVICES=0 uv run --frozen --extra inference --extra runner python scripts/run_benchmark.py worker \
  --data data --output out/worldrender-release \
  --model weights/h3 \
  --task-adapter weights/worldrender/worldrender-h3-ref2va-proxy-control-lora.safetensors \
  --sampler-adapter weights/dmad/minimax_h3/dmad_minimax_h3_4step_lora_critic.safetensors
```

Set `CUDA_VISIBLE_DEVICES` to pick a GPU and start one worker per GPU. For multi-host runs, point workers at the same dataset, shared output directory, and Labtasker server (see the [Labtasker configuration guide](https://github.com/luocfprime/labtasker/blob/main/docs/reference/configuration.md)). Run `python scripts/run_benchmark.py worker --help` for options such as `--run`, `--route`, `--scratch`, and `--idle-timeout`.

Score the generated videos with `worldrender-bench` using
`--data-dir out/worldrender-release/cross_view` or
`--data-dir out/worldrender-release/same_pose`, and `--runs worldrender-release`.
For a pilot, select the generated case with `evaluate --case-ids` and use
`summarize --allow-incomplete`. See the [scoring commands](../benchmark/README.md#validate-evaluate-and-summarize).

## Run with Docker

The host needs Docker, an NVIDIA driver compatible with CUDA 12.8, and the NVIDIA Container Toolkit. The image uses the same locked Python dependencies as the uv setup. Download the weights into `weights/` before running the container.

```sh
docker build -t world-render .
mkdir -p demos outputs
docker run --rm --gpus all \
  -v "$PWD/weights:/weights:ro" -v "$PWD/outputs:/outputs" \
  -v "$PWD/demos:/app/demos" world-render \
  --demo glassfront-promenade --download-demo-assets \
  --model /weights/h3 \
  --task-adapter /weights/worldrender/worldrender-h3-ref2va-proxy-control-lora.safetensors \
  --sampler-adapter /weights/dmad/minimax_h3/dmad_minimax_h3_4step_lora_critic.safetensors \
  --output /outputs/glassfront-promenade.mp4
```
