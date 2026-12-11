<div align="center">
  <img src="assets/worldrender-logo.svg" alt="WorldRender logo" width="224">
  <h1>WorldRender: A Multi-Modal and Multi-Fidelity Dataset for Proxy-Conditioned World Modeling</h1>
  <p><strong>Chaofan Luo<sup>*</sup>, Zihao Yang<sup>*</sup>, Wangbo Yu<sup>†</sup>, Wenbo Hu<sup>‡</sup>, Xiao-Lei Li, Yiran Wang, Zhihang Zhong, Shaofeng Zhang<sup>†</sup>, Ying Shan, Yanyong Zhang</strong></p>
  <p><sub><sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>†</sup>Corresponding authors &nbsp;&middot;&nbsp; <sup>‡</sup>Project lead</sub></p>
  <p>
    <a href="https://luocfprime.github.io/WorldRender/"><img src="https://img.shields.io/badge/Project%20Page-WorldRender-blue" alt="WorldRender Project Page"></a>
    <a href="https://arxiv.org/abs/2612.11702"><img src="https://img.shields.io/badge/arXiv-2612.11702-b31b1b" alt="arXiv: 2612.11702"></a>
    <a href="https://huggingface.co/TencentARC/WorldRender"><img src="https://img.shields.io/badge/Model-Hugging%20Face-ffd21e?logo=huggingface&logoColor=ffd21e" alt="Model Weights on Hugging Face"></a>
    <a href="https://huggingface.co/datasets/abc235/WorldRender-bench"><img src="https://img.shields.io/badge/Benchmark-Hugging%20Face-ffd21e?logo=huggingface&logoColor=ffd21e" alt="Benchmark Dataset on Hugging Face"></a>
    <a href="https://www.modelscope.cn/datasets/WorldRender-team/WorldRender"><img src="https://img.shields.io/badge/Main%20Dataset-ModelScope-624aff" alt="WorldRender main training dataset on ModelScope"></a>
  </p>
</div>

<p align="center">
  <a href="https://luocfprime.github.io/WorldRender/" target="_blank" rel="noopener noreferrer">
    <img src="assets/worldrender-teaser-play.webp" alt="Watch the WorldRender teaser on the project page" width="720">
  </a>
</p>

WorldRender pairs proxy-conditioned video generation with a memory benchmark
for camera trajectories that revisit earlier views. The renderer traces those
revisits through the proxy geometry and uses previously generated frames to
recover the appearance of the scene.

## TODO

- [x] Release inference code and the Memory Benchmark evaluation suite.
- [x] Release the proxy-control LoRA weights and demo inputs.
- [x] Launch the [project page](https://luocfprime.github.io/WorldRender/).
- [x] Release the [paper](https://arxiv.org/abs/2612.11702).
- [x] Release the main training dataset on ModelScope.
- [ ] Release the WorldRender-Aux companion dataset.

## Training data

- **Main dataset** is available on ModelScope. It includes first- and third-person RGB videos, aligned white and colored proxies at three levels of detail, camera parameters, and English captions. [WorldRender on ModelScope](https://www.modelscope.cn/datasets/WorldRender-team/WorldRender)
- **WorldRender-Aux** is pending release. It will provide first-person depth, surface normals, optical flow, albedo, roughness, and metallic buffers aligned with the main dataset.

## Quick start

Use Linux x86-64, Python 3.12, and an NVIDIA GPU with BF16 and FlashAttention 2 support. The locked environment uses PyTorch 2.8 with CUDA 12.8. Install uv before running the commands below. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

The GPU needs enough VRAM for the 66 GB BF16 Ref2VA transformer plus sampling buffers. Allow about 150 GB of disk space for model weights.

```sh
git clone https://github.com/TencentARC/WorldRender.git
cd WorldRender
uv sync --frozen --extra inference --no-dev
```

### Download model weights

| Component | Source | Download size |
| --- | --- | ---: |
| MiniMax-H3 Ref2VA and shared components | [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 144 GB |
| WorldRender proxy-control LoRA, rank 384 | [WorldRender](https://huggingface.co/TencentARC/WorldRender) | 4.15 GB |
| DMAD four-step sampler LoRA, rank 128 | [DMAD](https://huggingface.co/ZhengmingYu/DMAD/tree/main/minimax_h3) | 1.38 GB |

Run from the repository root. The WorldRender LoRA is gated on Hugging Face—request access on the model page and run `uv run --frozen hf auth login` before downloading.

```sh
uv run --frozen hf download MiniMaxAI/MiniMax-H3 \
  --include 'transformer_ref/*' --include 'text_encoder/*' \
  --include 'tokenizer/*' --include 'processor/*' --include 'vae/*' \
  --include 'audio_vae/*' --include 'scheduler/*' --include 'audio_scheduler/*' \
  --include 'model_index.json' --include 'modular_model_index.json' --include 'LICENSE' \
  --local-dir weights/h3

uv run --frozen hf download TencentARC/WorldRender \
  worldrender-h3-ref2va-proxy-control-lora.safetensors --local-dir weights/worldrender

uv run --frozen hf download ZhengmingYu/DMAD \
  minimax_h3/dmad_minimax_h3_4step_lora_critic.safetensors --local-dir weights/dmad
```

### Run a demo

```sh
uv run --frozen --extra inference python inference.py \
  --demo glassfront-promenade --download-demo-assets \
  --model weights/h3 \
  --task-adapter weights/worldrender/worldrender-h3-ref2va-proxy-control-lora.safetensors \
  --sampler-adapter weights/dmad/minimax_h3/dmad_minimax_h3_4step_lora_critic.safetensors \
  --output outputs/glassfront-promenade.mp4
```

This downloads the demo data into `demos/<name>/` if it is not already present
(available demos: `glassfront-promenade`, `service-corridors`, `skybridge-court`).
See the [inference guide](docs/inference.md) for custom trajectories, pre-downloading demos, and Docker.

## Memory Benchmark

| Suite | Coverage | WorldRender reference |
| --- | --- | --- |
| Cross-View Revisit | 55 cases | DINOv2 0.6247 · SigLIP 0.7358 |
| Same-Pose Revisit | 12 cases, 144 pairs | PSNR 18.95 dB · LPIPS 0.2637 |

```sh
uv sync --frozen --extra benchmark
uv run --frozen --extra benchmark worldrender-bench --help
```

The [benchmark guide](benchmark/README.md) covers data download, submission formats, and scoring for any model.
To reproduce the WorldRender reference scores, see [generating benchmark submissions](docs/inference.md#generate-benchmark-submissions).

## Citation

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

## Acknowledgments and license

WorldRender builds on [SolarRenderer](https://github.com/Enderfga/SolarRenderer). See [NOTICE](NOTICE) for attribution.

- Code, demos, and tools: [Apache 2.0](LICENSE).
- WorldRender LoRA: Model Derivative under the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
- Memory Benchmark data: [dataset license](https://huggingface.co/datasets/abc235/WorldRender-bench/blob/main/LICENSE).
- Training data is governed by the WorldRender Dataset License. [ModelScope dataset card](https://www.modelscope.cn/datasets/WorldRender-team/WorldRender)
