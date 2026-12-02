"""Encode proxy and memory observations, sample a window and decode its RGB frames."""

from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference, MiniMaxH3VideoReference
from PIL import Image
from safetensors.torch import load_file

from worldrender.codec import decode_h3_latents
from worldrender.encoder import load_encoder
from worldrender.feed_forward import enable_feed_forward_chunking
from worldrender.layout import packed_layout, patchify_video, unpatchify_video


# Adapted from SolarRenderer. Sum both low-rank updates in FP32 before rounding.
def merge_adapters(model, task_adapter, sampler_adapter, device):
    states = []
    for path, rank in [(task_adapter, 384), (sampler_adapter, 128)]:
        tensors = load_file(str(path))
        pairs = {}
        for key, value in tensors.items():
            key = (
                key.replace(".default.weight", ".weight")
                .replace(".lora.down.", ".lora_A.")
                .replace(".lora.up.", ".lora_B.")
            )
            name, side, suffix = key.rsplit(".", 2)
            if suffix != "weight" or side not in {"lora_A", "lora_B"} or value.ndim != 2:
                raise ValueError(f"Unexpected adapter tensor {key}")
            if value.shape[0 if side == "lora_A" else 1] != rank or side in pairs.setdefault(
                name, {}
            ):
                raise ValueError(f"Invalid adapter rank or duplicate tensor at {key}")
            pairs[name][side] = value
        if len(pairs) != 312 or any(pair.keys() != {"lora_A", "lora_B"} for pair in pairs.values()):
            raise ValueError("Expected 312 complete H3 adapter pairs")
        states.append(pairs)
    if states[0].keys() != states[1].keys():
        raise ValueError("Task and sampler adapters target different projections")
    with torch.no_grad():
        for name in states[0]:
            weight = model.get_submodule(name).weight
            up = torch.cat([state[name]["lora_B"] for state in states], dim=1).to(
                device, torch.float32
            )
            down = torch.cat([state[name]["lora_A"] for state in states]).to(device, torch.float32)
            weight.copy_(weight.to(device, torch.float32) + up @ down)


class WorldRenderer:
    def __init__(
        self, model_path, task_adapter, sampler_adapter, device="cuda:0", *, window_frames=158
    ):
        self.device = torch.device(device)
        model_path = str(Path(model_path).resolve(strict=True))
        self.model, info = MiniMaxH3Transformer3DModel.from_pretrained(
            model_path,
            subfolder="transformer_ref",
            torch_dtype=torch.bfloat16,
            output_loading_info=True,
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info.get(key):
                raise ValueError(f"H3 checkpoint {key}: {info[key]}")
        self.model.eval().requires_grad_(False)
        merge_adapters(self.model, task_adapter, sampler_adapter, self.device)
        self.model.set_attention_backend("flash")
        enable_feed_forward_chunking(self.model)
        self.encoder = load_encoder(model_path, window_frames)
        self.decoder = AutoencoderKLMiniMaxH3.from_pretrained(
            model_path, subfolder="vae", torch_dtype=torch.float32
        ).eval()
        silence = load_file(str(Path(__file__).with_name("silence.safetensors")))
        self.silence = silence["silence_158f"]
        if window_frames > 158:
            # Preserve the AudioVAE transients and repeat the steady middle column.
            source = silence["silence_170f"]
            size = round(window_frames / 24 * 40)
            middle = source[..., source.shape[-1] // 2 : source.shape[-1] // 2 + 1]
            self.silence = torch.cat(
                (source[..., :20], middle.expand(-1, -1, size - 40), source[..., -20:]), dim=-1
            )

    @torch.inference_mode()
    def render_window(self, proxy, prompt, first, pictures, seed):
        refs = [MiniMaxH3VideoReference(frames=proxy, fps=24.0)]
        if first is not None:
            refs.append(
                MiniMaxH3VideoReference(frames=np.repeat(first[None], 13, axis=0), fps=24.0)
            )
        refs.extend(MiniMaxH3ImageReference(image=Image.fromarray(rgb)) for rgb in pictures)
        self.encoder.text_encoder.to(self.device)
        self.encoder.vae.to(self.device)
        state = self.encoder(
            prompt=prompt, references=refs, height=768, width=1344, num_frames=len(proxy)
        )
        latents = [item[0].to(self.device) for item in state.get("condition_latents")]
        if first is not None:
            latents[1] = latents[1][:, :1].contiguous()
        if [tuple(x.shape) for x in latents] != [(24, (len(proxy) - 5) // 17 * 5 + 2, 48, 84)] + [
            (24, 1, 48, 84)
        ] * (len(refs) - 1):
            raise ValueError("Visual references do not match the H3 window canvas")
        embeds = state.get("prompt_embeds").reshape(1, -1, 5120).to(self.device, torch.bfloat16)
        tags = state.get("text_token_tags").reshape(-1).cpu().numpy()
        del state
        self.encoder.text_encoder.cpu()
        self.encoder.vae.cpu()
        torch.cuda.empty_cache()
        self.model.to(self.device)
        latent = self._sample(latents, embeds, tags, first is not None, len(pictures), seed)
        self.model.cpu()
        torch.cuda.empty_cache()
        self.decoder.to(self.device)
        decoded = decode_h3_latents(self.decoder, latent, device=self.device)
        pixels = decoded[0].permute(1, 2, 3, 0).mul(255).round().to(torch.uint8).cpu().numpy()
        self.decoder.cpu()
        return pixels

    def _sample(self, latents, embeds, tags, has_first, memory_count, seed):
        # SolarRenderer's deterministic four-step Euler path with aligned observations.
        generator = torch.Generator(device=self.device).manual_seed(seed)

        def noise(shape):
            return torch.randn(shape, generator=generator, device=self.device, dtype=torch.float32)

        _, frames, height, width = latents[0].shape
        audio = self.silence.to(self.device, torch.float32).permute(0, 2, 1).reshape(1, -1, 32)
        noise((1, 24, 1, height, width))  # Preserve the reference sampler's anchor draw.
        audio_noise = noise(audio.shape)
        current = noise((1, 24, frames, height, width))
        observations = []
        for latent in latents:
            clean = latent.float().unsqueeze(0)
            observations.append(patchify_video(0.999 * clean + (1.0 - 0.999) * noise(clean.shape)))
        layout = packed_layout(
            tags, frames, height, width, self.silence.shape[-1], has_first, memory_count
        )
        layout = {name: torch.from_numpy(value).to(self.device) for name, value in layout.items()}
        base = np.linspace(1, 0, 5, dtype=np.float32)
        video_sigma = 12 * base / (1 + 11 * base)
        audio_sigma = 3 * base / (1 + 2 * base)
        for i in range(4):
            rows = patchify_video(current)
            times = torch.full_like(layout["token_tags"], 0.999, dtype=torch.float32)
            times[layout["text_indices"]] = float(1 - video_sigma[i])
            times[layout["video_indices"][-rows.shape[1] :]] = float(1 - video_sigma[i])
            times[layout["audio_indices"]] = float(1 - audio_sigma[i])
            levels, indices = times.unique(return_inverse=True)
            video, _ = self.model(
                hidden_states=torch.cat([*observations, rows], dim=1),
                audio_hidden_states=(1 - float(audio_sigma[i])) * audio
                + float(audio_sigma[i]) * audio_noise,
                encoder_hidden_states=embeds,
                timestep=levels,
                timestep_indices=indices,
                **layout,
                return_dict=False,
            )
            velocity = unpatchify_video(video[:, -rows.shape[1] :], frames, height, width).float()
            if not torch.isfinite(velocity).all():
                raise FloatingPointError("Non-finite H3 velocity")
            clean = current + float(video_sigma[i]) * velocity
            ratio = float(video_sigma[i + 1]) / float(video_sigma[i])
            current = ratio * current + (1 - ratio) * clean
        return current
