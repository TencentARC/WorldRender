# Adapted from SolarRenderer (Apache-2.0) for WorldRender inference.
from typing import Any


def decoded_pixel_frames(latent_frames: int) -> int:
    """The VisualVAE writes ``17n+5`` pixel frames for the ``5n+2`` latent frames it was given."""

    if latent_frames < 2 or (latent_frames - 2) % 5:
        raise RuntimeError(f"H3 latents hold {latent_frames} frames, which is not 5n+2")
    return 17 * ((latent_frames - 2) // 5) + 5


def decode_h3_latents(video_vae: Any, latents: Any, *, device: Any) -> Any:
    """Run official latent de-normalization and the ``5n+2`` -> ``17n+5`` VisualVAE decode."""

    import torch

    mean = torch.tensor(video_vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(video_vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
    decoder_input = latents.to(device=device, dtype=torch.float32) * std + mean
    with (
        torch.no_grad(),
        torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ),
    ):
        decoded = video_vae.decode(decoder_input, return_dict=False)[0]
    if not torch.isfinite(decoded).all():
        raise FloatingPointError("Non-finite VAE output before pixel clamp")
    pixel_mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, -1, 1, 1, 1)
    decoded = (decoded.float() * pixel_std + pixel_mean).clamp(0, 1)
    expected = (
        1,
        3,
        decoded_pixel_frames(int(latents.shape[-3])),
        int(latents.shape[-2]) * 16,
        int(latents.shape[-1]) * 16,
    )
    if tuple(decoded.shape) != expected:
        raise RuntimeError(
            f"H3 VisualVAE decoded {tuple(decoded.shape)}, expected {list(expected)}"
        )
    return decoded
