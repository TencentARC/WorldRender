# Adapted from SolarRenderer (Apache-2.0) for WorldRender inference.
import math

import numpy as np


def spatial_position_axis(dim: int, patch: int, sqrt_area: float) -> np.ndarray:
    """Build the provider-compatible float64 endpoint-excluded spatial axis."""

    if dim <= 0 or patch <= 0 or dim % patch:
        raise ValueError(f"dim={dim} must be positive and divisible by patch={patch}")
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    return np.linspace(left, left + ratio, dim // patch, endpoint=False) * 32


def frame_position_grid(
    latent_height: int,
    latent_width: int,
    patch_h: int = 2,
    patch_w: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return flattened ``(h,w)`` coordinates and the width axis for a frame."""

    sqrt_area = math.sqrt(latent_height * latent_width)
    height_grid = spatial_position_axis(latent_height, patch_h, sqrt_area)
    width_grid = spatial_position_axis(latent_width, patch_w, sqrt_area)
    grid_h, grid_w = np.meshgrid(height_grid, width_grid, indexing="ij")
    return np.stack((grid_h.reshape(-1), grid_w.reshape(-1)), axis=-1), width_grid


def patchify_video(latents):
    """Pack 2 by 2 spatial patches of B,C,T,H,W into transformer rows."""
    batch, channels, frames, height, width = latents.shape
    patches = latents.reshape(batch, channels, frames, height // 2, 2, width // 2, 2)
    return patches.permute(0, 2, 3, 5, 1, 4, 6).reshape(batch, -1, channels * 4)


def unpatchify_video(rows, frames, height, width):
    batch, _, features = rows.shape
    channels = features // 4
    patches = rows.reshape(batch, frames, height // 2, width // 2, channels, 2, 2)
    return patches.permute(0, 4, 1, 2, 5, 3, 6).reshape(batch, channels, frames, height, width)


def packed_layout(text_tags, frames, height, width, audio_frames, has_first, memory_count):
    """Place proxy and opening observations on the target grid and memories before it."""
    grid, horizontal = frame_position_grid(height, width)
    text_length = len(text_tags)
    origin = text_length + memory_count
    steps = np.resize([1, 4, 4, 4, 4], frames) * (5 / 3)
    times = origin + np.r_[0.0, np.cumsum(steps[:-1])]

    def video_positions(frame_times):
        positions = np.empty((len(frame_times), len(grid), 3))
        positions[:, :, 0] = np.asarray(frame_times)[:, None]
        positions[:, :, 1:] = grid
        return positions.reshape(-1, 3)

    text = np.zeros((text_length, 3))
    text[:, 0] = np.arange(text_length)
    target = video_positions(times)
    observations = [target]
    if has_first:
        observations.append(target[: len(grid)])
    observations.append(video_positions(np.arange(text_length, origin)))
    audio = np.zeros((2 * audio_frames, 3))
    audio[:, 0] = np.tile(origin + np.arange(audio_frames), 2)
    audio[:, 2] = np.repeat(horizontal[[0, -1]], audio_frames)
    positions = np.concatenate([text, *observations, audio, target])
    audio_start = text_length + sum(map(len, observations))
    target_start = audio_start + len(audio)
    video = np.r_[text_length:audio_start, target_start : len(positions)]
    tags = np.zeros(len(positions), dtype=np.int64)
    tags[:text_length] = text_tags
    tags[audio_start:target_start] = 2
    return dict(
        position_ids=positions,
        token_tags=tags,
        video_indices=video,
        audio_indices=np.arange(audio_start, target_start),
        text_indices=np.arange(text_length),
    )
