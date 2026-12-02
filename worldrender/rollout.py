"""Roll out overlapping windows and retain generated keyframes for future revisits."""

from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import av
import numpy as np
from PIL import Image

from worldrender.conditioning import reference_prompt
from worldrender.memory_tracing import trace_memory


@dataclass
class Window:
    start: int
    stop: int
    prompt: str
    memory_source_frames: list[int]


def trace_windows(
    total, geometry, caption, has_opening, *, captions=None, window_captions=None, window_frames=158
):
    # H3 pads the long showcase's 360-frame windows to its 362-frame encoding grid.
    span = 360 if window_frames == 362 else window_frames
    windows = []
    for start in range(0, max(1, total - 1), span - 1):
        stop = min(start + span, total)
        text = caption
        if window_captions is not None:
            text = window_captions[start, stop]
        elif captions is not None:
            first_new = start + int(start > 0)
            covered = [
                item["caption"].removeprefix("[Shot 1]").strip()
                for item in captions
                if item["local_start"] < stop and first_new < item["local_stop"]
            ]
            if not covered:
                raise ValueError(f"No caption overlapping [{start}, {stop})")
            text = "[Shot 1] " + " ".join(dict.fromkeys(covered))
        memories = trace_memory(*geometry, start, stop) if geometry is not None else {}
        prompt = reference_prompt(text, has_opening or start > 0, memories)
        windows.append(Window(start, stop, prompt, list(memories)))
    return windows


def rollout(renderer, frames, windows, window_frames, first, seed, *, on_window_end=None):
    """Commit new frames once and take every historical picture from that output."""
    frames = iter(frames)
    bank = {}
    boundary = None
    needed = {i for window in windows for i in window.memory_source_frames}
    for index, window in enumerate(windows, 1):
        length = window.stop - window.start
        boundary_committed = boundary is not None
        proxy = [boundary] if boundary_committed else []
        proxy.extend(islice(frames, length - len(proxy)))
        if len(proxy) != length:
            raise ValueError("Proxy video ended before the final window")
        boundary = proxy[-1]
        proxy.extend([boundary] * (window_frames - length))
        pictures = [bank[i] for i in window.memory_source_frames]
        print(
            f"Frames [{window.start}, {window.stop}), memory frames {window.memory_source_frames}",
            flush=True,
        )
        pixels = renderer.render_window(np.stack(proxy), window.prompt, first, pictures, seed)
        for offset in range(1 if boundary_committed else 0, length):
            frame = window.start + offset
            if frame in needed:
                bank[frame] = pixels[offset].copy()
            yield pixels[offset]
        first = pixels[length - 1].copy()
        if on_window_end is not None:
            on_window_end(index)
    if next(frames, None) is not None:
        raise ValueError("Proxy video extends beyond the final window")


def load_geometry(depth, cameras):
    depths = np.load(depth, mmap_mode="r")
    with np.load(cameras) as camera:
        pose_key = "c2w" if "c2w" in camera else "pose"
        poses, intrinsics = camera[pose_key], camera["intrinsics"]
    n = len(depths)
    if not n or depths.shape != (n, 768, 1344) or depths.dtype.kind != "f":
        raise ValueError("Expected nonempty floating depth [N,768,1344]")
    if poses.shape != (n, 4, 4) or intrinsics.shape != (n, 4):
        raise ValueError("Expected c2w [N,4,4] and intrinsics [N,4]")
    if (
        not np.isfinite(poses).all()
        or not np.isfinite(intrinsics).all()
        or (intrinsics[:, :2] <= 0).any()
    ):
        raise ValueError("Camera parameters must be finite and focal lengths positive")
    return depths, poses, intrinsics


def write_mp4(output, frames, *, lossless=False):
    count = 0
    with av.open(str(output), "w") as dest:
        video = dest.add_stream("libx264rgb" if lossless else "libx264", rate=24)
        video.width, video.height = 1344, 768
        video.pix_fmt = "rgb24" if lossless else "yuv420p"
        if lossless:
            video.options = {"crf": "0", "preset": "fast"}
        for rgb in frames:
            dest.mux(video.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
            count += 1
        dest.mux(video.encode())
    return count


def render_video(
    proxy,
    depth,
    cameras,
    model,
    task_adapter,
    sampler_adapter,
    output,
    prompt,
    first,
    seed,
    captions=None,
    window_frames=158,
):
    from worldrender.renderer import WorldRenderer

    opening = None
    if first:
        with Image.open(first) as image:
            if image.width * 768 != image.height * 1344:
                raise ValueError("Opening image must match the proxy canvas")
            opening = np.array(image.convert("RGB").resize((1344, 768), Image.Resampling.LANCZOS))

    with av.open(str(proxy)) as source:
        stream = source.streams.video[0]
        if stream.width * 768 != stream.height * 1344 or stream.average_rate != 24:
            raise ValueError("Expected a 7:4 proxy video at 24 FPS")
        if (depth is None) != (cameras is None):
            raise ValueError("Provide depth and cameras together for memory tracing")
        geometry = load_geometry(depth, cameras) if depth is not None else None
        frames = (
            frame.to_ndarray(format="rgb24", width=1344, height=768)
            for frame in source.decode(stream)
        )
        if geometry is None:
            limit = 360 if window_frames == 362 else window_frames
            frames = list(islice(frames, limit + 1))
            total = len(frames)
            if not 0 < total <= limit:
                raise ValueError("Provide depth and cameras to trace a multi-window trajectory")
        else:
            total = len(geometry[0])
        if captions is not None and any(
            not 0 <= item["local_start"] < item["local_stop"] <= total for item in captions
        ):
            raise ValueError("Caption intervals must lie within the proxy timeline")
        windows = trace_windows(
            total,
            geometry,
            prompt,
            opening is not None,
            captions=captions,
            window_frames=window_frames,
        )
        renderer = WorldRenderer(model, task_adapter, sampler_adapter, window_frames=window_frames)
        generated = rollout(renderer, frames, windows, window_frames, opening, seed)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output.parent, suffix=".mp4", delete=False) as temp:
            pending = Path(temp.name)
        try:
            write_mp4(pending, generated)
            pending.replace(output)
        finally:
            pending.unlink(missing_ok=True)
