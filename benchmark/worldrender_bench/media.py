"""Read submitted video on the proxy timeline without stretching its duration."""

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image


class IncompleteVideo(ValueError):
    """A video lacks decodable coverage for at least one required frame."""


class InvalidFrameCount(IncompleteVideo):
    """The decoded submission differs from the exact retained frame count."""


def read_video(
    path: Path,
    indices: set[int],
    expected_frames: int | None = None,
    expected_fps: int | None = None,
):
    """Decode exact frame indices and validate all timestamps and total length."""
    result = {}
    previous = None
    origin = None
    resolution = None
    count = 0
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise IncompleteVideo(f"No video stream in {path}")
            for index, frame in enumerate(container.decode(video=0)):
                if frame.pts is None or frame.time_base is None:
                    raise IncompleteVideo(f"Missing video timestamps in {path}")
                timestamp = frame.pts * frame.time_base
                if origin is None:
                    origin = timestamp
                if (
                    expected_fps is not None
                    and abs(timestamp - origin - Fraction(index, expected_fps)) > frame.time_base
                ):
                    raise IncompleteVideo(
                        f"Input video does not follow the {expected_fps} FPS grid: {path}"
                    )
                if previous is not None and timestamp <= previous:
                    raise IncompleteVideo(f"Non-increasing video timestamps in {path}")
                previous = timestamp
                current = (frame.width, frame.height)
                if resolution is not None and resolution != current:
                    raise IncompleteVideo(f"Changing video resolution in {path}")
                resolution = current
                if index in indices:
                    result[index] = frame.to_ndarray(format="rgb24")
                count += 1
    except (av.FFmpegError, OSError) as error:
        raise IncompleteVideo(f"Cannot decode {path}: {error}") from error
    if expected_frames is not None and count != expected_frames:
        raise InvalidFrameCount(f"{path}: actual_frames={count}, expected_frames={expected_frames}")
    if count == 0 or set(result) != indices:
        raise IncompleteVideo(f"Missing requested frames in {path}")
    return result, {"frames": count, "width": resolution[0], "height": resolution[1]}


def validate(data, runs):
    from .dataset import (
        HEIGHT,
        WIDTH,
        evaluation_protocol,
        load_cases,
        load_meta,
        select_cases,
        submission_video,
    )

    cases = load_cases(data)
    is_exact = (data / "export.json").is_file() and evaluation_protocol(data) == "exact_revisit"
    reports = {}
    for run_id in runs:
        if is_exact and run_id == "oracle":
            raise ValueError("Oracle is only supported for Cross-View")
        meta = load_meta(data, run_id)
        if is_exact and meta.tiers != [0]:
            raise ValueError("Same-Pose submissions must declare tiers: [0]")
        rows = {}
        for case in select_cases(cases, meta):
            path = (
                data / "cases" / case.case_id / "gt_rgb.mp4"
                if run_id == "oracle"
                else submission_video(data, run_id, case.case_id)
            )
            _, spec = read_video(
                path, set(), case.frames, expected_fps=case.fps if is_exact else None
            )
            if is_exact and (spec["width"], spec["height"]) != (WIDTH, HEIGHT):
                raise IncompleteVideo(f"Same-Pose scoring requires {WIDTH}x{HEIGHT}: {path}")
            rows[case.case_id] = spec
        reports[run_id] = {"meta": meta.model_dump(), "cases": rows}
    return reports


def contact_sheet(rows, frames):
    size = (336, 192)
    sheet = Image.new("RGB", (size[0] * len(frames), size[1] * len(rows)))
    for row, images in enumerate(rows):
        for column, frame in enumerate(frames):
            image = Image.fromarray(images[frame]).resize(size, Image.Resampling.BILINEAR)
            sheet.paste(image, (column * size[0], row * size[1]))
    return sheet


def resize_frames(frames):
    """Put decoded frames on the evaluation canvas without changing frame indices."""
    from .dataset import HEIGHT, WIDTH

    return {
        index: (
            frame
            if frame.shape[:2] == (HEIGHT, WIDTH)
            else np.array(Image.fromarray(frame).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR))
        )
        for index, frame in frames.items()
    }


def write_sheet(path, rows, frames):
    """Publish a case evidence sheet atomically beside its JSON report."""
    import os
    from tempfile import NamedTemporaryFile

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".jpg", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        contact_sheet(rows, frames).save(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
