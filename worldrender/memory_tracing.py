"""Trace target-visible proxy surfaces into generated history."""

import numpy as np


def target_points(depth, intrinsics, pose, stride):
    y, x = np.mgrid[0 : depth.shape[0] : stride, 0 : depth.shape[1] : stride]
    z = depth[y, x]
    valid = np.isfinite(z) & (z > 0)
    fx, fy, cx, cy = intrinsics
    # UE export intrinsics use edge-origin pixel coordinates; sample pixel centers.
    points = np.stack(((x + 0.5 - cx) * z / fx, (y + 0.5 - cy) * z / fy, z), axis=-1)[valid]
    return points @ pose[:3, :3].T + pose[:3, 3]


def visible(world, pose, intrinsics, width, height, depth=None, atol=0.15, rtol=0.03):
    camera = (world - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    fx, fy, cx, cy = intrinsics
    good = z > 1e-8
    u = np.full(len(z), -1.0)
    v = u.copy()
    u[good] = fx * camera[good, 0] / z[good] + cx
    v[good] = fy * camera[good, 1] / z[good] + cy
    good &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if depth is not None:
        index = np.flatnonzero(good)
        observed = depth[np.floor(v[index]).astype(int), np.floor(u[index]).astype(int)]
        good[index] &= (np.isfinite(observed) & (observed > 0)) & (
            np.abs(observed - z[index]) <= atol + rtol * observed
        )
    return good


def intervals(target_frames, counts, start, stop):
    edges = (
        [start]
        + [(a + b + 1) // 2 for a, b in zip(target_frames, target_frames[1:], strict=False)]
        + [stop]
    )
    spans = []
    for i, count in enumerate(counts):
        if count > 0:
            if spans and spans[-1][1] == edges[i]:
                spans[-1][1] = edges[i + 1]
            else:
                spans.append([edges[i], edges[i + 1]])
    return spans


def trace_memory(depth, poses, intrinsics, start, stop, *, max_references=6):
    """Return historical frame indices and their visible intervals in window-local seconds."""
    candidates = range(0, start - 24, 12)
    if not candidates or max_references == 0:
        return {}
    targets = sorted(set(range(start, stop, 12)) | {stop - 1})
    samples = [target_points(depth[i], intrinsics[i], poses[i], 32) for i in targets]
    offsets = np.cumsum([0] + [len(points) for points in samples])
    world = np.concatenate(samples)
    height, width = depth.shape[1:]

    def visibility(frame):
        return visible(world, poses[frame], intrinsics[frame], width, height, depth[frame])

    covered = visibility(start)
    masks = {frame: visibility(frame) for frame in candidates}
    selected = {}
    while masks and len(selected) < max_references:
        gains = {frame: np.count_nonzero(mask & ~covered) for frame, mask in masks.items()}
        frame = max(gains, key=gains.get)
        if gains[frame] < 30:
            break
        mask = masks.pop(frame)
        covered |= mask
        hits = [mask[a:b].any() for a, b in zip(offsets, offsets[1:], strict=False)]
        selected[frame] = [
            ((a - start) / 24, (b - start) / 24) for a, b in intervals(targets, hits, start, stop)
        ]
    return selected
