"""Score cross-view correspondence and same-view fidelity on the proxy grid."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
from pydantic import Field, model_validator

from .dataset import (
    HEIGHT,
    WIDTH,
    Record,
    Setting,
    Tier,
    load_cases,
    load_endpoints,
    load_meta,
    select_cases,
    submission_video,
)
from .media import IncompleteVideo, InvalidFrameCount, read_video, resize_frames, write_sheet

PATCH = 14
DINO_MODEL = "facebook/dinov2-large"
DINO_REVISION = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
SIGLIP_MODEL = "google/siglip-so400m-patch14-384"
SIGLIP_REVISION = "9fdffc58afc957d1a03a25b10dba0329ab15c2a3"


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".json", delete=False
    ) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class DinoFeatures:
    def __init__(self, model, device):
        import torch
        from transformers import Dinov2Model

        self.torch = torch
        self.device = torch.device(device)
        self.revision = DINO_REVISION if model == DINO_MODEL else None
        self.model = Dinov2Model.from_pretrained(model, revision=self.revision).to(device).eval()
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device)[:, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device)[:, None, None]

    def __call__(self, frame):
        torch = self.torch
        if frame.shape[:2] != (HEIGHT, WIDTH):
            frame = np.array(
                Image.fromarray(frame).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
            )
        with torch.inference_mode():
            image = torch.from_numpy(frame).to(self.device).permute(2, 0, 1).float() / 255
            image = (image - self.mean) / self.std
            image = torch.nn.functional.pad(
                image[None], (0, 0, 0, -HEIGHT % PATCH), mode="replicate"
            )
            output = self.model(pixel_values=image).last_hidden_state[0, 1:]
            grid = output.reshape(image.shape[-2] // PATCH, WIDTH // PATCH, -1)
            return torch.nn.functional.normalize(grid, dim=-1).cpu().numpy()


class SiglipFeatures:
    def __init__(self, model, device):
        import torch
        from transformers import SiglipVisionModel

        self.torch = torch
        self.device = device
        self.revision = SIGLIP_REVISION if model == SIGLIP_MODEL else None
        self.model = (
            SiglipVisionModel.from_pretrained(model, revision=self.revision).to(device).eval()
        )
        config = self.model.config
        self.grid = config.image_size // config.patch_size
        # Use a whole number of patches so the grid covers the full normalized canvas.
        self.size = self.grid * config.patch_size

    def __call__(self, frame):
        image = Image.fromarray(frame).resize((self.size, self.size), Image.Resampling.BICUBIC)
        torch = self.torch
        with torch.inference_mode():
            pixels = torch.from_numpy(np.array(image)).to(self.device).permute(2, 0, 1)
            output = self.model(pixel_values=pixels[None].float() / 127.5 - 1).last_hidden_state
            grid = output.reshape(self.grid, self.grid, -1)
            return torch.nn.functional.normalize(grid, dim=-1).cpu().numpy()


class SpatialLpips:
    def __init__(self, device):
        import lpips
        import torch

        self.torch = torch
        self.device = device
        self.model = lpips.LPIPS(net="vgg", spatial=True).to(device).eval()

    def __call__(self, target, output, patches):
        torch = self.torch
        images = []
        for frame in (target, output):
            if frame.shape[:2] != (HEIGHT, WIDTH):
                frame = np.array(
                    Image.fromarray(frame).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
                )
            images.append(torch.from_numpy(frame).to(self.device).permute(2, 0, 1)[None])
        mask = np.zeros(((HEIGHT + PATCH - 1) // PATCH, WIDTH // PATCH), dtype=bool)
        mask[patches[:, 1], patches[:, 0]] = True
        pixels = mask.repeat(PATCH, axis=0).repeat(PATCH, axis=1)[:HEIGHT]
        with torch.inference_mode():
            distance = self.model(*(image.float() / 127.5 - 1 for image in images))[0, 0]
            return float(distance[torch.from_numpy(pixels).to(self.device)].mean())


def similarities(source, target, a, b):
    """Compare patch pairs with valid target neighbors, including the center."""
    best = np.full(len(a), -np.inf, dtype=np.float32)
    source_vectors = source[a[:, 1], a[:, 0]]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x, y = b[:, 0] + dx, b[:, 1] + dy
            valid = (0 <= x) & (x < target.shape[1]) & (0 <= y) & (y < target.shape[0])
            scores = np.einsum("ij,ij->i", source_vectors[valid], target[y[valid], x[valid]])
            best[valid] = np.maximum(best[valid], scores)
    return best


class MissingSupport(ValueError):
    """A question lacks its complete, fixed geometry export."""


def load_correspondences(path, case):
    try:
        with np.load(path, allow_pickle=False) as archive:
            pairs = archive["patch_pairs"]
            history = archive["history_xy"]
            revisit = archive["revisit_xy"]
            samples = archive["sample_indices"]
            target_samples = int(archive["target_samples"])
        if (
            pairs.shape != (case.patch_pair_count, 4)
            or history.shape != (case.support_count, 2)
            or revisit.shape != history.shape
            or samples.shape != (case.support_count,)
            or target_samples != case.target_samples
            or not np.issubdtype(pairs.dtype, np.integer)
            or not np.issubdtype(samples.dtype, np.integer)
        ):
            raise MissingSupport("Geometry sizes differ from the case binding")
        if (
            not np.isfinite(history).all()
            or not np.isfinite(revisit).all()
            or not ((0 <= history) & (history < [WIDTH, HEIGHT])).all()
            or not ((0 <= revisit) & (revisit < [WIDTH, HEIGHT])).all()
            or not ((0 <= samples) & (samples < target_samples)).all()
            or len(np.unique(samples)) != len(samples)
        ):
            raise MissingSupport("Invalid geometric samples or projected coordinates")
        expected = np.unique(
            np.floor(np.column_stack((history, revisit)) / PATCH).astype(np.int64), axis=0
        )
        if not np.array_equal(pairs, expected):
            raise MissingSupport("Fixed patch pairs differ from the strict support projection")
        return pairs, history / [WIDTH, HEIGHT], revisit / [WIDTH, HEIGHT]
    except (OSError, KeyError, ValueError) as error:
        raise MissingSupport(f"Cannot load complete support from {path}: {error}") from error


def bidirectional_dino(history, revisit, pairs):
    """Average each direction over the same fixed geometric pair set."""
    a, b = pairs[:, :2], pairs[:, 2:]
    forward = float(similarities(history, revisit, a, b).mean(dtype=np.float64))
    backward = float(similarities(revisit, history, b, a).mean(dtype=np.float64))
    return {
        "dino_forward": forward,
        "dino_backward": backward,
        "dino_bidirectional": (forward + backward) / 2,
    }


def siglip_forward(history, revisit, source_uv, target_uv, grid):
    pairs = np.unique(
        np.floor(np.column_stack((source_uv, target_uv)) * grid).astype(np.int64), axis=0
    )
    patches, inverse = np.unique(pairs[:, 2:], axis=0, return_inverse=True)
    best = np.full(len(patches), -np.inf, dtype=np.float32)
    np.maximum.at(best, inverse, similarities(history, revisit, pairs[:, :2], pairs[:, 2:]))
    return float(best.mean(dtype=np.float64))


class FeatureReport(Record):
    run_id: str
    case_id: str
    setting: Setting
    tier: Tier
    frames: int = Field(gt=0)
    feature_models: dict[str, str]
    status: str
    raw_resolution: tuple[int, int] | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    reason: str | None = None

    @model_validator(mode="after")
    def check_result(self):
        if set(self.feature_models) != {"dino", "siglip"}:
            raise ValueError("Report must identify both feature models")
        if self.status == "scored":
            expected = {"dino_forward", "dino_backward", "dino_bidirectional", "reproj_siglip"}
            if self.setting == "gt_memory":
                expected |= {"query_dino", "query_siglip", "query_lpips"}
            if (
                set(self.metrics) != expected
                or self.raw_resolution is None
                or self.reason is not None
            ):
                raise ValueError("Incomplete scored feature report")
        elif (
            self.status not in {"invalid_frame_count", "invalid_video", "missing_support"}
            or not self.reason
            or self.metrics
        ):
            raise ValueError("Invalid coverage failure report")
        return self

    def check_case(self, run_id, case, meta):
        if (self.run_id, self.case_id, self.setting, self.tier, self.frames) != (
            run_id,
            case.case_id,
            meta.setting,
            case.tier,
            case.frames,
        ):
            raise ValueError(f"Report identity differs from {run_id}/{case.case_id}")
        return self


def mean_metrics(reports, keys):
    if not keys:
        return {}
    return {
        metric: float(np.mean([reports[key].metrics[metric] for key in keys]))
        for metric in reports[keys[0]].metrics
    }


def summarize(data, runs, results_dir, baseline=None, allow_incomplete=False):
    """Reduce independent reports on CPU, preserving each tier's comparison cohort."""
    if baseline is not None and baseline not in runs:
        runs = [*runs, baseline]
    cases = load_cases(data)
    metas = {run: load_meta(data, run) for run in runs}
    reports, missing = {}, []
    feature_models = set()
    for run, meta in metas.items():
        reports[run] = {}
        for case in select_cases(cases, meta):
            path = results_dir / run / "cases" / f"{case.case_id}.json"
            if not path.is_file():
                missing.append((run, case.case_id))
                continue
            report = FeatureReport.model_validate_json(path.read_bytes()).check_case(
                run, case, meta
            )
            feature_models.add(tuple(sorted(report.feature_models.items())))
            reports[run][case.case_id] = report
    if missing and not allow_incomplete:
        raise ValueError(f"Missing case reports: {missing}")
    if len(feature_models) > 1:
        raise ValueError("Cannot compare reports computed with different feature models")
    summary = {
        "primary_metric": "dino_bidirectional",
        "aggregation": "equal_question",
        "missing_reports": missing,
        "settings": {},
    }
    for setting in ("self_rollout", "i2v_self_rollout", "gt_memory"):
        members = [run for run in runs if metas[run].setting == setting]
        if not members:
            continue
        strata = {}
        for tier in range(3):
            participants = [run for run in members if tier in metas[run].tiers]
            expected = [c.case_id for c in cases if c.tier == tier]
            valid = {
                run: {
                    key
                    for key, row in reports[run].items()
                    if row.tier == tier and row.status == "scored"
                }
                for run in participants
            }
            shared = (
                sorted(set.intersection(*(valid[run] for run in participants)))
                if participants
                else []
            )
            strata[str(tier)] = {
                "expected_cases": len(expected),
                "shared_cases": shared,
                "runs": {
                    run: {
                        "scorable_cases": len(valid[run]),
                        "metrics": mean_metrics(reports[run], shared),
                        "available_metrics": mean_metrics(reports[run], sorted(valid[run])),
                        "coverage_failures": {
                            key: reports[run][key].reason
                            if key in reports[run]
                            else "missing_report"
                            for key in expected
                            if key not in valid[run]
                        },
                    }
                    for run in participants
                },
            }
            if baseline in participants:
                deltas = {}
                for run in participants:
                    if run == baseline:
                        continue
                    paired = sorted(valid[run] & valid[baseline])
                    left, right = (
                        mean_metrics(reports[run], paired),
                        mean_metrics(reports[baseline], paired),
                    )
                    deltas[run] = {
                        "cases": paired,
                        "metrics": {k: left[k] - right[k] for k in left},
                    }
                strata[str(tier)]["paired_deltas_run_minus_baseline"] = deltas
        full = [run for run in members if metas[run].tiers == [0, 1, 2]]
        valid_full = [
            {key for key, row in reports[run].items() if row.status == "scored"} for run in full
        ]
        shared_full = sorted(set.intersection(*valid_full)) if full else []
        full_runs = {}
        for run in full:
            by_tier = [
                [key for key in shared_full if reports[run][key].tier == tier] for tier in range(3)
            ]
            tier_means = [mean_metrics(reports[run], keys) for keys in by_tier]
            full_runs[run] = {
                "metrics": mean_metrics(reports[run], shared_full),
                "macro_average": {
                    metric: float(np.mean([values[metric] for values in tier_means]))
                    for metric in tier_means[0]
                }
                if all(tier_means)
                else {},
            }
        summary["settings"][setting] = {
            "tiers": strata,
            "full_coverage": {"shared_cases": shared_full, "runs": full_runs},
        }
    write_report(results_dir / "summary.json", summary)
    return summary


def evaluate(
    data,
    runs,
    output,
    dino_model,
    siglip_model,
    device,
    shard_index=0,
    shard_count=1,
    case_ids=None,
    resume=False,
    baseline=None,
):
    cases = load_cases(data)
    config = {"dino": dino_model, "siglip": siglip_model}
    pending = []
    for run in runs:
        meta = load_meta(data, run)
        for case in select_cases(cases, meta, shard_index, shard_count, case_ids):
            path = output / run / "cases" / f"{case.case_id}.json"
            if path.exists():
                if not resume:
                    raise FileExistsError(path)
                try:
                    saved = FeatureReport.model_validate_json(path.read_bytes()).check_case(
                        run, case, meta
                    )
                except ValueError:
                    saved = None
                if saved is not None:
                    if saved.feature_models != config:
                        raise ValueError(f"Feature models differ from the existing report: {path}")
                    if saved.status != "scored" or path.with_suffix(".jpg").is_file():
                        continue
            pending.append((run, meta, case, path))
    dino = siglip = lpips = None
    for run, meta, case, path in pending:
        public = data / "cases" / case.case_id
        report = FeatureReport(
            run_id=run,
            case_id=case.case_id,
            setting=meta.setting,
            tier=case.tier,
            frames=case.frames,
            feature_models=config,
            status="invalid_video",
            reason="Not evaluated",
        )
        try:
            endpoints = load_endpoints(data, case)
            pairs, source_uv, target_uv = load_correspondences(
                data / "eval" / case.case_id / "correspondences.npz", endpoints
            )
        except (MissingSupport, OSError, ValueError) as error:
            report.status, report.reason = "missing_support", str(error)
        else:
            h, r = endpoints.history_local_frame, endpoints.revisit_local_frame
            try:
                path_video = (
                    public / "gt_rgb.mp4"
                    if run == "oracle"
                    else submission_video(data, run, case.case_id)
                )
                generated, spec = read_video(path_video, {h, r}, case.frames)
                proxy, _ = read_video(public / "proxy_white.mp4", {h, r}, case.frames)
                gt = (
                    read_video(public / "gt_rgb.mp4", {h, r}, case.frames)[0]
                    if meta.setting == "gt_memory"
                    else {}
                )
            except InvalidFrameCount as error:
                report.status, report.reason = "invalid_frame_count", str(error)
            except IncompleteVideo as error:
                report.status, report.reason = "invalid_video", str(error)
            else:
                if dino is None:
                    dino, siglip = (
                        DinoFeatures(dino_model, device),
                        SiglipFeatures(siglip_model, device),
                    )
                if meta.setting == "gt_memory" and lpips is None:
                    lpips = SpatialLpips(device)
                generated, proxy, gt = (
                    resize_frames(generated),
                    resize_frames(proxy),
                    resize_frames(gt),
                )
                history = gt[h] if meta.setting == "gt_memory" else generated[h]
                dh, dr = dino(history), dino(generated[r])
                metrics = bidirectional_dino(dh, dr, pairs)
                sr = siglip(generated[r])
                metrics["reproj_siglip"] = siglip_forward(
                    siglip(history), sr, source_uv, target_uv, siglip.grid
                )
                if meta.setting == "gt_memory":
                    patches = np.unique(pairs[:, 2:], axis=0)
                    metrics["query_dino"] = float(
                        similarities(dino(gt[r]), dr, patches, patches).mean(dtype=np.float64)
                    )
                    sp = np.unique(np.floor(target_uv * siglip.grid).astype(np.int64), axis=0)
                    metrics["query_siglip"] = float(
                        similarities(siglip(gt[r]), sr, sp, sp).mean(dtype=np.float64)
                    )
                    metrics["query_lpips"] = lpips(gt[r], generated[r], patches)
                report.status, report.reason = "scored", None
                report.metrics = metrics
                report.raw_resolution = (spec["width"], spec["height"])
                path.parent.mkdir(parents=True, exist_ok=True)
                write_sheet(
                    path.with_suffix(".jpg"),
                    [proxy, {h: history, r: generated[r]}] + ([gt] if gt else []),
                    [h, r],
                )
        write_report(path, report.model_dump(mode="json"))
    if shard_count == 1 and case_ids is None:
        return summarize(data, runs, output, baseline)
    return {"written_cases": len(pending)}
