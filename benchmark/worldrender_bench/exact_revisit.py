"""Full-frame consistency at fixed identical control views."""

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .dataset import HEIGHT, WIDTH, Record, load_cases, load_meta, submission_video
from .feature_metrics import DinoFeatures, SiglipFeatures, write_report
from .media import read_video, write_sheet


class Pair(Record):
    history_output_frame: int = Field(ge=0)
    revisit_output_frame: int = Field(ge=0)
    source_frame: int = Field(ge=0)
    gap_seconds: float = Field(gt=0)


class Pairs(Record):
    protocol: Literal["exact_revisit"]
    region: Literal["full_frame"]
    comparison: Literal["generated_history_vs_generated_revisit"]
    pixel_alignment: Literal["identity"]
    pairs: list[Pair] = Field(min_length=12, max_length=12)

    @model_validator(mode="after")
    def unique_pairs(self):
        keys = [(p.history_output_frame, p.revisit_output_frame) for p in self.pairs]
        if len(set(keys)) != len(keys):
            raise ValueError("Repeated scoring pair")
        return self


def load_pairs(data, case):
    record = Pairs.model_validate_json((data / "eval" / case.case_id / "pairs.json").read_bytes())
    with np.load(data / "cases" / case.case_id / "cameras.npz", allow_pickle=False) as camera:
        source = camera["source_frame_indices"]
        for pair in record.pairs:
            h, r = pair.history_output_frame, pair.revisit_output_frame
            if not 0 <= h < r < case.frames or h + r != case.frames - 1:
                raise ValueError("Invalid exact-revisit pair indices")
            if source[h] != source[r] or source[h] != pair.source_frame:
                raise ValueError("Scoring views do not share the same source frame")
            if abs((r - h) / case.fps - pair.gap_seconds) > 1e-8:
                raise ValueError("Pair gap differs from output timeline")
    return record


def psnr(mse):
    return (
        dict(value=None, status="positive_infinity")
        if mse == 0
        else dict(value=-10 * math.log10(mse), status="finite")
    )


def same_position(a, b, *, real_height=None, patch=14):
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError("Expected matching HWC feature grids")
    similarity = np.sum(a.astype(np.float64) * b, axis=-1)
    if real_height is None:
        return float(similarity.mean())
    weights = np.minimum(patch, np.maximum(0, real_height - np.arange(a.shape[0]) * patch))
    return float(np.sum(similarity * weights[:, None]) / (weights.sum() * a.shape[1]))


def reduce_pairs(rows):
    mse = float(np.mean([row["mse"] for row in rows], dtype=np.float64))
    result = {
        key: float(np.mean([row[key] for row in rows], dtype=np.float64))
        for key in ("lpips", "dino", "siglip")
    }
    result.update(
        mse=mse,
        psnr_from_mean_pair_mse=psnr(mse),
        zero_mse_pairs=sum(row["mse"] == 0 for row in rows),
    )
    return result


def weight_identity(model, revision):
    folder = Path(model)
    if not folder.is_dir():
        if revision is None:
            raise ValueError("Use a pinned model revision or a local weight directory")
        return dict(repo_id=model, revision=revision)
    paths = sorted([*folder.glob("*.safetensors"), *folder.glob("pytorch_model*.bin")])
    if not paths:
        raise ValueError("No feature weight files found")
    weights = {}
    for path in paths:
        with path.open("rb") as stream:
            weights[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(folder.resolve()), weights=weights)


class Evaluator:
    """Reuse fixed feature and LPIPS models across independent case reports."""

    def __init__(self, dino_model, siglip_model, device):
        import lpips
        import torch

        self.torch, self.device = torch, device
        self.sanity_checked = False
        self.dino = DinoFeatures(dino_model, device)
        self.siglip = SiglipFeatures(siglip_model, device)
        self.lpips = lpips.LPIPS(net="vgg", version="0.1", spatial=False).to(device).eval()
        from importlib.metadata import version

        lpips_hash = hashlib.sha256()
        for name, value in sorted(self.lpips.state_dict().items()):
            lpips_hash.update(name.encode())
            lpips_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
        self.config = dict(
            protocol="exact_revisit",
            dino=weight_identity(dino_model, self.dino.revision),
            siglip=weight_identity(siglip_model, self.siglip.revision),
            lpips="0.1.4-vgg-v0.1-spatialFalse",
            lpips_weights_sha256=lpips_hash.hexdigest(),
            versions={
                name: version(name)
                for name in ("lpips", "transformers", "torchvision", "Pillow", "av")
            },
            canvas=[WIDTH, HEIGHT],
            rgb_range=[0, 1],
            dino_bottom_real_area=12 / 14,
            psnr_reduction="mean_pair_mse_then_db",
            torch=torch.__version__,
            dino_grid=[55, 96],
            siglip_grid=[self.siglip.grid, self.siglip.grid],
            siglip_resize=[self.siglip.size, self.siglip.size],
            precision="float32",
            matmul_precision=torch.get_float32_matmul_precision(),
            cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
        )

    def score(self, data: Path, run_id, case, output: Path, *, setting, resume=False):
        pairs = load_pairs(data, case)
        indices = {v for p in pairs.pairs for v in (p.history_output_frame, p.revisit_output_frame)}
        video = submission_video(data, run_id, case.case_id)
        with video.open("rb") as stream:
            video_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        pair_hash = hashlib.sha256(pairs.model_dump_json().encode()).hexdigest()
        folder = output / "exact_revisit" / run_id
        report_path = folder / (case.case_id + ".json")
        if resume and report_path.exists():
            existing = json.loads(report_path.read_bytes())
            if (
                existing["config"],
                existing["video_sha256"],
                existing["pairs_sha256"],
                existing["case_id"],
                existing["run_id"],
                existing["setting"],
            ) != (self.config, video_hash, pair_hash, case.case_id, run_id, setting):
                raise ValueError("Existing report differs from the current scoring inputs")
            return existing
        frames, spec = read_video(video, indices, case.frames, expected_fps=case.fps)
        if (spec["width"], spec["height"]) != (WIDTH, HEIGHT):
            raise ValueError("Exact-revisit scoring expects the declared canvas")
        dino = {i: self.dino(frame) for i, frame in frames.items()}
        siglip = {i: self.siglip(frame) for i, frame in frames.items()}
        rows = []
        torch = self.torch
        if not self.sanity_checked:
            index = min(indices)
            for vectors in (dino[index], siglip[index]):
                if abs(same_position(vectors, vectors) - 1) > 1e-5:
                    raise ValueError("Feature identity sanity check failed")
            image = (
                torch.from_numpy(frames[index]).to(self.device).permute(2, 0, 1)[None].float()
                / 127.5
                - 1
            )
            with torch.inference_mode():
                if abs(float(self.lpips(image, image).item())) > 1e-6:
                    raise ValueError("LPIPS identity sanity check failed")
            self.sanity_checked = True
        for pair in pairs.pairs:
            h, r = pair.history_output_frame, pair.revisit_output_frame
            a, b = frames[h], frames[r]
            mse = float(np.mean(((a.astype(np.float64) - b) / 255) ** 2))
            images = [
                torch.from_numpy(f).to(self.device).permute(2, 0, 1)[None].float() / 127.5 - 1
                for f in (a, b)
            ]
            with torch.inference_mode():
                distance = float(self.lpips(*images).item())
            rows.append(
                dict(
                    **pair.model_dump(),
                    mse=mse,
                    psnr=psnr(mse),
                    lpips=distance,
                    dino=same_position(dino[h], dino[r], real_height=HEIGHT),
                    siglip=same_position(siglip[h], siglip[r]),
                )
            )
        report = dict(
            protocol="exact_revisit",
            run_id=run_id,
            setting=setting,
            case_id=case.case_id,
            map_id=case.map_id,
            config=self.config,
            video_sha256=video_hash,
            pairs_sha256=pair_hash,
            pairs=rows,
            metrics=reduce_pairs(rows),
        )
        write_sheet(folder / (case.case_id + ".jpg"), [frames], sorted(indices))
        write_report(folder / (case.case_id + ".json"), report)
        return report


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
    if not 0 <= shard_index < shard_count:
        raise ValueError("Invalid evaluation shard")
    cases = load_cases(data)
    if case_ids is not None:
        if not set(case_ids) <= {c.case_id for c in cases}:
            raise ValueError("Unknown case IDs")
        cases = [c for c in cases if c.case_id in case_ids]
    scorer = Evaluator(dino_model, siglip_model, device)
    scored = []
    for run in runs:
        setting = load_meta(data, run).setting
        for case in cases[shard_index::shard_count]:
            scorer.score(data, run, case, output, setting=setting, resume=resume)
            scored.append([run, case.case_id])
    return dict(scored=scored)


def summarize(data, runs, results_dir, baseline=None, allow_incomplete=False):
    """Equal-case reduction with explicit shared cohorts and PSNR infinity counts."""
    import csv

    cases = load_cases(data)
    expected = {c.case_id for c in cases}
    reports, configurations = {}, []
    for run in runs:
        reports[run] = {}
        for case in cases:
            path = results_dir / "exact_revisit" / run / (case.case_id + ".json")
            if path.exists():
                row = json.loads(path.read_bytes())
                if (row["protocol"], row["case_id"], row["run_id"]) != (
                    "exact_revisit",
                    case.case_id,
                    run,
                ):
                    raise ValueError("Report identity mismatch")
                reports[run][case.case_id] = row
                configurations.append(row["config"])
        if not allow_incomplete and set(reports[run]) != expected:
            raise ValueError(f"Incomplete exact-revisit coverage: {run}")
    if configurations and any(c != configurations[0] for c in configurations):
        raise ValueError("Mixed scoring configurations")
    settings = {row["setting"] for rows in reports.values() for row in rows.values()}
    if len(settings) > 1:
        raise ValueError("Exact-revisit summary requires matched submission settings")
    shared = sorted(set.intersection(*(set(reports[r]) for r in runs)))
    metrics = ("mse", "lpips", "dino", "siglip")
    summary = dict(
        protocol="exact_revisit", cases_expected=len(cases), shared_case_ids=shared, runs={}
    )
    for run in runs:
        rows = reports[run]
        means = {
            key: float(np.mean([rows[k]["metrics"][key] for k in shared])) if shared else None
            for key in metrics
        }
        values = [rows[k]["metrics"]["psnr_from_mean_pair_mse"] for k in shared]
        infinities = sum(v["status"] == "positive_infinity" for v in values)
        means["psnr_from_mean_pair_mse"] = (
            (
                dict(value=None, status="positive_infinity")
                if infinities
                else dict(value=float(np.mean([v["value"] for v in values])), status="finite")
            )
            if values
            else None
        )
        maps = {}
        for k in shared:
            maps.setdefault(rows[k]["map_id"], []).append(rows[k]["metrics"])
        map_mean = {
            key: float(np.mean([np.mean([v[key] for v in members]) for members in maps.values()]))
            if maps
            else None
            for key in metrics
        }
        result = dict(
            coverage=len(rows),
            metrics=means,
            positive_infinity_cases=infinities,
            equal_map_metrics=map_mean,
        )
        if baseline is not None:
            deltas = {
                key: [
                    rows[k]["metrics"][key] - reports[baseline][k]["metrics"][key] for k in shared
                ]
                for key in metrics
            }
            result["paired_run_minus_baseline"] = {
                key: dict(
                    mean=float(np.mean(v)) if v else None,
                    wins=sum(d < -1e-8 if key in ("lpips", "mse") else d > 1e-8 for d in v),
                    ties=sum(abs(d) <= 1e-8 for d in v),
                    losses=sum(d > 1e-8 if key in ("lpips", "mse") else d < -1e-8 for d in v),
                )
                for key, v in deltas.items()
            }
            psnr_deltas = [
                rows[k]["metrics"]["psnr_from_mean_pair_mse"]["value"]
                - reports[baseline][k]["metrics"]["psnr_from_mean_pair_mse"]["value"]
                for k in shared
                if rows[k]["metrics"]["psnr_from_mean_pair_mse"]["status"]
                == reports[baseline][k]["metrics"]["psnr_from_mean_pair_mse"]["status"]
                == "finite"
            ]
            mse_deltas = [
                rows[k]["metrics"]["mse"] - reports[baseline][k]["metrics"]["mse"] for k in shared
            ]
            result["paired_psnr"] = dict(
                finite_pairs=len(psnr_deltas),
                nonfinite_pairs=len(shared) - len(psnr_deltas),
                mean_difference=float(np.mean(psnr_deltas))
                if psnr_deltas and len(psnr_deltas) == len(shared)
                else None,
                mean_difference_status="finite"
                if len(psnr_deltas) == len(shared)
                else "contains_infinity",
                wins=sum(d < -1e-12 for d in mse_deltas),
                ties=sum(abs(d) <= 1e-12 for d in mse_deltas),
                losses=sum(d > 1e-12 for d in mse_deltas),
                comparison="monotonic_order_of_case_mean_mse",
            )
        summary["runs"][run] = result
    write_report(results_dir / "summary.json", summary)
    pair_rows, case_rows = [], []
    for run, rows in reports.items():
        for case_id, row in rows.items():
            m = row["metrics"]
            case_rows.append(
                dict(
                    run_id=run,
                    case_id=case_id,
                    map_id=row["map_id"],
                    **{k: m[k] for k in metrics},
                    psnr=m["psnr_from_mean_pair_mse"]["value"],
                    psnr_status=m["psnr_from_mean_pair_mse"]["status"],
                )
            )
            for p in row["pairs"]:
                pair_rows.append(
                    dict(
                        run_id=run,
                        case_id=case_id,
                        **{k: v for k, v in p.items() if k != "psnr"},
                        psnr=p["psnr"]["value"],
                        psnr_status=p["psnr"]["status"],
                    )
                )
    model_rows = []
    for run, result in summary["runs"].items():
        m = result["metrics"]
        value = m["psnr_from_mean_pair_mse"]
        model_rows.append(
            dict(
                run_id=run,
                coverage=result["coverage"],
                shared_cases=len(shared),
                lpips=m["lpips"],
                dino=m["dino"],
                siglip=m["siglip"],
                psnr=value["value"] if value else None,
                psnr_status=value["status"] if value else "missing",
            )
        )
    for name, rows in (
        ("models.csv", model_rows),
        ("per-case.csv", case_rows),
        ("per-pair.csv", pair_rows),
    ):
        if rows:
            with (results_dir / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    return summary


def validate_dataset(data, *, cases=None, case_ids=None):
    """Validate the supplement's synchronized palindrome and public captions."""
    import zipfile

    import av
    from PIL import Image
    from pydantic import TypeAdapter

    from .dataset import CASE_FILES, CaptionBinding

    cases = load_cases(data) if cases is None else cases
    all_ids = {c.case_id for c in cases}
    if case_ids is not None:
        if not case_ids or not set(case_ids) <= {c.case_id for c in cases}:
            raise ValueError("Expected nonempty known case IDs")
        cases = [c for c in cases if c.case_id in case_ids]
    prompts = {
        name: json.loads((data / "prompts" / name).read_bytes())
        for name in ("rollout_captions.json", "crop_captions.json", "narrative_prompts.json")
    }
    if any(set(value) != all_ids for value in prompts.values()):
        raise ValueError("Prompt case coverage differs")
    for case in cases:
        public = data / "cases" / case.case_id
        if any(not (public / name).is_file() for name in CASE_FILES):
            raise ValueError("Missing public case artifact")
        if case.frames != 433 or case.crop_start != 0:
            raise ValueError("Expected the 433-frame constructed timeline")
        load_pairs(data, case)
        with np.load(public / "cameras.npz", allow_pickle=False) as cameras:
            source = cameras["source_frame_indices"]
            if (
                source.shape != (case.frames,)
                or not np.array_equal(source, source[::-1])
                or not np.all(np.diff(source[:217]) == 1)
            ):
                raise ValueError("Invalid source-frame palindrome")
            for key, shape in (("pose", (case.frames, 4, 4)), ("intrinsics", (case.frames, 4))):
                value = cameras[key]
                if (
                    value.shape != shape
                    or not np.isfinite(value).all()
                    or not np.array_equal(value, value[::-1])
                ):
                    raise ValueError("Invalid camera palindrome")
        captions = TypeAdapter(list[CaptionBinding]).validate_json(
            (public / "captions.json").read_bytes()
        )
        if [(c.local_start, c.local_stop, c.source_start, c.source_stop) for c in captions] != [
            (0, 158, 0, 158),
            (158, 315, 158, 315),
            (315, 433, 315, 433),
        ]:
            raise ValueError("Captions do not partition the output timeline")
        if [c.model_dump() for c in captions] != prompts["crop_captions.json"][case.case_id]:
            raise ValueError("Atomic prompt bindings differ")
        chunks = prompts["rollout_captions.json"][case.case_id]
        if [(c["chunk_index"], c["local_start"], c["local_stop"]) for c in chunks] != [
            (0, 0, 158),
            (1, 157, 315),
            (2, 314, 433),
        ]:
            raise ValueError("Rollout caption windows differ")
        for text in [
            prompts["narrative_prompts.json"][case.case_id],
            *[c.caption for c in captions],
            *[c["caption"] for c in chunks],
        ]:
            if not text.startswith("[Shot 1] ") or text.count("[Shot") != 1:
                raise ValueError("Invalid caption shot header")
        for name in ("proxy_white.mp4", "gt_rgb.mp4"):
            hashes = []
            with av.open(str(public / name)) as container:
                for i, frame in enumerate(container.decode(video=0)):
                    if (frame.width, frame.height) != (WIDTH, HEIGHT) or abs(
                        float(frame.time) - i / case.fps
                    ) > 1e-6:
                        raise ValueError("Invalid source media grid")
                    rgb = frame.to_ndarray(format="rgb24")
                    hashes.append(hashlib.sha256(rgb.tobytes()).digest())
                    if i == 0 and name == "gt_rgb.mp4":
                        with Image.open(public / "first_frame.png") as first:
                            if not np.array_equal(np.asarray(first), rgb):
                                raise ValueError("Initial image differs from source RGB")
            if len(hashes) != case.frames or hashes != hashes[::-1]:
                raise ValueError("Source RGB is not an exact palindrome")
        with zipfile.ZipFile(public / "proxy_depth.zip") as archive:
            if archive.namelist() != [f"{i:05d}.exr" for i in range(case.frames)]:
                raise ValueError("Invalid depth frame sequence")
            hashes = [hashlib.sha256(archive.read(name)).digest() for name in archive.namelist()]
            if hashes != hashes[::-1]:
                raise ValueError("Depth is not an exact palindrome")
    return cases
