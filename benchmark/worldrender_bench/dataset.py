"""Public cases, private evaluation endpoints and model-independent submissions."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

WIDTH, HEIGHT, FPS = 1344, 768, 24
CASE_FILES = (
    "case.json",
    "proxy_white.mp4",
    "proxy_depth.zip",
    "cameras.npz",
    "camera_model.json",
    "captions.json",
    "gt_rgb.mp4",
    "first_frame.png",
)
EVALUATION_FILES = ("endpoints.json", "correspondences.npz", "endpoints.jpg", "correspondences.jpg")
Setting = Literal["self_rollout", "i2v_self_rollout", "gt_memory"]
Tier = Annotated[int, Field(ge=0, le=2, strict=True)]
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class CaseEntry(Record):
    case_id: Identifier
    map_id: str
    trajectory_id: Identifier
    tier: Tier
    fps: Literal[24]
    frames: int = Field(gt=0)


class BenchmarkCase(CaseEntry):
    clean_span: tuple[int, int]
    crop_start: int = Field(ge=0)
    crop_stop: int = Field(gt=0)

    @model_validator(mode="after")
    def check_crop(self):
        first, last = self.clean_span
        if not 0 <= first <= self.crop_start < self.crop_stop <= last + 1:
            raise ValueError("Crop must lie within one inclusive clean span")
        if self.crop_stop - self.crop_start != self.frames:
            raise ValueError("Crop bounds differ from the declared frame count")
        return self


class SearchConfig(Record):
    delta_s: float = Field(gt=0)
    endpoint_stride_frames: int = Field(ge=1)
    min_support: int = Field(ge=1)
    depth_atol_m: float = Field(ge=0)
    depth_rtol: float = Field(ge=0)


class Endpoints(Record):
    history_frame: int = Field(ge=0)
    revisit_frame: int = Field(ge=0)
    history_local_frame: int = Field(ge=0)
    revisit_local_frame: int = Field(ge=0)
    search: SearchConfig
    target_samples: int = Field(gt=0)
    support_count: int = Field(gt=0)
    patch_pair_count: int = Field(gt=0)

    def check_case(self, case):
        h, r = self.history_frame, self.revisit_frame
        if not case.crop_start < h < r < case.crop_stop - 1:
            raise ValueError("Evaluation endpoints must be interior to the crop")
        if (h - case.crop_start, r - case.crop_start) != (
            self.history_local_frame,
            self.revisit_local_frame,
        ):
            raise ValueError("Private local endpoints differ from the source timeline")
        absence = (r - h) / case.fps - 2 * self.search.delta_s
        tier = 0 if absence < 15 else 1 if absence < 30 else 2
        if absence < 7 or tier != case.tier:
            raise ValueError("Endpoint absence differs from the case duration tier")
        if any((f - case.clean_span[0]) % self.search.endpoint_stride_frames for f in (h, r)):
            raise ValueError("Endpoints differ from the clean-span-anchored search grid")
        if not self.search.min_support <= self.support_count <= self.target_samples:
            raise ValueError("Invalid strict support count")
        if self.patch_pair_count > self.support_count:
            raise ValueError("Patch pairs exceed strict geometric samples")
        return self


class CaptionBinding(Record):
    segment_id: str
    source_start: int = Field(ge=0)
    source_stop: int = Field(gt=0)
    local_start: int = Field(ge=0)
    local_stop: int = Field(gt=0)
    caption: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_interval(self):
        if self.source_stop <= self.source_start or self.local_stop <= self.local_start:
            raise ValueError("Caption validity must be a nonempty half-open interval")
        return self


class SubmissionMeta(Record):
    setting: Setting
    tiers: list[Tier] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def check_tiers(self):
        if self.tiers != sorted(set(self.tiers)):
            raise ValueError("Tiers must be a nonempty ordered subset of [0, 1, 2]")
        return self


def load_cases(data: Path) -> list[BenchmarkCase]:
    entries = [
        CaseEntry.model_validate_json(line)
        for line in (data / "benchmark.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not entries or len({e.case_id for e in entries}) != len(entries):
        raise ValueError("Expected a nonempty benchmark with unique case IDs")
    cases = []
    for entry in entries:
        path = data / "cases" / entry.case_id / "case.json"
        case = BenchmarkCase.model_validate_json(path.read_bytes())
        if case.model_dump(include=set(CaseEntry.model_fields)) != entry.model_dump():
            raise ValueError(f"Case metadata differs from the benchmark index: {path}")
        cases.append(case)
    if len({(c.map_id, c.trajectory_id) for c in cases}) != len(cases):
        raise ValueError("Each trajectory supplies exactly one question")
    return sorted(cases, key=lambda case: case.case_id)


def load_endpoints(data, case):
    path = Path(data) / "eval" / case.case_id / "endpoints.json"
    return Endpoints.model_validate_json(path.read_bytes()).check_case(case)


def load_meta(data, run_id):
    run_id = TypeAdapter(Identifier).validate_python(run_id)
    if run_id == "oracle":
        return SubmissionMeta(setting="gt_memory", tiers=[0, 1, 2])
    return SubmissionMeta.model_validate_json(
        (Path(data) / "submissions" / run_id / "meta.json").read_bytes()
    )


def submission_video(data, run_id, case_id):
    return Path(data) / "submissions" / run_id / f"{case_id}.mp4"


def select_cases(cases, meta, shard_index=0, shard_count=1, case_ids=None):
    if not 0 <= shard_index < shard_count:
        raise ValueError("Shard index must be in [0, shard_count)")
    if case_ids is not None and set(case_ids) - {case.case_id for case in cases}:
        raise ValueError("Unknown case IDs")
    eligible = [
        c for c in cases if c.tier in meta.tiers and (case_ids is None or c.case_id in case_ids)
    ]
    return eligible[shard_index::shard_count]


class ExportReceipt(Record):
    selection_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    pool_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    search: SearchConfig
    case_count: int = Field(gt=0)
    first_frame_excluded: bool


def validate_dataset(data, *, case_ids=None):
    """Validate a portable export, optionally restricting expensive checks to named cases."""
    import json
    import re
    import zipfile
    from pathlib import PurePosixPath, PureWindowsPath

    import numpy as np
    from PIL import Image

    from .feature_metrics import load_correspondences
    from .media import read_video

    cases = load_cases(data)
    receipt_data = json.loads((data / "export.json").read_bytes())
    if "protocol" in receipt_data:
        if receipt_data["protocol"] != "exact_revisit" or receipt_data["case_count"] != len(cases):
            raise ValueError("Unknown benchmark protocol")
        from .exact_revisit import validate_dataset as validate_exact

        return validate_exact(data, cases=cases, case_ids=case_ids)
    receipt = ExportReceipt.model_validate(receipt_data)
    if receipt.case_count != len(cases):
        raise ValueError("Export receipt differs from the case index")

    if case_ids is not None:
        unknown = set(case_ids) - {case.case_id for case in cases}
        if unknown or not case_ids:
            raise ValueError("Expected nonempty known case IDs for dataset validation")
        cases = [case for case in cases if case.case_id in case_ids]

    absolute_path = re.compile(r"(?:^|\s)(?:/[^\s/]+|[A-Za-z]:[\\/]|\\\\)")

    def check_strings(value):
        if isinstance(value, str):
            if (
                PurePosixPath(value).is_absolute()
                or PureWindowsPath(value).is_absolute()
                or absolute_path.search(value)
            ):
                raise ValueError("Dataset JSON contains an absolute filesystem path")
        elif isinstance(value, dict):
            for item in value.values():
                check_strings(item)
        elif isinstance(value, list):
            for item in value:
                check_strings(item)

    for case in cases:
        public, private = data / "cases" / case.case_id, data / "eval" / case.case_id
        for directory, names in ((public, CASE_FILES), (private, EVALUATION_FILES)):
            for name in names:
                if not (directory / name).is_file():
                    raise ValueError(f"Missing dataset artifact: {directory / name}")
        endpoint = load_endpoints(data, case)
        if endpoint.search != receipt.search:
            raise ValueError("Case search parameters differ from the export receipt")
        load_correspondences(private / "correspondences.npz", endpoint)
        for name in ("proxy_white.mp4", "gt_rgb.mp4"):
            frames, spec = read_video(
                public / name, {0} if name == "gt_rgb.mp4" else set(), case.frames, expected_fps=FPS
            )
            if (spec["width"], spec["height"]) != (WIDTH, HEIGHT):
                raise ValueError(f"Invalid input canvas: {public / name}")
        with Image.open(public / "first_frame.png") as first:
            if first.format != "PNG" or first.mode != "RGB" or first.size != (WIDTH, HEIGHT):
                raise ValueError(f"Invalid I2V first frame: {public}")
            first.load()
            if not np.array_equal(np.asarray(first), frames[0]):
                raise ValueError(f"I2V first frame differs from GT crop frame zero: {public}")
        with zipfile.ZipFile(public / "proxy_depth.zip") as archive:
            if sorted(archive.namelist()) != [f"{index:05d}.exr" for index in range(case.frames)]:
                raise ValueError("Proxy depth must contain exactly the renumbered crop")
            if archive.testzip() is not None:
                raise ValueError("Corrupt proxy depth archive")
        with np.load(public / "cameras.npz", allow_pickle=False) as camera:
            if not np.array_equal(
                camera["source_frame_indices"], np.arange(case.crop_start, case.crop_stop)
            ):
                raise ValueError("Camera source indices differ from the crop")
            for name, shape in (("pose", (case.frames, 4, 4)), ("intrinsics", (case.frames, 4))):
                if camera[name].shape != shape or not np.isfinite(camera[name]).all():
                    raise ValueError(f"Invalid camera array: {name}")
        captions = TypeAdapter(list[CaptionBinding]).validate_json(
            (public / "captions.json").read_bytes()
        )
        cursor = 0
        for caption in captions:
            if (caption.local_start, caption.local_stop) != (
                max(case.crop_start, caption.source_start) - case.crop_start,
                min(case.crop_stop, caption.source_stop) - case.crop_start,
            ) or caption.local_start != cursor:
                raise ValueError("Captions must cover the crop in atomic, ordered intervals")
            cursor = caption.local_stop
        if cursor != case.frames:
            raise ValueError("Captions do not cover the entire crop")
        for directory, names in ((public, CASE_FILES), (private, EVALUATION_FILES)):
            for name in names:
                if name.endswith(".json"):
                    check_strings(json.loads((directory / name).read_bytes()))
    return cases


def evaluation_protocol(data):
    """Read the explicit supplement protocol or validate the current cross-view receipt."""
    import json

    receipt = json.loads((data / "export.json").read_bytes())
    if "protocol" not in receipt:
        ExportReceipt.model_validate(receipt)
        return "cross_view"
    if receipt["protocol"] != "exact_revisit":
        raise ValueError("Unknown benchmark protocol")
    return "exact_revisit"
