"""Generate WorldRender submissions with Labtasker or preflight benchmark inputs."""

import json
import re
import socket
import tempfile
import time
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal
from zipfile import ZipFile

import av
import numpy as np
from cyclopts import App, Group, Parameter
from cyclopts.validators import LimitedChoice
from PIL import Image

from worldrender.rollout import rollout, trace_windows, write_mp4
from worldrender_bench.depth_exr import depth_z

WIDTH, HEIGHT, FPS = 1344, 768, 24
WINDOW = 158
SUITES = ("cross_view", "same_pose")


def load_rows(data, requested_cases=None, suite="all"):
    suites = SUITES if suite == "all" else (suite,)
    rows = []
    for name in suites:
        index = (data / name / "benchmark.jsonl").read_text(encoding="utf-8")
        rows.extend((name, json.loads(line)) for line in index.splitlines() if line.strip())
    if requested_cases:
        requested = set(requested_cases)
        missing = requested - {row["case_id"] for _, row in rows}
        if missing:
            raise SystemExit(f"Unknown case IDs for {suite}: {', '.join(sorted(missing))}")
        rows = [(name, row) for name, row in rows if row["case_id"] in requested]
    return sorted(rows, key=lambda item: (-item[1]["frames"], item[1]["case_id"]))


def prepare_windows(suite, root, row, scratch):
    case_id, frames = row["case_id"], row["frames"]
    case = root / "cases" / case_id
    camera = json.loads((case / "camera_model.json").read_bytes())
    if (
        camera["resolution"] != [WIDTH, HEIGHT]
        or camera["pose_units"] != "meter"
        or not camera["camera_axes"].startswith("OpenCV")
        or "c2w" not in camera["matrix_convention"]
    ):
        raise ValueError("Unexpected camera axes, units, or canvas")
    with np.load(case / "cameras.npz", allow_pickle=False) as archive:
        pose, intrinsics = archive["pose"], archive["intrinsics"]
    if pose.shape != (frames, 4, 4) or intrinsics.shape != (frames, 4):
        raise ValueError("Camera records differ from the case timeline")
    if suite == "same_pose":
        prompts = json.loads((root / "prompts" / "rollout_captions.json").read_bytes())[case_id]
        options = {
            "window_captions": {(p["local_start"], p["local_stop"]): p["caption"] for p in prompts}
        }
    else:
        options = {"captions": json.loads((case / "captions.json").read_bytes())}

    with (
        tempfile.TemporaryDirectory(dir=scratch) as directory,
        ZipFile(case / "proxy_depth.zip") as archive,
    ):
        if len(archive.namelist()) != frames:
            raise ValueError("Depth archive differs from the case timeline")
        depth = np.lib.format.open_memmap(
            Path(directory) / "depth.npy",
            mode="w+",
            dtype=np.float32,
            shape=(frames, HEIGHT, WIDTH),
        )
        for frame in range(frames):
            depth[frame] = depth_z(archive.read(f"{frame:05d}.exr"))
        return trace_windows(frames, (depth, pose, intrinsics), None, True, **options)


def write_video(renderer, case, windows, output, lossless, seed, on_window_end):
    with Image.open(case / "first_frame.png") as image:
        first = np.array(image.convert("RGB"))
    with av.open(str(case / "proxy_white.mp4")) as source:
        proxy = source.streams.video[0]
        if (proxy.width, proxy.height, proxy.average_rate) != (WIDTH, HEIGHT, FPS):
            raise ValueError("Proxy differs from the declared canvas or frame rate")
        inputs = (frame.to_ndarray(format="rgb24") for frame in source.decode(proxy))
        generated = rollout(
            renderer, inputs, windows, WINDOW, first, seed, on_window_end=on_window_end
        )
        return write_mp4(output, generated, lossless=lossless)


def prepare_root(data, output, run, suites):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run):
        raise ValueError(f"Invalid run ID: {run!r}")
    same_root = data.resolve() == output.resolve()
    for suite in suites:
        local = output / suite
        submission = local / "submissions" / run
        submission.mkdir(parents=True, exist_ok=True)
        if not same_root:
            children = ("benchmark.jsonl", "export.json", "cases", "eval")
            for child in children + (("prompts",) if suite == "same_pose" else ()):
                target, link = (data / suite / child).resolve(strict=True), local / child
                try:
                    link.symlink_to(target)
                except FileExistsError:
                    if not link.samefile(target):
                        raise ValueError(
                            f"{link} already points to different benchmark data"
                        ) from None

        path = submission / "meta.json"
        meta = {"setting": "i2v_self_rollout", "tiers": [0, 1, 2] if suite == "cross_view" else [0]}
        if path.exists():
            if json.loads(path.read_bytes()) != meta:
                raise ValueError(f"{path} has incompatible submission metadata")
            continue
        with tempfile.NamedTemporaryFile(
            dir=local, mode="w", encoding="utf-8", delete_on_close=False
        ) as pending:
            json.dump(meta, pending)
            pending.close()
            Path(pending.name).replace(path)


def run_case(labtasker, renderer, suite, root, row, video, scratch, seed):
    started = time.monotonic()
    case_id, frames = row["case_id"], row["frames"]

    def check_cancelled():
        if labtasker.cancellation_requested():
            raise RuntimeError("Task cancelled")

    def report(window):
        check_cancelled()
        labtasker.report_progress(
            {"case_id": case_id, "window": window, "total_windows": len(windows)},
            skip_if_no_labtasker=True,
        )

    check_cancelled()
    windows = prepare_windows(suite, root, row, scratch)
    if video.is_file():
        print(f"Already generated {case_id}", flush=True)
    else:
        # Give each claim its own pending file, including a retry after lease expiry.
        pending = video.with_suffix(f".{labtasker.task_info().run_id}.tmp.mp4")
        try:
            check_cancelled()
            count = write_video(
                renderer,
                root / "cases" / case_id,
                windows,
                pending,
                suite == "same_pose",
                seed,
                report,
            )
            if count != frames:
                raise ValueError(f"Generated {count}, expected {frames} frames")
            check_cancelled()
            pending.replace(video)
        finally:
            pending.unlink(missing_ok=True)

    labtasker.finish(
        {
            "suite": suite,
            "case_id": case_id,
            "frames": frames,
            "seed": seed,
            "memory_source_frames": [window.memory_source_frames for window in windows],
            "seconds": round(time.monotonic() - started, 2),
            "video": str(video.resolve()),
        }
    )


def require_labtasker():
    try:
        import labtasker
    except ModuleNotFoundError as error:
        if error.name != "labtasker":
            raise
        raise SystemExit(
            "Install the runner extra with uv sync --frozen --extra inference --extra runner"
        ) from None
    return labtasker


app = App(name="run_benchmark.py", help=__doc__, version_flags=())
selection = Group("Case selection", validator=LimitedChoice(max=1))
Suite = Literal["cross_view", "same_pose", "all"]
CaseFilter = Annotated[list[str] | None, Parameter(consume_multiple=False, negative="")]


@app.command
def submit(
    *,
    data: Path,
    suite: Suite = "all",
    pilot: Annotated[bool, Parameter(group=selection, negative="")] = False,
    case: Annotated[CaseFilter, Parameter(group=selection)] = None,
    route: str = "worldrender-bench",
    run: str = "worldrender-release",
    queue: str | None = None,
):
    """Queue cases by video length. Use --pilot for cv_009 and sp_001 or repeat --case."""
    rows = load_rows(data, ("cv_009", "sp_001") if pilot else case, suite)
    labtasker = require_labtasker()
    with labtasker.Client(queue=queue) as client:
        for name, row in rows:
            case_id = row["case_id"]
            identity = json.dumps([run, name, case_id]).encode()
            task = client.submit_task(
                {"suite": name, "case_id": case_id},
                task_id=f"t_{sha256(identity).hexdigest()[:12]}",
                name=case_id,
                routes=[route],
                priority=row["frames"],
                metadata={"suite": name, "run": run},
            )
            print(f"{case_id}: {task.id}")


@app.command
def worker(
    *,
    data: Path,
    output: Path,
    model: Path,
    task_adapter: Path,
    sampler_adapter: Path,
    scratch: Path | None = None,
    suite: Suite = "all",
    run: str = "worldrender-release",
    device: str = "cuda:0",
    seed: int = 42,
    idle_timeout: float = 300.0,
    route: str = "worldrender-bench",
    queue: str | None = None,
):
    """Generate cases with one resident model. Scratch defaults to the system temp directory."""
    labtasker = require_labtasker()
    from worldrender.renderer import WorldRenderer

    rows = load_rows(data, suite=suite)
    cases = {(name, row["case_id"]): row for name, row in rows}
    prepare_root(data, output, run, tuple(dict.fromkeys(name for name, _ in rows)))
    if scratch:
        scratch.mkdir(parents=True, exist_ok=True)

    @labtasker.loop(
        route=route,
        queue=queue,
        idle_timeout=idle_timeout,
        metadata={"host": socket.gethostname(), "device": device},
    )
    def generate(renderer, suite: str = labtasker.TaskArg(), case_id: str = labtasker.TaskArg()):
        if (suite, case_id) not in cases:
            raise labtasker.TaskError(f"Unknown case {suite}/{case_id}")
        task_run = labtasker.task_info().metadata.get("run", run)
        if task_run != run:
            raise labtasker.TaskError(f"Task targets run {task_run!r}, worker targets {run!r}")
        video = output / suite / "submissions" / run / f"{case_id}.mp4"
        run_case(
            labtasker, renderer, suite, data / suite, cases[suite, case_id], video, scratch, seed
        )

    print(f"Loading WorldRenderer on {device}", flush=True)
    generate(
        WorldRenderer(model, task_adapter, sampler_adapter, device=device, window_frames=WINDOW)
    )


@app.command
def preflight(
    *,
    data: Path,
    scratch: Path | None = None,
    suite: Suite = "all",
    case: CaseFilter = None,
):
    """Check depth, captions and memory on CPU. Repeat --case to select cases."""
    if scratch:
        scratch.mkdir(parents=True, exist_ok=True)
    for name, row in load_rows(data, case, suite):
        windows = prepare_windows(name, data / name, row, scratch)
        print(f"{row['case_id']}: {[window.memory_source_frames for window in windows]}")


if __name__ == "__main__":
    app()
