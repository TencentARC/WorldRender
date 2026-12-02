"""Render a proxy camera trajectory with traced appearance memory."""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

from cyclopts import App, Group, Parameter
from cyclopts.validators import LimitedChoice

DEMO_WINDOWS = {"glassfront-promenade": 158, "service-corridors": 362, "skybridge-court": 158}
DEMO_FILES = ("proxy.mp4", "first.png", "depth.npy", "cameras.npz", "captions.json")
RELEASES_API = "https://api.github.com/repos/TencentARC/WorldRender/releases"
RELEASES_DOWNLOAD = "https://github.com/TencentARC/WorldRender/releases/download"
DEMO_TAG = "demos-v0.1"


def release_request(url, accept):
    request = Request(url, headers={"Accept": accept, "User-Agent": "WorldRender"})
    if token := os.environ.get("GITHUB_TOKEN"):
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urlopen(request, timeout=60)


def download_demo(name, root, *, allow_download=False):
    directory = root / name
    if all((directory / filename).is_file() for filename in DEMO_FILES):
        return directory
    if not allow_download:
        raise ValueError(
            f"Demo assets are missing at {directory}. Add --download-demo-assets to fetch them."
        )
    if directory.exists():
        raise ValueError(f"Incomplete demo at {directory}. Move it before downloading.")

    archive_name = f"{name}.zip"
    filenames = (archive_name, "SHA256SUMS")
    urls = {filename: f"{RELEASES_DOWNLOAD}/{DEMO_TAG}/{filename}" for filename in filenames}
    if os.environ.get("GITHUB_TOKEN"):
        with release_request(
            f"{RELEASES_API}/tags/{DEMO_TAG}", "application/vnd.github+json"
        ) as response:
            assets = {asset["name"]: asset["id"] for asset in json.load(response)["assets"]}
        for filename in filenames:
            if filename not in assets:
                raise ValueError(f"The {DEMO_TAG} release is missing {filename}")
            urls[filename] = f"{RELEASES_API}/assets/{assets[filename]}"

    with release_request(urls["SHA256SUMS"], "application/octet-stream") as response:
        manifest = response.read().decode("ascii")
    pattern = rf"^([0-9a-fA-F]{{64}})[ \t]+\*?{re.escape(archive_name)}[ \t]*\r?$"
    digests = re.findall(pattern, manifest, re.MULTILINE)
    if len(digests) != 1:
        raise ValueError(f"Expected exactly one SHA-256 entry for {archive_name} in SHA256SUMS")

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=f".{name}-") as temp:
        staging = Path(temp)
        archive_path = staging / archive_name
        with (
            release_request(urls[archive_name], "application/octet-stream") as response,
            archive_path.open("wb") as stream,
        ):
            shutil.copyfileobj(response, stream)
        with archive_path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digests[0].lower():
                raise ValueError(f"SHA-256 mismatch for {archive_name}")
        extracted = staging / "files"
        with ZipFile(archive_path) as archive:
            if sorted(archive.namelist()) != sorted(DEMO_FILES):
                raise ValueError(f"Unexpected files in {archive_name}")
            archive.extractall(extracted)
        try:
            extracted.rename(directory)
        except OSError:
            if not all((directory / filename).is_file() for filename in DEMO_FILES):
                raise
    return directory


def read_captions(path):
    captions = json.loads(path.read_bytes())
    if not isinstance(captions, list) or not captions:
        raise ValueError("Expected a nonempty list of caption intervals")
    for item in captions:
        if (
            not isinstance(item, dict)
            or type(item.get("local_start")) is not int
            or type(item.get("local_stop")) is not int
            or not isinstance(item.get("caption"), str)
            or not item["caption"].strip()
        ):
            raise ValueError("Each caption needs integer local_start/local_stop and nonempty text")
    return sorted(captions, key=lambda item: item["local_start"])


app = App(name="inference.py", help=__doc__, version_flags=())
source = Group("Input source", validator=LimitedChoice(min=1, max=1))
caption_input = Group("Caption input", validator=LimitedChoice(max=1))
Demo = Literal["glassfront-promenade", "service-corridors", "skybridge-court"]


def prepare_demo(demo: Demo, *, allow_download: bool) -> Path:
    try:
        return download_demo(
            demo, Path(__file__).resolve().parent / "demos", allow_download=allow_download
        )
    except HTTPError as error:
        raise SystemExit(
            f"Could not access demo release {DEMO_TAG} (HTTP {error.code}). "
            "Check that the release exists and GITHUB_TOKEN can read it."
        ) from None
    except (OSError, ValueError, BadZipFile) as error:
        raise SystemExit(f"Could not prepare demo: {error}") from None


@app.command(name="download-demo")
def download_demo_assets(demo: Demo, /):
    """Download and verify the assets for a showcase."""
    print(prepare_demo(demo, allow_download=True))


@app.default
def render(
    *,
    model: Path,
    task_adapter: Path,
    sampler_adapter: Path,
    output: Path,
    demo: Annotated[Demo | None, Parameter(group=source)] = None,
    download_demo_assets: Annotated[bool, Parameter(negative="")] = False,
    proxy: Annotated[Path | None, Parameter(group=source)] = None,
    first: Path | None = None,
    depth: Path | None = None,
    cameras: Path | None = None,
    prompt: Annotated[str | None, Parameter(group=caption_input)] = None,
    prompt_file: Annotated[Path | None, Parameter(group=caption_input)] = None,
    captions: Annotated[Path | None, Parameter(group=caption_input)] = None,
    window_frames: Literal[158, 362] | None = None,
    seed: int = 42,
):
    """Render a proxy camera trajectory with traced appearance memory.

    Parameters
    ----------
    model
        Local H3 component directory.
    task_adapter
        Local task LoRA file.
    sampler_adapter
        Local four-step LoRA file.
    output
        Destination MP4.
    demo
        Render a showcase.
    download_demo_assets
        Fetch missing showcase assets from GitHub before rendering.
    proxy
        24 FPS, 1344x768 RGB proxy video.
    first
        Optional opening RGB image.
    depth
        Camera-space Z in meters (.npy).
    cameras
        Camera-to-world matrices and intrinsics (.npz).
    prompt
        Scene and appearance description.
    prompt_file
        UTF-8 scene description.
    captions
        Frame-aligned caption intervals (JSON).
    window_frames
        Encoding window length. Defaults to 158 or the showcase preset.
    """
    if download_demo_assets and demo is None:
        raise SystemExit("--download-demo-assets requires --demo")
    if demo:
        if any(
            value is not None for value in (first, depth, cameras, prompt, prompt_file, captions)
        ):
            raise SystemExit("--demo supplies its own opening image, geometry and captions")
        path = prepare_demo(demo, allow_download=download_demo_assets)
        proxy, first, depth, cameras, captions = (path / name for name in DEMO_FILES)
        window_frames = window_frames or DEMO_WINDOWS[demo]
    elif prompt is None and not (prompt_file or captions):
        raise SystemExit("--proxy requires --prompt, --prompt-file or --captions")

    inputs = (proxy, first, depth, cameras, task_adapter, sampler_adapter, prompt_file, captions)
    destination = output.resolve()
    if any(path and path.resolve() == destination for path in inputs) or destination.is_relative_to(
        model.resolve()
    ):
        raise SystemExit("Choose an output path separate from the inference inputs")
    if prompt_file:
        prompt = prompt_file.read_text(encoding="utf-8").strip()
    try:
        caption_intervals = read_captions(captions) if captions else None
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not read captions: {error}") from None

    from worldrender.rollout import render_video

    render_video(
        proxy=proxy,
        depth=depth,
        cameras=cameras,
        model=model,
        task_adapter=task_adapter,
        sampler_adapter=sampler_adapter,
        output=output,
        prompt=prompt,
        first=first,
        seed=seed,
        captions=caption_intervals,
        window_frames=window_frames or 158,
    )


def main():
    app()


if __name__ == "__main__":
    main()
