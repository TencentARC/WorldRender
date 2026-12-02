import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import av
import numpy as np
import pytest
from cyclopts import ValidationError

import inference
from worldrender import rollout


@pytest.mark.parametrize(
    ("window_frames", "total", "ranges"),
    [(158, 315, [(0, 158), (157, 315)]), (362, 480, [(0, 360), (359, 480)])],
)
def test_trace_windows_joins_interval_captions_and_traces_each_window(
    monkeypatch, window_frames, total, ranges
):
    calls = []
    geometry = (object(), object(), object())

    def trace(depth, pose, intrinsics, start, stop):
        assert (depth, pose, intrinsics) == geometry
        calls.append((start, stop))
        return {0: [(0, 1)]} if start else {}

    monkeypatch.setattr(rollout, "trace_memory", trace)
    split = ranges[0][1]
    captions = [
        {"local_start": 0, "local_stop": split, "caption": "[Shot 1] An open courtyard."},
        {"local_start": split, "local_stop": total, "caption": "A narrow passage."},
    ]
    windows = rollout.trace_windows(
        total, geometry, None, True, captions=captions, window_frames=window_frames
    )
    assert calls == ranges
    assert [window.memory_source_frames for window in windows] == [[], [0]]
    assert "An open courtyard." in windows[0].prompt
    assert "An open courtyard." not in windows[1].prompt
    assert "A narrow passage." in windows[1].prompt
    assert "<Picture 1>" in windows[1].prompt


@pytest.mark.parametrize(
    ("private", "checksum"), [(False, "valid"), (True, "valid"), (False, "bad"), (False, "missing")]
)
def test_demo_opt_in_uses_release_zip(monkeypatch, tmp_path, private, checksum):
    name = "glassfront-promenade"
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for filename in inference.DEMO_FILES:
            archive.writestr(filename, filename)
    binary = buffer.getvalue()
    digest = hashlib.sha256(binary).hexdigest() if checksum == "valid" else "0" * 64
    archive_name = f"{name}.zip"
    manifest_name = archive_name if checksum != "missing" else "another-demo.zip"
    manifest = f"{digest} *{manifest_name}\r\n".encode()
    if private:
        monkeypatch.setenv("GITHUB_TOKEN", "test-access-token")
        payloads = {
            f"{inference.RELEASES_API}/tags/{inference.DEMO_TAG}": json.dumps(
                {"assets": [{"name": archive_name, "id": 1}, {"name": "SHA256SUMS", "id": 2}]}
            ).encode(),
            f"{inference.RELEASES_API}/assets/2": manifest,
            f"{inference.RELEASES_API}/assets/1": binary,
        }
    else:
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        base = f"{inference.RELEASES_DOWNLOAD}/{inference.DEMO_TAG}"
        payloads = {f"{base}/SHA256SUMS": manifest, f"{base}/{archive_name}": binary}
    calls = []

    def fetch(url, accept):
        calls.append(url)
        return io.BytesIO(payloads[url])

    monkeypatch.setattr(inference, "release_request", fetch)
    with pytest.raises(ValueError, match="Add --download-demo-assets"):
        inference.download_demo(name, tmp_path)
    assert not calls

    if checksum == "valid":
        directory = inference.download_demo(name, tmp_path, allow_download=True)
        assert {entry.name for entry in directory.iterdir()} == set(inference.DEMO_FILES)
        assert inference.download_demo(name, tmp_path) == directory
        assert calls == list(payloads)
    else:
        message = "SHA-256 mismatch" if checksum == "bad" else "Expected exactly one SHA-256 entry"
        with pytest.raises(ValueError, match=message):
            inference.download_demo(name, tmp_path, allow_download=True)
        assert not (tmp_path / name).exists()
        if checksum == "missing":
            assert calls == [f"{base}/SHA256SUMS"]


def test_download_demo_command_needs_no_model(monkeypatch, tmp_path, capsys):
    def download(name, root, *, allow_download):
        assert name == "service-corridors"
        assert allow_download
        return tmp_path

    monkeypatch.setattr(inference, "download_demo", download)
    inference.app(["download-demo", "service-corridors"], result_action="return_value")
    assert capsys.readouterr().out.strip() == str(tmp_path)


@pytest.mark.parametrize("opt_in", [False, True])
def test_inference_cli_renders_demo_with_its_window_preset(monkeypatch, tmp_path, opt_in):
    captions = [{"local_start": 0, "local_stop": 480, "caption": "A corridor."}]
    (tmp_path / "captions.json").write_text(json.dumps(captions))
    rendered = {}

    def get_demo(name, root, *, allow_download):
        assert allow_download is opt_in
        return tmp_path

    monkeypatch.setattr(inference, "download_demo", get_demo)
    monkeypatch.setattr(rollout, "render_video", lambda **options: rendered.update(options))
    argv = [
        "--demo",
        "service-corridors",
        "--model",
        "models/h3",
        "--task-adapter",
        "task.safetensors",
        "--sampler-adapter",
        "sampler.safetensors",
        "--output",
        "out.mp4",
    ]
    if opt_in:
        argv.append("--download-demo-assets")
    inference.app(argv, result_action="return_value")
    assert rendered["model"] == Path("models/h3")
    assert rendered["proxy"] == tmp_path / "proxy.mp4"
    assert rendered["captions"] == captions
    assert rendered["seed"] == 42
    assert rendered["window_frames"] == 362
    with pytest.raises(ValidationError, match=r"Input source.*--demo, --proxy"):
        inference.app([*argv, "--proxy", "proxy.mp4"], exit_on_error=False, print_error=False)


def test_window_captions_match_exact_bounds():
    windows = rollout.trace_windows(
        315,
        None,
        None,
        True,
        window_captions={(0, 158): "An open courtyard.", (157, 315): "A narrow passage."},
    )
    assert "An open courtyard." in windows[0].prompt
    assert "A narrow passage." not in windows[0].prompt
    assert "A narrow passage." in windows[1].prompt
    assert "An open courtyard." not in windows[1].prompt


def test_rollout_callback_can_stop_before_next_window():
    frames = np.zeros((3, 1, 1, 3), dtype=np.uint8)
    windows = [rollout.Window(0, 2, "courtyard", []), rollout.Window(1, 3, "passage", [])]
    calls = []

    class Renderer:
        def render_window(self, proxy, prompt, first, pictures, seed):
            calls.append(prompt)
            return proxy

    def on_window_end(window):
        assert window == 1
        raise RuntimeError("Task cancelled")

    with pytest.raises(RuntimeError, match="Task cancelled"):
        list(rollout.rollout(Renderer(), frames, windows, 2, None, 42, on_window_end=on_window_end))
    assert calls == ["courtyard"]


def test_shared_encoder_preserves_lossless_rgb(tmp_path):
    output = tmp_path / "same-pose.mp4"
    first = np.broadcast_to(np.array([21, 87, 143], dtype=np.uint8), (768, 1344, 3))
    second = np.broadcast_to(np.array([92, 24, 201], dtype=np.uint8), (768, 1344, 3))
    assert rollout.write_mp4(output, iter((first, second)), lossless=True) == 2
    with av.open(str(output)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    assert len(frames) == 2
    np.testing.assert_array_equal(frames[0], first)
    np.testing.assert_array_equal(frames[1], second)


@pytest.mark.parametrize("pose_key", ["c2w", "pose"])
def test_load_geometry_accepts_both_pose_keys(tmp_path, pose_key):
    depth_path = tmp_path / "depth.npy"
    cameras_path = tmp_path / "cameras.npz"
    expected_pose = np.eye(4)[None]
    expected_intrinsics = np.array([[1000, 1000, 672, 384]])
    np.save(depth_path, np.ones((1, 768, 1344), dtype=np.float32))
    np.savez(cameras_path, **{pose_key: expected_pose}, intrinsics=expected_intrinsics)

    depth, pose, intrinsics = rollout.load_geometry(depth_path, cameras_path)

    assert depth.shape == (1, 768, 1344)
    np.testing.assert_array_equal(pose, expected_pose)
    np.testing.assert_array_equal(intrinsics, expected_intrinsics)
