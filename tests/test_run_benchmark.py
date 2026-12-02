import json
from types import SimpleNamespace

import pytest
from cyclopts import ValidationError

from scripts import run_benchmark
from worldrender.rollout import Window


def test_preflight_cli_accepts_repeated_case_flags(monkeypatch, tmp_path):
    suite = tmp_path / "cross_view"
    suite.mkdir()
    rows = [{"case_id": f"cv_{i}", "frames": i} for i in range(1, 4)]
    (suite / "benchmark.jsonl").write_text("\n".join(map(json.dumps, rows)))
    checked = []

    def prepare_windows(suite, root, row, scratch):
        assert scratch is None
        checked.append(row)
        return []

    monkeypatch.setattr(run_benchmark, "prepare_windows", prepare_windows)
    run_benchmark.app(
        [
            "preflight",
            "--data",
            str(tmp_path),
            "--suite",
            "cross_view",
            "--case",
            "cv_1",
            "--case",
            "cv_3",
        ],
        result_action="return_value",
    )
    assert checked == [rows[2], rows[0]]


def test_submit_cli_rejects_pilot_with_explicit_cases():
    with pytest.raises(ValidationError, match="Mutually exclusive"):
        run_benchmark.app(
            ["submit", "--data", ".", "--pilot", "--case", "cv_009"],
            exit_on_error=False,
            print_error=False,
        )


@pytest.mark.parametrize("cancel", [False, True])
def test_case_reports_progress_and_publishes_only_when_active(monkeypatch, tmp_path, cancel):
    video = tmp_path / "cv_001.mp4"
    row = {"case_id": "cv_001", "frames": 20}
    windows = [Window(0, 20, "prompt", [])]
    monkeypatch.setattr(run_benchmark, "prepare_windows", lambda *args: windows)
    progress, results = [], []
    cancelled = False

    def write_video(renderer, case, windows, output, lossless, seed, on_window_end):
        nonlocal cancelled
        output.write_bytes(b"encoded video")
        cancelled = cancel
        on_window_end(1)
        return row["frames"]

    monkeypatch.setattr(run_benchmark, "write_video", write_video)
    labtasker = SimpleNamespace(
        task_info=lambda: SimpleNamespace(run_id="r_attempt"),
        cancellation_requested=lambda: cancelled,
        report_progress=lambda payload, **kwargs: progress.append(payload),
        finish=results.append,
    )
    args = (labtasker, None, "cross_view", tmp_path, row, video, None, 42)
    if cancel:
        with pytest.raises(RuntimeError, match="Task cancelled"):
            run_benchmark.run_case(*args)
        assert not video.exists()
        assert not results
    else:
        run_benchmark.run_case(*args)
        assert video.is_file()
        assert progress == [{"case_id": "cv_001", "window": 1, "total_windows": 1}]
        assert len(results) == 1
        assert results[0]["memory_source_frames"] == [[]]
        assert results[0]["video"] == str(video)
    assert not list(tmp_path.glob("*.tmp.mp4"))


@pytest.mark.parametrize("shared_root", [False, True])
def test_prepare_root_creates_metadata_and_links_only_for_separate_output(tmp_path, shared_root):
    data = tmp_path / "data"
    output = data if shared_root else tmp_path / "output"
    same_pose = data / "same_pose"
    for name in ("cases", "eval", "prompts"):
        (same_pose / name).mkdir(parents=True)
    for name in ("benchmark.jsonl", "export.json"):
        (same_pose / name).touch()

    run_benchmark.prepare_root(data, output, "run-a", ("same_pose",))
    run_benchmark.prepare_root(data, output, "run-a", ("same_pose",))
    assert (output / "same_pose" / "prompts").is_symlink() is not shared_root
    submission = output / "same_pose" / "submissions" / "run-a"
    assert {path.name for path in submission.iterdir()} == {"meta.json"}
    assert json.loads((submission / "meta.json").read_bytes()) == {
        "setting": "i2v_self_rollout",
        "tiers": [0],
    }
