"""Protect strict metadata and exact decoded submission length."""

import json

import pytest
from pydantic import ValidationError

from worldrender_bench.dataset import SubmissionMeta
from worldrender_bench.media import InvalidFrameCount, validate


@pytest.mark.parametrize("tiers", [[], [1, 0], [0, 0], [3], [True]])
def test_submission_tiers_are_ordered_and_unique(tiers):
    with pytest.raises(ValidationError):
        SubmissionMeta(setting="self_rollout", tiers=tiers)


def test_meta_rejects_extra_fields():
    with pytest.raises(ValidationError):
        SubmissionMeta.model_validate_json(
            '{"setting":"self_rollout","tiers":[0],"model":"hidden"}'
        )


@pytest.mark.parametrize("delta", [-1, 1])
def test_frame_count_mismatch_fails_validation_and_evaluation(
    dataset_factory, write_submission, tmp_path, delta
):
    from conftest import write_video
    from worldrender_bench.feature_metrics import evaluate

    data, cases = dataset_factory((0,))
    output = write_submission(data, "arbitrary-run", cases, tiers=(0,))
    path = output / "case0.mp4"
    path.unlink()
    write_video(path, cases[0].frames + delta)
    with pytest.raises(InvalidFrameCount):
        validate(data, ["arbitrary-run"])
    evaluate(data, ["arbitrary-run"], tmp_path / "results", "synthetic", "synthetic", "cpu")
    report = json.loads(
        (tmp_path / "results" / "arbitrary-run" / "cases" / "case0.json").read_bytes()
    )
    assert report["status"] == "invalid_frame_count"


def test_dataset_input_rate_is_separate_from_submission_requirements(tmp_path):
    from conftest import write_video
    from worldrender_bench.media import IncompleteVideo, read_video

    path = tmp_path / "non24.mp4"
    write_video(path, 20, fps=12)
    assert read_video(path, set(), 20)[1]["frames"] == 20
    with pytest.raises(IncompleteVideo, match="24 FPS grid"):
        read_video(path, set(), 20, expected_fps=24)


@pytest.mark.parametrize(
    ("run", "tiers", "error"),
    [
        ("oracle", (0,), "only supported for Cross-View"),
        ("model", (1,), r"tiers: \[0\]"),
    ],
)
def test_same_pose_rejects_unsupported_run_metadata(dataset_factory, run, tiers, error):
    data, _ = dataset_factory((0,))
    (data / "export.json").write_text('{"protocol":"exact_revisit"}')
    folder = data / "submissions" / run
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"setting": "i2v_self_rollout", "tiers": tiers}))
    with pytest.raises(ValueError, match=error):
        validate(data, [run])


@pytest.mark.parametrize(("fps", "error"), [(12, "24 FPS grid"), (24, "requires 1344x768")])
def test_same_pose_rejects_incompatible_video_but_cross_view_accepts_it(
    dataset_factory, write_submission, fps, error
):
    from conftest import write_video
    from worldrender_bench.media import IncompleteVideo

    data, cases = dataset_factory((0,))
    folder = write_submission(data, "model", cases, tiers=(0,))
    path = folder / "case0.mp4"
    path.unlink()
    write_video(path, cases[0].frames, fps=fps)

    receipt = {
        "selection_sha256": "a" * 64,
        "search": {
            "delta_s": 2.0,
            "endpoint_stride_frames": 24,
            "min_support": 64,
            "depth_atol_m": 0.15,
            "depth_rtol": 0.03,
        },
        "case_count": 1,
        "first_frame_excluded": True,
    }
    (data / "export.json").write_text(json.dumps(receipt))
    assert validate(data, ["model"])["model"]["cases"]["case0"]["width"] == 32

    (data / "export.json").write_text('{"protocol":"exact_revisit"}')
    with pytest.raises(IncompleteVideo, match=error):
        validate(data, ["model"])
