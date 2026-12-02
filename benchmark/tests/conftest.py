"""Small public cases and private endpoint geometry on the source frame grid."""

import json
from pathlib import Path

import av
import numpy as np
import pytest

from worldrender_bench.dataset import BenchmarkCase, CaseEntry, Endpoints


def write_video(path, frames, fps=24):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as video:
        stream = video.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        stream.options = {"preset": "ultrafast"}
        for index in range(frames):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), index % 180, dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)


@pytest.fixture
def endpoint_case():
    return BenchmarkCase(
        case_id="t1",
        map_id="map",
        trajectory_id="t1",
        tier=0,
        fps=24,
        frames=277,
        clean_span=(0, 400),
        crop_start=18,
        crop_stop=295,
    )


@pytest.fixture
def endpoints():
    return Endpoints(
        history_frame=24,
        revisit_frame=288,
        history_local_frame=6,
        revisit_local_frame=270,
        search=dict(
            delta_s=2.0,
            endpoint_stride_frames=24,
            min_support=1,
            depth_atol_m=0.15,
            depth_rtol=0.03,
        ),
        target_samples=4,
        support_count=2,
        patch_pair_count=2,
    )


@pytest.fixture
def dataset_factory(tmp_path, endpoint_case, endpoints):
    def write(tiers=(0, 1, 2)):
        data = tmp_path / "data"
        entries = []
        cases = []
        for tier in tiers:
            r = (288, 600, 960)[tier]
            case = BenchmarkCase.model_validate(
                endpoint_case.model_dump()
                | {
                    "case_id": f"case{tier}",
                    "trajectory_id": f"t{tier}",
                    "tier": tier,
                    "frames": r + 7 - 18,
                    "crop_stop": r + 7,
                    "clean_span": (0, r + 20),
                }
            )
            private = Endpoints.model_validate(
                endpoints.model_dump() | {"revisit_frame": r, "revisit_local_frame": r - 18}
            )
            public, evaluation = data / "cases" / case.case_id, data / "eval" / case.case_id
            public.mkdir(parents=True)
            evaluation.mkdir(parents=True)
            (public / "case.json").write_text(case.model_dump_json())
            (evaluation / "endpoints.json").write_text(private.model_dump_json())
            np.savez(
                evaluation / "correspondences.npz",
                patch_pairs=np.array([[0, 0, 1, 0], [2, 0, 3, 0]]),
                history_xy=np.array([[0.5, 0.5], [28.5, 0.5]]),
                revisit_xy=np.array([[14.5, 0.5], [42.5, 0.5]]),
                sample_indices=np.array([0, 2]),
                target_samples=np.asarray(4),
            )
            write_video(public / "proxy_white.mp4", case.frames)
            import shutil

            shutil.copyfile(public / "proxy_white.mp4", public / "gt_rgb.mp4")
            entries.append(CaseEntry(**case.model_dump(include=set(CaseEntry.model_fields))))
            cases.append(case)
        (data / "benchmark.jsonl").write_text("".join(e.model_dump_json() + "\n" for e in entries))
        return data, cases

    return write


@pytest.fixture
def feature_inference(monkeypatch):
    from worldrender_bench import feature_metrics

    class Features:
        grid = 4

        def __init__(self, *args):
            pass

        def __call__(self, frame):
            assert frame.shape[:2] == (768, 1344)
            return np.ones((55, 96, 1), dtype=np.float32)

    class Lpips:
        def __init__(self, *args):
            pass

        def __call__(self, *args):
            return 0.0

    monkeypatch.setattr(feature_metrics, "DinoFeatures", Features)
    monkeypatch.setattr(feature_metrics, "SiglipFeatures", Features)
    monkeypatch.setattr(feature_metrics, "SpatialLpips", Lpips)


@pytest.fixture
def write_submission():
    def write(data, run, cases, tiers=(0, 1, 2), setting="self_rollout"):
        import shutil

        output = Path(data) / "submissions" / run
        output.mkdir(parents=True)
        (output / "meta.json").write_text(json.dumps({"setting": setting, "tiers": list(tiers)}))
        for case in cases:
            if case.tier in tiers:
                shutil.copyfile(
                    data / "cases" / case.case_id / "proxy_white.mp4",
                    output / f"{case.case_id}.mp4",
                )
        return output

    return write
