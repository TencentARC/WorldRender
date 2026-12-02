"""Protect fixed-pair bidirectional scoring and equal-question aggregation."""

import numpy as np
import pytest

from worldrender_bench.feature_metrics import (
    MissingSupport,
    bidirectional_dino,
    load_correspondences,
    summarize,
)


def test_both_directions_use_same_pairs_without_target_maximum():
    history = np.array([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]])
    revisit = np.array([[[0.0, -1.0], [1.0, 0.0], [0.0, -1.0], [0.0, -1.0]]])
    pairs = np.array([[0, 0, 0, 0], [3, 0, 0, 0]])
    result = bidirectional_dino(history, revisit, pairs)
    assert result == pytest.approx(
        {"dino_forward": 1, "dino_backward": 0.5, "dino_bidirectional": 0.75}
    )
    reverse = bidirectional_dino(revisit, history, pairs[:, [2, 3, 0, 1]])
    assert reverse["dino_forward"] == result["dino_backward"]
    assert reverse["dino_bidirectional"] == result["dino_bidirectional"]


def test_geometry_export_is_complete_and_fixed(tmp_path, endpoints):
    path = tmp_path / "correspondences.npz"
    arrays = dict(
        patch_pairs=np.array([[0, 0, 1, 0], [2, 0, 3, 0]]),
        history_xy=np.array([[0.5, 0.5], [28.5, 0.5]]),
        revisit_xy=np.array([[14.5, 0.5], [42.5, 0.5]]),
        sample_indices=np.array([0, 2]),
        target_samples=np.asarray(4),
    )
    np.savez(path, **arrays)
    pairs, _, _ = load_correspondences(path, endpoints)
    np.testing.assert_array_equal(pairs, arrays["patch_pairs"])
    arrays["patch_pairs"] = arrays["patch_pairs"][:1]
    np.savez(path, **arrays)
    with pytest.raises(MissingSupport):
        load_correspondences(path, endpoints)


def test_shards_incremental_runs_and_independent_tiers(
    dataset_factory, write_submission, feature_inference, tmp_path
):
    from worldrender_bench.feature_metrics import evaluate

    data, cases = dataset_factory()
    write_submission(data, "short-run", cases, tiers=(0,))
    write_submission(data, "full-run", cases)
    results = tmp_path / "results"
    args = (data, ["short-run", "full-run"], results, "synthetic", "synthetic", "cpu")
    evaluate(*args, shard_index=0, shard_count=2)
    assert not (results / "summary.json").exists()
    with pytest.raises(ValueError, match="Missing case reports"):
        summarize(data, args[1], results)
    evaluate(*args, shard_index=1, shard_count=2)
    summary = summarize(data, args[1], results, baseline="full-run")["settings"]["self_rollout"]
    assert summary["tiers"]["0"]["shared_cases"] == ["case0"]
    assert summary["tiers"]["1"]["shared_cases"] == ["case1"]
    assert summary["tiers"]["2"]["shared_cases"] == ["case2"]
    assert set(summary["tiers"]["2"]["runs"]) == {"full-run"}
    assert (
        summary["full_coverage"]["runs"]["full-run"]["macro_average"]["dino_bidirectional"] == 1.0
    )
    assert (
        summary["tiers"]["0"]["paired_deltas_run_minus_baseline"]["short-run"]["metrics"][
            "dino_bidirectional"
        ]
        == 0.0
    )
    assert evaluate(*args, shard_count=2, resume=True)["written_cases"] == 0
    import json

    report = json.loads((results / "full-run" / "cases" / "case0.json").read_bytes())
    assert report["raw_resolution"] == [32, 32]
    write_submission(data, "new-run", cases, tiers=(0, 1))
    evaluate(data, ["new-run"], results, "synthetic", "synthetic", "cpu", baseline="full-run")
    assert len(list((results / "full-run" / "cases").glob("*.json"))) == 3
    summary = summarize(data, ["new-run", "full-run"], results)
    assert summary["settings"]["self_rollout"]["tiers"]["2"]["shared_cases"] == ["case2"]


@pytest.mark.parametrize("setting", ["self_rollout", "i2v_self_rollout"])
def test_self_rollout_never_reads_ground_truth(
    dataset_factory, write_submission, feature_inference, monkeypatch, tmp_path, setting
):
    from worldrender_bench import feature_metrics

    data, cases = dataset_factory((0,))
    write_submission(data, "independent", cases, setting=setting)
    read = feature_metrics.read_video

    def without_gt(path, *args):
        assert path.name != "gt_rgb.mp4"
        return read(path, *args)

    monkeypatch.setattr(feature_metrics, "read_video", without_gt)
    summary = feature_metrics.evaluate(
        data, ["independent"], tmp_path / "results", "synthetic", "synthetic", "cpu"
    )
    assert set(summary["settings"]) == {setting}


def test_gt_memory_and_virtual_oracle(dataset_factory, feature_inference, tmp_path):
    import json

    from worldrender_bench.feature_metrics import evaluate

    data, _ = dataset_factory((0,))
    results = tmp_path / "oracle-results"
    summary = evaluate(data, ["oracle"], results, "synthetic", "synthetic", "cpu")
    report = json.loads((results / "oracle" / "cases" / "case0.json").read_bytes())
    assert report["setting"] == "gt_memory" and report["status"] == "scored"
    assert {"query_dino", "query_siglip", "query_lpips"} <= report["metrics"].keys()
    assert report["metrics"]["query_lpips"] == 0.0
    assert summary["settings"]["gt_memory"]["tiers"]["0"]["shared_cases"] == ["case0"]
