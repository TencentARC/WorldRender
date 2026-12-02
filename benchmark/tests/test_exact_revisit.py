"""Critical same-position and pixel reduction invariants."""

import numpy as np
import pytest

from worldrender_bench.exact_revisit import psnr, reduce_pairs, same_position


def test_same_position_does_not_match_permuted_features():
    features = np.eye(4, dtype=np.float32).reshape(2, 2, 4)
    assert same_position(features, features) == 1
    assert same_position(features, features[:, ::-1]) == 0


def test_dino_real_image_area_weights():
    a = np.ones((55, 96, 1), dtype=np.float32)
    b = a.copy()
    b[-1] = 0
    assert same_position(a, b, real_height=768) == pytest.approx(756 / 768)


def test_case_psnr_uses_mean_error_with_exact_pair():
    rows = [
        dict(mse=0.0, lpips=0.0, dino=1.0, siglip=1.0),
        dict(mse=0.02, lpips=0.2, dino=0.8, siglip=0.6),
    ]
    result = reduce_pairs(rows)
    assert result["psnr_from_mean_pair_mse"] == dict(value=20.0, status="finite")
    assert result["zero_mse_pairs"] == 1
    assert psnr(0) == dict(value=None, status="positive_infinity")


def test_fixed_protocol_requires_twelve_distinct_pairs():
    from pydantic import ValidationError

    from worldrender_bench.exact_revisit import Pairs

    pair = dict(
        history_output_frame=24, revisit_output_frame=408, source_frame=48, gap_seconds=16.0
    )
    with pytest.raises(ValidationError):
        Pairs(
            protocol="exact_revisit",
            region="full_frame",
            comparison="generated_history_vs_generated_revisit",
            pixel_alignment="identity",
            pairs=[pair],
        )
    with pytest.raises(ValidationError, match="Repeated scoring pair"):
        Pairs(
            protocol="exact_revisit",
            region="full_frame",
            comparison="generated_history_vs_generated_revisit",
            pixel_alignment="identity",
            pairs=[pair] * 12,
        )


def test_summary_pairs_models_and_rejects_mixed_settings(dataset_factory, tmp_path):
    import json

    from worldrender_bench.exact_revisit import summarize
    from worldrender_bench.feature_metrics import write_report

    data, cases = dataset_factory((0, 1))
    output = tmp_path / "results"
    for run, mse, lpips, similarity in (("mem", 0.005, 0.1, 0.9), ("nomem", 0.01, 0.2, 0.8)):
        for case in cases:
            pairs = [
                dict(mse=mse, psnr=psnr(mse), lpips=lpips, dino=similarity, siglip=similarity)
            ] * 12
            write_report(
                output / "exact_revisit" / run / (case.case_id + ".json"),
                dict(
                    protocol="exact_revisit",
                    run_id=run,
                    case_id=case.case_id,
                    map_id=case.map_id,
                    setting="i2v_self_rollout",
                    config={},
                    pairs=pairs,
                    metrics=reduce_pairs(pairs),
                ),
            )
    result = summarize(data, ["mem", "nomem"], output, baseline="nomem")
    assert result["runs"]["mem"]["paired_psnr"]["wins"] == 2
    assert result["runs"]["mem"]["paired_psnr"]["mean_difference"] == pytest.approx(
        10 * np.log10(2)
    )
    assert result["runs"]["mem"]["paired_run_minus_baseline"]["lpips"]["wins"] == 2
    path = output / "exact_revisit" / "mem" / (cases[0].case_id + ".json")
    row = json.loads(path.read_bytes())
    row["setting"] = "self_rollout"
    write_report(path, row)
    with pytest.raises(ValueError, match="matched submission settings"):
        summarize(data, ["mem", "nomem"], output, baseline="nomem")
