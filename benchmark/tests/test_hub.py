"""Verify suite delivery at a single pinned Hub revision."""

import json
from types import SimpleNamespace

import pytest

from worldrender_bench.cli import DEFAULT_DATASET_REPO, app


@pytest.mark.parametrize(
    ("flags", "suites"),
    [
        ([], ["cross_view"]),
        (["--suite", "cross_view"], ["cross_view"]),
        (["--suite", "same_pose"], ["same_pose"]),
        (["--suite", "all"], ["cross_view", "same_pose"]),
    ],
)
@pytest.mark.parametrize("pin", [False, True])
def test_download_selects_suites_at_one_revision(monkeypatch, tmp_path, capsys, flags, suites, pin):
    calls, snapshots, roots = [], [], []
    requested = "requested-revision" if pin else None
    requested_repo = "team/data" if pin else DEFAULT_DATASET_REPO
    case_counts = {"cross_view": 55, "same_pose": 12}

    class Api:
        def repo_info(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(sha="immutable-revision")

    def snapshot(repo, **kwargs):
        snapshots.append((repo, kwargs))

    def load_cases(path):
        roots.append(path)
        return [None] * case_counts[path.name]

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    monkeypatch.setattr("worldrender_bench.cli.load_cases", load_cases)

    args = ["download", "--data-dir", str(tmp_path), *flags]
    if pin:
        args.extend(["--repo-id", requested_repo, "--revision", requested, "--skip-depth"])
    with pytest.raises(SystemExit) as stopped:
        app(args)

    assert stopped.value.code == 0
    assert calls == [{"repo_id": requested_repo, "repo_type": "dataset", "revision": requested}]
    assert len(snapshots) == 1
    repo, request = snapshots[0]
    assert repo == requested_repo
    assert request["repo_type"] == "dataset"
    assert request["local_dir"] == tmp_path
    assert request["revision"] == "immutable-revision"
    assert request["ignore_patterns"] == (["**/proxy_depth.zip"] if pin else None)
    patterns = {"README.md", "LICENSE"} | {
        f"{suite}/{entry}"
        for suite in suites
        for entry in ("benchmark.jsonl", "export.json", "cases/**", "eval/**")
    }
    if "same_pose" in suites:
        patterns.add("same_pose/prompts/**")
    assert set(request["allow_patterns"]) == patterns
    assert roots == [tmp_path / suite for suite in suites]
    suite_receipts = {
        suite: {"data_dir": str(tmp_path / suite), "case_count": case_counts[suite]}
        for suite in suites
    }
    details = {"suites": suite_receipts} if len(suites) == 2 else suite_receipts[suites[0]]
    assert json.loads(capsys.readouterr().out) == {
        "revision": "immutable-revision",
        "suite": "all" if len(suites) == 2 else suites[0],
        **details,
    }
