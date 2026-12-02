"""Dataset delivery, strict submission validation and independent evaluation commands."""

import json
from pathlib import Path
from typing import Annotated, Literal

from cyclopts import App, Parameter
from pydantic import TypeAdapter

from .dataset import Identifier, evaluation_protocol, load_cases

DEFAULT_DATASET_REPO = "abc235/WorldRender-bench"

app = App()
Runs = Annotated[list[Identifier], Parameter(consume_multiple=True)]
CaseIds = Annotated[list[Identifier] | None, Parameter(consume_multiple=True)]


def check_runs(runs, baseline=None):
    runs = TypeAdapter(list[Identifier]).validate_python(runs)
    if not runs or len(set(runs)) != len(runs):
        raise ValueError("Supply distinct run IDs")
    if baseline is not None:
        TypeAdapter(Identifier).validate_python(baseline)
    return runs


@app.command
def download(
    repo_id: str = DEFAULT_DATASET_REPO,
    suite: Literal["cross_view", "same_pose", "all"] = "cross_view",
    data_dir: Path = Path("data"),
    revision: str | None = None,
    skip_depth: bool = False,
):
    """Download one or both suites at an immutable dataset revision."""
    from huggingface_hub import HfApi, snapshot_download

    suites = ("cross_view", "same_pose") if suite == "all" else (suite,)
    patterns = ["README.md", "LICENSE"]
    for name in suites:
        patterns.extend(
            f"{name}/{entry}" for entry in ("benchmark.jsonl", "export.json", "cases/**", "eval/**")
        )
    if "same_pose" in suites:
        patterns.append("same_pose/prompts/**")

    resolved = HfApi().repo_info(repo_id=repo_id, repo_type="dataset", revision=revision).sha
    snapshot_download(
        repo_id,
        repo_type="dataset",
        revision=resolved,
        local_dir=data_dir,
        allow_patterns=patterns,
        ignore_patterns=["**/proxy_depth.zip"] if skip_depth else None,
    )
    roots = {
        name: {"data_dir": str(data_dir / name), "case_count": len(load_cases(data_dir / name))}
        for name in suites
    }
    receipt = {"revision": resolved, "suite": suite}
    receipt.update({"suites": roots} if suite == "all" else roots[suite])
    print(json.dumps(receipt))


@app.command
def validate(runs: Runs, data_dir: Path = Path("data")):
    """Validate metadata, exact decoded frame counts and increasing timestamps."""
    from .media import validate as validate_submissions

    print(json.dumps(validate_submissions(data_dir, check_runs(runs)), indent=2))


@app.command
def evaluate(
    runs: Runs,
    data_dir: Path = Path("data"),
    output: Path = Path("results"),
    dino_model: str = "facebook/dinov2-large",
    siglip_model: str = "google/siglip-so400m-patch14-384",
    device: str = "cuda",
    shard_index: int = 0,
    shard_count: int = 1,
    case_ids: CaseIds = None,
    resume: bool = False,
    baseline: Identifier | None = None,
):
    """Write independent feature reports for the assigned cases."""
    if evaluation_protocol(data_dir) == "exact_revisit":
        from .exact_revisit import evaluate as score
    else:
        from .feature_metrics import evaluate as score

    print(
        json.dumps(
            score(
                data_dir,
                check_runs(runs, baseline),
                output,
                dino_model,
                siglip_model,
                device,
                shard_index,
                shard_count,
                case_ids,
                resume,
                baseline,
            ),
            indent=2,
        )
    )


@app.command
def summarize(
    runs: Runs,
    data_dir: Path = Path("data"),
    results_dir: Path = Path("results"),
    baseline: Identifier | None = None,
    allow_incomplete: bool = False,
):
    """Reduce feature reports on CPU; reject missing shards unless explicitly allowed."""
    if evaluation_protocol(data_dir) == "exact_revisit":
        from .exact_revisit import summarize as reduce_reports
    else:
        from .feature_metrics import summarize as reduce_reports

    print(
        json.dumps(
            reduce_reports(
                data_dir, check_runs(runs, baseline), results_dir, baseline, allow_incomplete
            ),
            indent=2,
        )
    )


def main():
    app()
