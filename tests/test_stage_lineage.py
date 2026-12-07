"""Regression tests for canonical and historical Run discovery."""

import json

import pytest

from cme_pipeline.core.run_layout import (
    initialize_run,
    complete_stage,
)
from cme_pipeline.core.standard_stages import STAGE_BY_NAME
from cme_pipeline.core.stage_lineage import (
    resolve_stage_run,
    resolve_artifact,
    completed_stage_runs,
    resolve_input_run,
    StageArtifacts,
)


def make_run(root, stages, parent=None, extra_tracking=False):
    provenance = {}

    if parent is not None:
        provenance["input_run"] = str(parent.resolve())

    initialize_run(root, {}, "test-revision", provenance)

    for stage in stages:
        data = root / STAGE_BY_NAME[stage].folder / "data"
        data.mkdir(parents=True)

        outputs = {}
        keys = list(STAGE_BY_NAME[stage].produces)

        if stage == "tracking" and extra_tracking:
            keys.extend(StageArtifacts.LEGACY_TRACKING_OUTPUTS)

        for key in keys:
            path = data / f"{key}.txt"
            path.write_text(f"{stage}:{key}")
            outputs[key] = str(path.relative_to(root))

        complete_stage(root, stage, {}, outputs, "test", {})

    return root.resolve()


def write_summary(root, steps, baseline=None):
    if baseline is None:
        name = "full_run_summary.json"
        payload = {
            "status": "COMPLETED",
            "steps": [
                {
                    "stage": stage,
                    "run": str(run),
                    "status": "COMPLETED",
                }
                for stage, run in steps
            ],
        }
    else:
        name = "ablation_summary.json"
        payload = {
            "status": "COMPLETED",
            "baseline": str(baseline),
            "steps": [
                {"stage": stage, "run": str(run)}
                for stage, run in steps
            ],
        }

    (root / name).write_text(json.dumps(payload))


@pytest.fixture
def grouped(tmp_path):
    root = tmp_path / "full"

    first = make_run(
        root / "stage_runs/first",
        ["preprocessing", "detection"],
    )

    gates = make_run(
        root / "stage_runs/gates",
        ["tracking", "association", "gates"],
        parent=first,
    )

    downstream = make_run(
        root / "stage_runs/downstream",
        ["recovery", "segmentation", "catalog", "validation"],
        parent=gates,
    )

    steps = [
        ("preprocessing", first),
        ("detection", first),
        ("tracking", gates),
        ("association", gates),
        ("gates", gates),
        ("recovery", downstream),
        ("segmentation", downstream),
        ("catalog", downstream),
        ("validation", downstream),
    ]

    write_summary(root, steps)

    return root, first, gates, downstream


def test_grouped_stage_resolution(grouped):
    root, first, gates, downstream = grouped

    assert resolve_stage_run(root, "detection") == first
    assert resolve_stage_run(root, "gates") == gates
    assert resolve_stage_run(root, "catalog") == downstream
    assert len(completed_stage_runs(root)) == 9


def test_direct_stage_resolution(grouped):
    _, first, _, _ = grouped

    assert resolve_stage_run(first, "detection") == first

    path = resolve_artifact(first, "preprocessing", "rd")
    assert path.read_text() == "preprocessing:rd"


def test_explicit_parent_ancestry(grouped):
    _, first, gates, downstream = grouped

    assert resolve_stage_run(downstream, "detection") == first
    assert resolve_stage_run(downstream, "tracking") == gates

    assert len(completed_stage_runs(downstream)) == 4
    assert len(completed_stage_runs(
        downstream, include_ancestry=True
    )) == 9


def test_grouped_parent_selection(grouped):
    root, first, gates, _ = grouped

    assert resolve_input_run(root, "tracking") == first
    assert resolve_input_run(root, "recovery") == gates

    with pytest.raises(ValueError):
        resolve_input_run(root, "association")


def test_ablation_upstream_only(tmp_path, grouped):
    base, first, gates, _ = grouped
    root = tmp_path / "ablation"

    child = make_run(
        root / "stage_runs/recovery",
        ["recovery", "segmentation", "catalog"],
        parent=gates,
    )

    write_summary(
        root,
        [
            ("recovery", child),
            ("segmentation", child),
            ("catalog", child),
        ],
        baseline=base.resolve(),
    )

    assert resolve_stage_run(root, "preprocessing") == first
    assert resolve_stage_run(root, "gates") == gates
    assert resolve_stage_run(root, "catalog") == child

    available = completed_stage_runs(
        root, include_ancestry=True
    )

    assert len(available) == 8
    assert "validation" not in available

    with pytest.raises(ValueError):
        resolve_stage_run(root, "validation")


def test_unknown_artifact(grouped):
    _, first, _, _ = grouped

    with pytest.raises(KeyError):
        resolve_artifact(first, "detection", "unknown")


def test_corrupted_artifact(grouped):
    _, first, _, _ = grouped

    path = resolve_artifact(first, "preprocessing", "rd")
    path.write_text("corrupted")

    with pytest.raises(ValueError):
        resolve_stage_run(first, "preprocessing")


def test_cyclic_parent(tmp_path):
    root = tmp_path / "cycle"

    initialize_run(
        root, {}, "test",
        {"input_run": str(root.resolve())},
    )

    with pytest.raises(ValueError, match="Cyclic"):
        resolve_stage_run(root, "detection")

    with pytest.raises(ValueError, match="Cyclic"):
        completed_stage_runs(root, include_ancestry=True)


def test_summary_child_escape(tmp_path):
    root = tmp_path / "full"
    root.mkdir()

    external = make_run(
        tmp_path / "external", ["detection"]
    )

    write_summary(root, [("detection", external)])

    with pytest.raises(ValueError):
        resolve_stage_run(root, "detection")


def test_legacy_tracking_fallback(tmp_path):
    root = make_run(tmp_path / "legacy", ["tracking"])

    path = (
        root / "03_tracking/data/tables"
        / "live_observation_manifest.csv"
    )

    path.parent.mkdir(parents=True)
    path.write_text("historical manifest")

    artifacts = StageArtifacts(root, "tracking")

    with pytest.warns(
        RuntimeWarning,
        match="original metadata hash unavailable",
    ):
        resolved = artifacts.historical_tracking_path(
            "tracking_observation_manifest"
        )

    assert resolved == path


def test_registered_tracking_preferred(tmp_path):
    root = make_run(
        tmp_path / "registered",
        ["tracking"],
        extra_tracking=True,
    )

    artifacts = StageArtifacts(root, "tracking")

    resolved = artifacts.historical_tracking_path(
        "tracking_input_activation"
    )

    assert resolved == artifacts.path(
        "tracking_input_activation"
    )

    resolved.write_text("corrupted")

    with pytest.raises(ValueError):
        StageArtifacts(root, "tracking")
