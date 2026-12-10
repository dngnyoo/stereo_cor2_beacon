from pathlib import Path

import pytest

from cme_pipeline.core.standard_config import StandardConfig
from cme_pipeline.core.standard_config import resolve_execution
from cme_pipeline.orchestration.standard_plan import build_execution_plan


def config(**execution):
    return StandardConfig(
        path=Path("synthetic.yaml"),
        data={
            "experiment": {
                "name": "test_run",
                "date": "20101212",
            },
            "execution": execution,
        },
    )


def test_default_execution():
    result = resolve_execution(config())

    assert result.run_name == "test_run"
    assert result.until == "validation"
    assert result.input_run is None
    assert result.input_stage is None


def test_yaml_parent(tmp_path):
    result = resolve_execution(
        config(
            until="catalog",
            input_run=str(tmp_path / "parent"),
            input_stage="filtering",
        )
    )

    assert result.until == "catalog"
    assert result.input_stage == "filtering"
    assert result.input_run == tmp_path / "parent"


def test_cli_overrides():
    result = resolve_execution(
        config(until="catalog"),
        until="detection",
        run_name="override",
    )

    assert result.until == "detection"
    assert result.run_name == "override"


@pytest.mark.parametrize(
    "settings",
    [
        {"until": "unknown"},
        {"layout": "unknown"},
        {"layout": "grouped"},
        {"input_stage": "filtering"},
        {"input_run": "runs/parent"},
        {
            "input_run": "runs/parent",
            "input_stage": "catalog",
            "until": "recovery",
        },
        {"unknown_key": True},
    ],
)
def test_invalid_execution(settings):
    with pytest.raises(ValueError):
        resolve_execution(config(**settings))


@pytest.mark.parametrize(
    "name",
    ["../escape", "/absolute", ".hidden", ""],
)
def test_invalid_run_name(name):
    with pytest.raises(ValueError):
        resolve_execution(
            config(), run_name=name
        )


def test_full_plan():
    plan = build_execution_plan(config())

    assert plan["creates_run"] is False
    assert len(plan["stages"]) == 9

    assert all(
        row["action"] == "EXECUTE"
        for row in plan["stages"]
    )


def test_parent_plan():
    plan = build_execution_plan(
        config(
            input_run="runs/identity",
            input_stage="filtering",
            until="validation",
        )
    )

    assert plan["input_stage"] == "filtering"

    actions = [
        row["action"] for row in plan["stages"]
    ]

    assert actions == ["REUSE"] * 5 + ["EXECUTE"] * 4
