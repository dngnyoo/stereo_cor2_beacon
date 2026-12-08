import pytest

from cme_pipeline.__main__ import parse_args


@pytest.mark.parametrize(
    "command",
    ["run", "run-standard"],
)
def test_config_only_run(monkeypatch, command):
    monkeypatch.setattr(
        "sys.argv",
        [
            "cme_pipeline",
            command,
            "--config",
            "configs/default.yaml",
        ],
    )

    args = parse_args()

    assert args.command == command
    assert args.config == "configs/default.yaml"
    assert args.run_name is None
    assert args.until is None


def test_config_only_plan(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "cme_pipeline",
            "plan",
            "--config",
            "configs/default.yaml",
        ],
    )

    args = parse_args()

    assert args.command == "plan"
    assert args.until is None


def test_visualize_positional(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "cme_pipeline",
            "visualize",
            "runs/example",
        ],
    )

    args = parse_args()

    assert args.run_dir == "runs/example"
    assert args.run_root is None


def test_visualize_legacy_option(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "cme_pipeline",
            "visualize",
            "--run-root",
            "runs/example",
        ],
    )

    args = parse_args()

    assert args.run_dir is None
    assert args.run_root == "runs/example"


@pytest.mark.parametrize("command", [
    "run-legacy", "status", "run-data", "prepare-data", "detect-data",
    "track-data", "run-gates", "run-gates-data", "run-recovery",
    "visualize-family-stages", "visualize-rd", "visualize-detection",
    "visualize-tracking", "compare-gates", "compare-tracking", "compare-detection",
])
def test_retired_commands_are_not_public(monkeypatch, command):
    monkeypatch.setattr("sys.argv", ["cme_pipeline", command])
    with pytest.raises(SystemExit) as error:
        parse_args()
    assert error.value.code == 2
