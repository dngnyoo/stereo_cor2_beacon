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
