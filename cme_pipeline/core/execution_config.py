"""Resolve YAML execution settings and optional CLI overrides."""
from dataclasses import dataclass
from pathlib import Path
import re

from cme_pipeline.core.standard_stages import STAGE_BY_NAME


@dataclass(frozen=True)
class ExecutionConfig:
    run_name: str
    until: str
    input_run: Path | None
    input_stage: str | None
    layout: str

    @property
    def run_dir(self):
        return Path("runs") / self.run_name


def resolve_execution(
    config, *,
    run_name=None,
    until=None,
    input_run=None,
    input_stage=None,
    layout=None,
):
    section = config.data.get("execution", {})

    if not isinstance(section, dict):
        raise ValueError("execution must be a mapping")

    unknown = set(section) - {
        "until", "input_run", "input_stage", "layout"
    }

    if unknown:
        raise ValueError(
            f"Unknown execution settings: {sorted(unknown)}"
        )

    name = (
        run_name if run_name is not None
        else config.data["experiment"].get("name")
    )

    if not isinstance(name, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*", name
    ):
        raise ValueError(
            "experiment.name must be a simple Run folder name"
        )

    target = (
        until if until is not None
        else section.get("until", "validation")
    )

    if target not in STAGE_BY_NAME:
        raise ValueError(f"Unknown target Stage: {target}")

    parent = (
        input_run if input_run is not None
        else section.get("input_run")
    )

    source = (
        input_stage if input_stage is not None
        else section.get("input_stage")
    )

    selected_layout = (
        layout if layout is not None
        else section.get("layout", "unified")
    )

    if selected_layout not in ("unified", "grouped"):
        raise ValueError("Unsupported execution.layout")

    if source is not None:
        if parent is None:
            raise ValueError(
                "input_stage requires input_run"
            )

        if source not in STAGE_BY_NAME:
            raise ValueError(
                f"Unknown input Stage: {source}"
            )

        if STAGE_BY_NAME[source].ordinal < 2:
            raise ValueError(
                "Parent reuse begins with Detection"
            )

        if (STAGE_BY_NAME[source].ordinal
                >= STAGE_BY_NAME[target].ordinal):
            raise ValueError(
                "Target Stage must follow input Stage"
            )

    if parent is not None:
        if not isinstance(parent, (str, Path)) or not str(parent).strip():
            raise ValueError("Invalid input_run")

        parent = Path(parent).expanduser().resolve()

    # An omitted input_stage is supported only for
    # backward-compatible parent CLI calls.
    if parent is not None and source is None:
        if input_run is None:
            raise ValueError(
                "YAML execution.input_run requires input_stage"
            )

    if selected_layout == "grouped" and source is not None:
        raise ValueError(
            "Explicit input_stage requires unified layout"
        )

    return ExecutionConfig(
        run_name=name,
        until=target,
        input_run=parent,
        input_stage=source,
        layout=selected_layout,
    )
