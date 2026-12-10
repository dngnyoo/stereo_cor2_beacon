"""Validated configuration reader for the standard nine-stage pipeline.

This schema is intentionally distinct from legacy PipelineConfig. No implicit
cross-run inputs or unsupported scientific methods may be inferred.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
from typing import Any, Mapping

from cme_pipeline.core.standard_stages import STAGE_BY_NAME, resolve_visualization_mode, normalize_visualization_mode
from cme_pipeline.core.algorithm_names import canonical_method, stage_name, translate_config
from cme_pipeline.utils.io import load_yaml

KNOWN_TOP = frozenset({"experiment", "execution", "input", "visualization", *STAGE_BY_NAME})
DEFAULT_METHODS = {
    "preprocessing": "dual_archive_rd",
    "detection": "d4",
    "tracking": "a5b_nr2",
    "association": "identity",
    "filtering": "consecutive_size_qualified",
    "recovery": "identity",
    "segmentation": "island_first",
    "catalog": "event_kinematics",
    "validation": "external_catalogs",
}


@dataclass(frozen=True)
class StandardConfig:
    path: Path
    data: dict[str, Any]

    def __post_init__(self):
        object.__setattr__(self, "data", translate_config(self.data))

    @classmethod
    def load(cls, path: str | Path) -> "StandardConfig":
        src = Path(path).resolve()
        if not src.is_file() and src.name == "recovery_r1.yaml":
            src = src.with_name("recovery.yaml")
        data = load_yaml(src)
        if not isinstance(data, dict):
            raise ValueError("Expected YAML mapping at document root")
        data = translate_config(data)
        unknown = set(data) - KNOWN_TOP
        if unknown:
            raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")
        exp = data.get("experiment", {})
        if not isinstance(exp, dict):
            raise ValueError("experiment must be a mapping")
        if "start_date" in exp or "end_date" in exp:
            if not {"start_date", "end_date"} <= set(exp):
                raise ValueError("Period requires both experiment.start_date and experiment.end_date")
            start, end = (str(exp[key]) for key in ("start_date", "end_date"))
            for value in (start, end):
                if len(value) != 8 or not value.isdigit():
                    raise ValueError("Period dates must be YYYYMMDD")
                datetime.strptime(value, "%Y%m%d")
            if start > end:
                raise ValueError("Period start_date must not exceed end_date")
            if "date" in exp and str(exp["date"]) != end:
                raise ValueError("Legacy experiment.date must equal period end_date")
            # Retain the end-date alias for legacy metadata consumers.
            exp["start_date"], exp["end_date"], exp["date"] = start, end, end
        date = str(exp.get("date", ""))
        if len(date) != 8 or not date.isdigit():
            raise ValueError("experiment.date must be YYYYMMDD (quote it in YAML)")
        for name in STAGE_BY_NAME:
            if name in data and not isinstance(data[name], dict):
                raise ValueError(f"{name} must be a mapping")
            if (data.get(name) or {}).get("enabled") is False:
                raise ValueError(f"Cannot disable mandatory stage {name}; use --until instead")
            resolve_visualization_mode(name, config=data)
        viz = data.get("visualization") or {}
        if not isinstance(viz, dict):
            raise ValueError("visualization must be a mapping")
        if set(viz) - {"default"}:
            raise ValueError("visualization only accepts the default key; stage overrides go under that stage")
        normalize_visualization_mode(viz.get("default", "off"))
        return cls(path=src, data=data)

    def method(self, stage: str) -> str:
        return canonical_method(stage, self.implementation_method(stage))

    def implementation_method(self, stage: str) -> str:
        stage = stage_name(stage)
        if stage not in STAGE_BY_NAME:
            raise ValueError(f"Unknown stage: {stage}")
        section = translate_config({stage: self.data.get(stage) or {}})[stage]
        return str(section.get("method", DEFAULT_METHODS[stage]))

    def vis_mode(self, stage: str, cli_override: str | None = None) -> str:
        return resolve_visualization_mode(stage_name(stage), config=self.data, cli_override=cli_override)


@dataclass(frozen=True)
class ExecutionConfig:
    run_name: str
    until: str
    input_run: Path | None
    input_stage: str | None

    @property
    def run_dir(self):
        return Path("runs") / self.run_name


def resolve_execution(
    config, *,
    run_name=None,
    until=None,
    input_run=None,
    input_stage=None,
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

    target = stage_name(target)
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

    if section.get("layout", "unified") != "unified":
        raise ValueError("Only unified execution is supported")

    source = stage_name(source)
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

    return ExecutionConfig(
        run_name=name,
        until=target,
        input_run=parent,
        input_stage=source,
    )
