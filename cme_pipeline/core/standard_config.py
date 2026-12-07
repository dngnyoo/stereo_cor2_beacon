"""Validated configuration reader for the standard nine-stage pipeline.

This schema is intentionally distinct from legacy PipelineConfig. No implicit
cross-run inputs or unsupported scientific methods may be inferred.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from cme_pipeline.core.standard_stages import STAGE_BY_NAME, resolve_visualization_mode, normalize_visualization_mode
from cme_pipeline.utils.io import load_yaml

KNOWN_TOP = frozenset({"experiment", "execution", "input", "visualization", *STAGE_BY_NAME})
DEFAULT_METHODS = {
    "preprocessing": "dual_archive_rd",
    "detection": "d4",
    "tracking": "a5b",
    "association": "identity",
    "gates": "consecutive_size_qualified",
    "recovery": "signed_dynamic_pa_a5b_ownership",
    "segmentation": "island_first",
    "catalog": "event_kinematics",
    "validation": "external_catalogs",
}


@dataclass(frozen=True)
class StandardConfig:
    path: Path
    data: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> "StandardConfig":
        src = Path(path).resolve()
        data = load_yaml(src)
        if not isinstance(data, dict):
            raise ValueError("Expected YAML mapping at document root")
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
        if stage not in STAGE_BY_NAME:
            raise ValueError(f"Unknown stage: {stage}")
        section = self.data.get(stage) or {}
        return str(section.get("method", DEFAULT_METHODS[stage]))

    def vis_mode(self, stage: str, cli_override: str | None = None) -> str:
        return resolve_visualization_mode(stage, config=self.data, cli_override=cli_override)
