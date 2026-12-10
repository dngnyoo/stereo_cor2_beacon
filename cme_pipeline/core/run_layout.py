"""Non-destructive run directory metadata for the nine-stage architecture."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from cme_pipeline.core.algorithm_names import (
    canonical_method, execution_method, stage_name, stage_provenance_names,
    stage_statuses, translate_config,
)
from cme_pipeline.core.standard_stages import STAGE_BY_NAME


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _saved_metadata_path(root, stage):
    path = root / STAGE_BY_NAME[stage].folder / "metadata.json"
    if stage == "filtering" and not path.exists():
        return root / "05_gates" / "metadata.json"
    return path


def initialize_run(root: str | Path, config: Mapping[str, Any],
                   revision: str, provenance: Mapping[str, Any],
                   *, schema_version: int = 1) -> Path:
    root = Path(root).resolve()
    if root.exists():
        raise FileExistsError(f"Run already exists: {root}")
    if schema_version not in (1, 2):
        raise ValueError(f"Unsupported Run schema: {schema_version}")
    root.mkdir(parents=True)
    _write_json(root / "config_snapshot.json", translate_config(config, canonical=True))
    _write_json(root / "run_manifest.json", {
        "schema_version": schema_version, "created_at": datetime.now(timezone.utc).isoformat(),
        "source_revision": revision, "input_provenance": stage_provenance_names(provenance),
        "stages": {name: "NOT_RUN" for name in STAGE_BY_NAME},
    })
    return root


def begin_stage(root, stage, config, revision, provenance):
    """Register a new Stage in a V2 Run without overwriting artifacts."""
    root = Path(root).resolve()
    spec = STAGE_BY_NAME[stage]
    path = root / "run_manifest.json"
    manifest = json.loads(path.read_text())

    if manifest.get("schema_version") != 2:
        raise ValueError("Stage initialization requires Run schema V2")

    if manifest["stages"][stage] != "NOT_RUN":
        raise ValueError(f"Stage already initialized: {stage}")

    folder = root / spec.folder
    if folder.exists():
        raise FileExistsError(folder)

    _write_json(folder / "metadata.json", {
        "stage": stage,
        "status": "RUNNING",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "source_revision": revision,
        "input_provenance": stage_provenance_names(provenance),
        "effective_config": translate_config(config, canonical=True),
    })

    manifest["stages"][stage] = "RUNNING"
    _write_json(path, manifest)


def fail_stage(root, stage, error):
    """Record a failed V2 Stage without deleting partial outputs."""
    root = Path(root).resolve()
    path = root / "run_manifest.json"
    manifest = json.loads(path.read_text())

    if manifest.get("schema_version") != 2:
        raise ValueError("Stage failure requires Run schema V2")

    if manifest["stages"][stage] != "RUNNING":
        raise ValueError(f"Stage is not running: {stage}")

    metadata_path = root / STAGE_BY_NAME[stage].folder / "metadata.json"
    metadata = json.loads(metadata_path.read_text())

    metadata.update(
        status="FAILED",
        failed_at=datetime.now(timezone.utc).isoformat(),
        error=str(error),
    )
    _write_json(metadata_path, metadata)

    manifest["stages"][stage] = "FAILED"
    _write_json(path, manifest)


def stage_provenance(root, stage):
    """Read Stage-specific provenance with historical V1 fallback."""
    root = Path(root).resolve()
    stage = stage_name(stage)
    manifest = json.loads((root / "run_manifest.json").read_text())

    if manifest.get("schema_version") == 2:
        metadata = json.loads(
            _saved_metadata_path(root, stage).read_text()
        )
        return stage_provenance_names(metadata["input_provenance"])

    return stage_provenance_names(manifest.get("input_provenance") or {})


def stage_config(root, stage):
    """Read the actual saved configuration for a completed Stage."""
    root = Path(root).resolve()
    stage = stage_name(stage)
    manifest = json.loads((root / "run_manifest.json").read_text())

    if manifest.get("schema_version") == 2:
        metadata = json.loads(
            _saved_metadata_path(root, stage).read_text()
        )
        return translate_config(metadata["effective_config"])

    return translate_config(json.loads((root / "config_snapshot.json").read_text()))


def complete_stage(root: str | Path, stage: str, inputs: Mapping[str, str],
                   outputs: Mapping[str, str], implementation: str, parameters: Mapping[str, Any]) -> None:
    root = Path(root).resolve()
    spec = STAGE_BY_NAME[stage]
    manifest_path = root / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    metadata_path = root / spec.folder / "metadata.json"

    if manifest["stages"][stage] == "COMPLETED":
        raise ValueError(f"Refusing to overwrite completed Stage: {stage}")

    previous = {}
    if manifest.get("schema_version") == 2:
        if manifest["stages"][stage] != "RUNNING":
            raise ValueError(f"Stage must be initialized before completion: {stage}")
        previous = json.loads(metadata_path.read_text())
        if previous.get("status") != "RUNNING":
            raise ValueError(f"Inconsistent Stage lifecycle: {stage}")

    missing = set(spec.produces) - set(outputs)
    if missing:
        raise ValueError(f"Missing {stage} outputs: {sorted(missing)}")
    output_info = {}
    for name, relative_path in outputs.items():
        path = (root / relative_path).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Output must be a file inside run: {path}")
        output_info[name] = {"path": str(path.relative_to(root)), "sha256": _hash_file(path)}
    saved_parameters = dict(parameters)
    saved_parameters = translate_config({stage: saved_parameters}, canonical=True)[stage]
    _write_json(metadata_path, {
        **previous,
        "stage": stage, "implementation": canonical_method(stage, implementation), "parameters": saved_parameters,
        "inputs": dict(inputs), "outputs": output_info, "status": "COMPLETED",
        **({"completed_at": datetime.now(timezone.utc).isoformat()}
           if manifest.get("schema_version") == 2 else {}),
    })
    manifest["stages"][stage] = "COMPLETED"
    _write_json(manifest_path, manifest)


def verify_stage(root: str | Path, stage: str) -> dict[str, Any]:
    root = Path(root).resolve()
    stage = stage_name(stage)
    spec = STAGE_BY_NAME[stage]
    metadata = json.loads(_saved_metadata_path(root, stage).read_text())
    manifest = json.loads((root / "run_manifest.json").read_text())

    if manifest.get("schema_version") == 2:
        if (stage_statuses(manifest).get(stage) != "COMPLETED"
                or metadata.get("status") != "COMPLETED"
                or stage_name(metadata.get("stage")) != stage):
            raise ValueError(f"Stage is not completed: {stage}")

        missing = set(spec.produces) - set(metadata["outputs"])
        if missing:
            raise ValueError(f"Missing {stage} outputs: {sorted(missing)}")

    for name, item in metadata["outputs"].items():
        file = (root / item["path"]).resolve()
        if not file.is_relative_to(root) or not file.is_file() or _hash_file(file) != item["sha256"]:
            raise ValueError(f"Corrupt or missing artifact: {stage}/{name}")
    implementation = metadata.get("implementation")
    if isinstance(implementation, str):
        if stage == "filtering" and implementation == "filtering":
            metadata["implementation"] = "birth+consecutive_size_qualified"
        else:
            reference = (
                stage == "recovery" and implementation.startswith("ownership_based")
                and stage_config(root, stage).get("recovery", {}).get("method")
                == "signed_dynamic_pa_a5b_ownership"
            )
            metadata["implementation"] = execution_method(stage, implementation, reference=reference)
    parameters = metadata.get("parameters")
    if isinstance(parameters, dict) and isinstance(parameters.get("method"), str):
        metadata["parameters"] = translate_config({stage: parameters})[stage]
    metadata["stage"] = stage
    return metadata



def check_stage_destination(root, stage, *, unified=False):
    """Reject existing outputs unless explicitly extending a V2 Run."""
    root = Path(root).resolve()

    if not root.exists():
        return root

    if not unified:
        raise FileExistsError(root)

    manifest = json.loads(
        (root / "run_manifest.json").read_text()
    )

    if manifest.get("schema_version") != 2:
        raise ValueError("Cannot extend a non-V2 Run")

    if manifest["stages"][stage] != "NOT_RUN":
        raise ValueError(f"Stage already initialized: {stage}")

    folder = root / STAGE_BY_NAME[stage].folder

    if folder.exists():
        raise FileExistsError(folder)

    if "RUNNING" in manifest["stages"].values():
        raise ValueError("Another Stage is already running")

    if "FAILED" in manifest["stages"].values():
        raise ValueError("Cannot extend a failed Run")

    ordinal = STAGE_BY_NAME[stage].ordinal

    for name, status in manifest["stages"].items():
        if (STAGE_BY_NAME[name].ordinal > ordinal
                and status != "NOT_RUN"):
            raise ValueError(
                f"Downstream Stage already initialized: {name}"
            )

    return root


def prepare_stage_run(
    root, stage, config, revision, provenance,
    *, unified=False,
):
    """Initialize a legacy Run or explicitly begin a V2 Stage."""
    root = check_stage_destination(
        root, stage, unified=unified
    )

    if not unified:
        return initialize_run(
            root, config, revision, provenance
        )

    ordinal = STAGE_BY_NAME[stage].ordinal

    input_stage = provenance.get("input_stage")
    input_run = provenance.get("input_run")

    if ordinal == 1:
        if root.exists():
            raise ValueError(
                "Preprocessing requires a fresh Run"
            )

        if input_stage is not None or input_run is not None:
            raise ValueError(
                "Preprocessing cannot inherit a Stage"
            )

    else:
        if input_stage not in STAGE_BY_NAME:
            raise ValueError("Missing valid predecessor Stage")

        if STAGE_BY_NAME[input_stage].ordinal != ordinal - 1:
            raise ValueError("Invalid Stage predecessor")

        if input_run is None:
            raise ValueError("Missing predecessor Run")

        parent = Path(input_run).expanduser().resolve()

        if root.exists():
            if parent != root:
                raise ValueError(
                    "An existing V2 Run must extend its own lineage"
                )
        elif parent == root:
            raise ValueError(
                "A fresh Run cannot inherit itself"
            )

        verify_stage(parent, input_stage)

    if not root.exists():
        initialize_run(
            root, config, revision,
            {
                "mode": "unified",
                "input_run": provenance.get("input_run"),
                "input_stage": provenance.get("input_stage"),
            },
            schema_version=2,
        )

    begin_stage(
        root, stage, config, revision, provenance
    )

    return root



def begin_internal_stage(
    root, stage, parent_stage, config, revision,
    *, unified=False,
):
    """Register a Stage consuming a completed Stage in the same Run."""
    if not unified:
        return

    root = check_stage_destination(
        root, stage, unified=True
    )

    if (STAGE_BY_NAME[parent_stage].ordinal
            != STAGE_BY_NAME[stage].ordinal - 1):
        raise ValueError("Invalid internal Stage predecessor")

    parent_meta = verify_stage(root, parent_stage)

    begin_stage(
        root, stage, config, revision,
        {
            "mode": "internal",
            "input_run": str(root),
            "input_stage": parent_stage,
            "input_outputs": parent_meta["outputs"],
        },
    )
