"""Canonical names respect historical methods and immutable Stage ancestry."""
import json

import pytest

from cme_pipeline.core.algorithm_names import METHODS, REFERENCE, execution_method
from cme_pipeline.core.run_layout import prepare_stage_run, verify_stage
from cme_pipeline.core.standard_config import StandardConfig, resolve_execution
from cme_pipeline.core.standard_stages import STAGE_BY_NAME
from cme_pipeline.core.stage_lineage import StageArtifacts, completed_stage_runs
from cme_pipeline.orchestration.standard_plan import build_execution_plan
from cme_pipeline.stages.tracking.registry import get_tracking_spec


@pytest.mark.parametrize("stage,names", METHODS.items())
def test_canonical_method_names(tmp_path, stage, names):
    for legacy, canonical in names.items():
        if legacy.startswith("birth+"):
            continue  # Saved implementation descriptor, not a method.
        new = {"method": canonical}
        if legacy == REFERENCE:
            new["implementation"] = "reference"
        def load(method_options, section):
            return StandardConfig(tmp_path / "cfg.yaml", {
                "experiment": {"date": "20101212", "name": "replay"},
                section: method_options,
            })
        old_config = load({"method": legacy}, "gates" if stage == "filtering" else stage)
        new_config = load(new, stage)
        assert old_config.data == new_config.data
        assert old_config.method(stage) == new_config.method(stage) == canonical
        assert new_config.implementation_method(stage) == legacy
        if stage == "tracking":
            assert get_tracking_spec(legacy) is get_tracking_spec(canonical)
    assert execution_method("recovery", "ownership_based") == REFERENCE + "_optimized"


def test_legacy_filtering_parent_is_reused_without_rewriting(tmp_path):
    parent = tmp_path / "legacy"
    folder = parent / "05_gates"
    folder.mkdir(parents=True)
    manifest = parent / "run_manifest.json"
    metadata = folder / "metadata.json"
    config = {"experiment": {"date": "20101212", "name": "child"},
              "gates": {"method": "consecutive_size_qualified"}}
    manifest.write_text(json.dumps({"schema_version": 2, "stages": {"gates": "COMPLETED"}}))
    from cme_pipeline.core.run_layout import _hash_file
    paths = {}
    for key in STAGE_BY_NAME["filtering"].produces:
        file = folder / key
        file.write_text(key)
        paths[key] = {"path": str(file.relative_to(parent)), "sha256": _hash_file(file)}
    metadata.write_text(json.dumps({"stage": "gates", "status": "COMPLETED",
                                     "effective_config": config, "outputs": paths}))
    old = manifest.read_bytes(), metadata.read_bytes()
    cfg = StandardConfig(tmp_path / "cfg.yaml", config)
    execution = resolve_execution(cfg, until="recovery", input_run=parent, input_stage="gates")
    assert execution.input_stage == "filtering"
    plan = build_execution_plan(cfg, until="gates")
    assert plan["until"] == plan["stages"][-1]["name"] == "filtering"
    assert plan["stages"][-1]["folder"] == "05_filtering"
    assert completed_stage_runs(parent) == {"filtering": parent}
    assert StageArtifacts(parent, "gates").path("gate_decisions") == folder / "gate_decisions"
    assert verify_stage(parent, "filtering")["status"] == "COMPLETED"
    prepare_stage_run(tmp_path / "child", "recovery", cfg.data, "test",
                      {"input_stage": "filtering", "input_run": str(parent)}, unified=True)
    assert (manifest.read_bytes(), metadata.read_bytes()) == old
    assert not (parent / "05_filtering").exists()


def test_filtering_persistence_default_matches_explicit_legacy_method(tmp_path):
    current = {"filtering": {"method": "filtering", "persistence": {"min_observed_pairs": 3}}}
    legacy = {"gates": {"persistence": {
        "method": "consecutive_size_qualified", "min_observed_pairs": 3,
    }}}
    new = StandardConfig(tmp_path / "new.yaml", current)
    old = StandardConfig(tmp_path / "old.yaml", legacy)
    assert new.data == old.data
    from cme_pipeline.core.algorithm_names import translate_config

    assert translate_config(old.data, canonical=True) == current
