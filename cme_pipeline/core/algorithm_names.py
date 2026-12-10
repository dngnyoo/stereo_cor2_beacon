"""Translate configuration and saved metadata without rewriting historical runs."""
from copy import deepcopy


METHODS = {
    "preprocessing": {"dual_archive_rd": "preprocessing"},
    "detection": {"d4": "detection"},
    "tracking": {"a5b": "distance_based", "a5b_nr2": "score_weighted"},
    "filtering": {"consecutive_size_qualified": "filtering",
                  "birth+consecutive_size_qualified": "filtering"},
    "recovery": {"signed_dynamic_pa": "pa_based",
                 "signed_dynamic_pa_a5b_ownership": "ownership_based",
                 "signed_dynamic_pa_a5b_ownership_optimized": "ownership_based"},
    "segmentation": {"island_first": "segmentation"},
    "catalog": {"event_kinematics": "catalog"},
    "validation": {"external_catalogs": "validation"},
}
REFERENCE = "signed_dynamic_pa_a5b_ownership"


def stage_name(name):
    return "filtering" if name == "gates" else name


def canonical_method(stage, method):
    base, sep, detail = method.partition(":")
    return METHODS.get(stage_name(stage), {}).get(base, base) + sep + detail


def execution_method(stage, method, *, reference=False):
    stage = stage_name(stage)
    base, sep, detail = method.partition(":")
    if stage == "recovery" and base == "ownership_based":
        return (REFERENCE if reference else REFERENCE + "_optimized") + sep + detail
    if stage == "filtering" and base == "filtering":
        return "consecutive_size_qualified" + sep + detail
    names = METHODS.get(stage, {})
    return next((old for old, new in names.items() if new == base), base) + sep + detail


def translate_config(data, *, canonical=False):
    data = deepcopy(dict(data))
    if "gates" in data:
        if "filtering" in data:
            raise ValueError("Specify either filtering or its legacy alias gates")
        data["filtering"] = data.pop("gates")
    filtering = data.get("filtering")
    if isinstance(filtering, dict):
        if not canonical:
            filtering.setdefault("method", "consecutive_size_qualified")
        persistence = filtering.get("persistence")
        if isinstance(persistence, dict):
            if canonical and persistence.get("method") == "consecutive_size_qualified":
                persistence.pop("method")
            elif not canonical:
                persistence.setdefault("method", "consecutive_size_qualified")
    for stage in METHODS:
        section = data.get(stage)
        if not isinstance(section, dict) or not isinstance(section.get("method"), str):
            continue
        method = section["method"]
        if stage == "recovery":
            variant = section.pop("implementation", None)
            if variant is not None and (method != "ownership_based" or variant not in ("reference", "optimized")):
                raise ValueError("recovery.implementation requires ownership_based and reference or optimized")
            if canonical and (method == REFERENCE or variant == "reference"):
                section["implementation"] = "reference"
        else:
            variant = None
        section["method"] = (canonical_method(stage, method) if canonical
                             else execution_method(stage, method, reference=variant == "reference"))
    execution = data.get("execution")
    if isinstance(execution, dict):
        for key in ("until", "input_stage"):
            if key in execution:
                execution[key] = stage_name(execution[key])
    return data


def stage_statuses(manifest):
    return {stage_name(key): status for key, status in manifest["stages"].items()}


def stage_provenance_names(provenance):
    result = dict(provenance)
    if "input_stage" in result:
        result["input_stage"] = stage_name(result["input_stage"])
    return result
