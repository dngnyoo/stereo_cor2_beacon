"""Configuration models for CME Pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from cme_pipeline.utils.io import load_yaml, save_yaml


@dataclass
class DetectionConfig:
    method: str = "c0"
    denoiser: str = "gaussian"
    floor_mode: str = "frame_median"
    absolute_p04_floor: Optional[float] = None
    outer_floor_k: float = 0.0
    outer_floor_inner_px: float = 88.0
    outer_floor_outer_px: float = 116.0


@dataclass
class GeometryConfig:
    # Required for live pixel-to-R_sun CME catalog conversion unless FITS geometry is resolved.
    rsun_px: Optional[float] = None


@dataclass
class TrackingConfig:
    method: str = "e1"
    parameters: Dict[str, Any] = field(default_factory=dict)
    alpha: float = 0.00
    patch_size: int = 4
    min_track_duration_pairs: int = 1
    max_cadence_gap_sec: float = 4500.0
    direction_threshold_deg: float = 30.0
    use_birth_direction: bool = False
    lock_consecutive_frames: int = 2
    max_direction_deviation_deg: float = 45.0
    outward_gate_enabled: bool = False
    outward_gate_tolerance_px: float = 4.0
    min_pa_width_deg: float = 8.0
    terminate_on_qc: bool = False

    def __post_init__(self) -> None:
        if self.parameters is None:
            self.parameters = {}
        elif not isinstance(self.parameters, dict):
            raise ValueError(f"tracking.parameters must be a dict, got {type(self.parameters).__name__}")
        # Copy so mutations stay isolated per instance
        self.parameters = dict(self.parameters)
        # Synchronize flat fields if provided inside parameters
        known_fields = {
            "alpha", "patch_size", "min_track_duration_pairs", "max_cadence_gap_sec",
            "direction_threshold_deg", "use_birth_direction", "lock_consecutive_frames",
            "max_direction_deviation_deg", "outward_gate_enabled", "outward_gate_tolerance_px",
            "min_pa_width_deg", "terminate_on_qc",
        }
        for k, val in self.parameters.items():
            if k in known_fields:
                setattr(self, k, val)


@dataclass
class RecoveryConfig:
    method: str = "signed_dynamic_pa_a5b_ownership"
    radial_window_px: float = 13.35
    pa_margin_deg: float = 5.0
    gaussian_sigma: float = 1.0
    min_pa_width_deg: Optional[float] = None


@dataclass
class AssociationConfig:
    method: str = "pure_do"
    parameters: Dict[str, Any] = field(default_factory=dict)
    do_threshold: float = 0.05
    prevent_auto_merger: bool = True
    direction_threshold_deg: float = 45.0
    use_birth_direction: bool = False
    enforce_anchor_separation: bool = True

    def __post_init__(self) -> None:
        if self.parameters is None:
            self.parameters = {}
        elif not isinstance(self.parameters, dict):
            raise ValueError(f"association.parameters must be a dict, got {type(self.parameters).__name__}")
        self.parameters = dict(self.parameters)
        for k, val in self.parameters.items():
            if hasattr(self, k) and k != "parameters":
                setattr(self, k, val)


@dataclass
class BirthGateConfig:
    max_birth_radius_px: float = 30.0


@dataclass
class PreSizeGateConfig:
    enabled: bool = False
    connectivity: int = 8
    min_component_patches: int = 2


@dataclass
class SizeGateConfig:
    min_detected_patches: int = 5
    min_observed_pairs: int = 1
    size_qualified_persistence: bool = False
    consecutive_size_qualified: bool = False


@dataclass
class SegmentationConfig:
    method: str = "island_first"
    min_island_area_px: int = 16
    max_hole_fill_px: int = 16
    occulter_r_min_px: float = 22.0
    fov_r_max_px: float = 122.5


@dataclass
class ProductsConfig:
    catalog: bool = True
    visualization: bool = True
    animation: bool = True


@dataclass
class ValidationConfig:
    catalogs: List[str] = field(
        default_factory=lambda: ["SEEDS", "CACTus", "MVCC", "Göttingen"]
    )
    compare_baseline: bool = True


@dataclass
class PipelineConfig:
    run_name: str = "baseline_rule_b"
    date_str: int = 20101212
    repo_root: str = "."
    output_base_dir: str = "runs"
    cache_enabled: bool = True
    force_rerun: bool = False
    from_stage: Optional[str] = None
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)
    association: AssociationConfig = field(default_factory=AssociationConfig)
    birth_gate: BirthGateConfig = field(default_factory=BirthGateConfig)
    pre_size_gate: PreSizeGateConfig = field(default_factory=PreSizeGateConfig)
    size_gate: SizeGateConfig = field(default_factory=SizeGateConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    products: ProductsConfig = field(default_factory=ProductsConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> PipelineConfig:
        """Instantiates PipelineConfig from nested dictionary with strict key validation."""
        cfg = cls()
        for k, v in d.items():
            if k == "detection" and isinstance(v, dict):
                cfg.detection = DetectionConfig(**v)
            elif k == "geometry" and isinstance(v, dict):
                cfg.geometry = GeometryConfig(**v)
            elif k == "tracking" and isinstance(v, dict):
                params = v.get("parameters") or {}
                if not isinstance(params, dict):
                    raise ValueError(f"tracking.parameters must be a dict, got {type(params).__name__}")
                for pk, pval in params.items():
                    if pk in v and pk != "parameters" and v[pk] != pval:
                        raise ValueError(
                            f"Conflicting values for tracking parameter '{pk}': "
                            f"top-level={v[pk]!r} vs parameters={pval!r}"
                        )
                cfg.tracking = TrackingConfig(**v)
            elif k == "recovery" and isinstance(v, dict):
                cfg.recovery = RecoveryConfig(**v)
            elif k == "association" and isinstance(v, dict):
                params = v.get("parameters") or {}
                if not isinstance(params, dict):
                    raise ValueError(f"association.parameters must be a dict, got {type(params).__name__}")
                for pk, pval in params.items():
                    if pk in v and pk != "parameters" and v[pk] != pval:
                        raise ValueError(
                            f"Conflicting values for association parameter '{pk}': "
                            f"top-level={v[pk]!r} vs parameters={pval!r}"
                        )
                cfg.association = AssociationConfig(**v)
            elif k == "birth_gate" and isinstance(v, dict):
                cfg.birth_gate = BirthGateConfig(**v)
            elif k == "pre_size_gate" and isinstance(v, dict):
                cfg.pre_size_gate = PreSizeGateConfig(**v)
            elif k == "size_gate" and isinstance(v, dict):
                cfg.size_gate = SizeGateConfig(**v)
            elif k == "segmentation" and isinstance(v, dict):
                cfg.segmentation = SegmentationConfig(**v)
            elif k == "products" and isinstance(v, dict):
                cfg.products = ProductsConfig(**v)
            elif k == "validation" and isinstance(v, dict):
                cfg.validation = ValidationConfig(**v)
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
            else:
                raise ValueError(f"Unsupported top-level PipelineConfig key: '{k}'")
        return cfg

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> PipelineConfig:
        """Loads PipelineConfig from a YAML file."""
        d = load_yaml(path)
        return cls.from_dict(d)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes PipelineConfig to a dictionary."""
        return asdict(self)

    def to_yaml(self, path: Union[str, Path]) -> None:
        """Saves PipelineConfig to a YAML file."""
        save_yaml(self.to_dict(), path)

