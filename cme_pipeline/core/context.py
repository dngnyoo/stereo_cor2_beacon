"""Execution context for CME Pipeline."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

from cme_pipeline.core.config import PipelineConfig


class PipelineContext:
    """Manages filesystem layout, caching, logging, and shared execution state."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        write_legacy_stage_outputs: bool = True,
    ):
        self.config = config
        self.write_legacy_stage_outputs = write_legacy_stage_outputs
        self.repo_root = Path(config.repo_root).resolve()
        
        # Setup run directories
        self.run_dir = (self.repo_root / config.output_base_dir / config.run_name).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Preserve the historical eager layout for legacy workflows.
        # Canonical stage contexts create directories only when accessed.
        if self.write_legacy_stage_outputs:
            for name in (
                "stages", "tables", "arrays",
                "visualizations", ".cache",
            ):
                self._directory(name)

        # Setup logger
        self.logger = self._setup_logger()

        # Cache manager initialized lazily/externally
        self._cache = None

    def _directory(self, name: str) -> Path:
        path = self.run_dir / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def stages_dir(self) -> Path:
        return self._directory("stages")

    @property
    def tables_dir(self) -> Path:
        return self._directory("tables")

    @property
    def arrays_dir(self) -> Path:
        return self._directory("arrays")

    @property
    def visualizations_dir(self) -> Path:
        return self._directory("visualizations")

    @property
    def cache_dir(self) -> Path:
        return self._directory(".cache")

    @property
    def cache(self) -> Any:
        if self._cache is None:
            from cme_pipeline.core.cache import StageCache
            self._cache = StageCache(self.cache_dir, self.logger)
        return self._cache

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"cme_pipeline.{self.config.run_name}")
        logger.setLevel(logging.INFO)
        logger.propagate = False

        if not logger.handlers:
            fmt = logging.Formatter(
                "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
            )

            # Console handler
            ch = logging.StreamHandler(sys.stdout)
            ch.setFormatter(fmt)
            logger.addHandler(ch)

            # File handler
            log_file = self.run_dir / "pipeline.log"
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)

        return logger

    def info(self, msg: str) -> None:
        self.logger.info(msg)

    def warning(self, msg: str) -> None:
        self.logger.warning(msg)

    def error(self, msg: str) -> None:
        self.logger.error(msg)

