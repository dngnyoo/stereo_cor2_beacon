"""Check Stage 07 panel layout and integer-centered pixel registration."""
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cme_pipeline.diagnostics import family_stage_diagnostics as diag


def test_segmentation_overlay_alignment(monkeypatch, tmp_path):
    shape = (1, 256, 256)
    rd = np.zeros(shape, dtype=np.float32)
    rd[0, 70, 110] = 450
    valid = np.ones(shape, dtype=bool)
    mask = np.zeros(shape, dtype=bool)
    mask[0, 70, 110] = True
    manifest = pd.DataFrame({"pair_index": [1], "end_time": ["2010-12-12T00:30:00"]})
    owners = np.zeros((1, 64, 64), dtype=int)
    states = pd.DataFrame(columns=["pair_index", "track_id", "state"])
    decisions = pd.DataFrame({
        "family_id": ["FAM_T01"], "status": ["ADMITTED"], "max_detected_patches": [1],
    })
    rasters = {"patch_pa": np.zeros((64, 64)), "patch_rad": np.zeros((64, 64))}
    monkeypatch.setattr(diag, "_load", lambda *args: (
        manifest, rd, valid, owners, states, decisions, rasters,
        (126.6, 127.5), {"FAM_T01": mask}))
    monkeypatch.setattr(diag, "_frame_tracks", lambda *args: [])
    seen = []

    def inspect_save(fig, *args, **kwargs):
        axes = fig.axes[:3]
        assert len(axes) == 3
        assert [len(ax.images) for ax in axes] == [1, 1, 2]
        for ax in axes:
            assert np.allclose(ax.get_xlim(), [-.5, 255.5])
            assert np.allclose(ax.get_ylim(), [-.5, 255.5])
            for image in ax.images:
                assert np.allclose(image.get_extent(), [-.5, 255.5, -.5, 255.5])
                assert image.origin == "lower"
        assert np.array_equal(axes[0].images[0].get_array(), rd[0])
        assert np.array_equal(axes[2].images[0].get_array(), rd[0])
        for ax in axes[1:]:
            overlay = np.asarray(ax.images[-1].get_array())
            assert np.array_equal(overlay[:, :, 3] > 0, mask[0])
            assert ax.texts[0].get_position() == (110., 70.)
            points = ax.collections[0].get_paths()[0].vertices
            assert np.allclose(points.min(axis=0), [109.5, 69.5])
            assert np.allclose(points.max(axis=0), [110.5, 70.5])
        seen.append(True)

    monkeypatch.setattr(plt.Figure, "savefig", inspect_save)
    cfg = SimpleNamespace(data={"experiment": {"date": "20101212"}})
    paths = diag.render_stage(cfg, "segmentation", tmp_path, tmp_path / "viz", "all")
    assert len(paths) == 1
    assert seen == [True]
