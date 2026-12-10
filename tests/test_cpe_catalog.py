from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import pytest
from cme_pipeline.stages.catalog.continuous_catalog import evaluation_views, observation_geometry
from cme_pipeline.stages.catalog.cme_catalog import build_cme_catalog


def test_catalog_frame_radius():
    manifest = pd.DataFrame({"pair_index": [1, 2, 3],
                             "end_time": ["2010-12-11T23:30:00", "2010-12-12T00:00:00",
                                          "2010-12-12T00:30:00"]})
    geom = NS(rsun_px=2., pa_raster=np.array([[0., 90.]]),
              radius_raster=np.array([[4., 8.]]))
    track = NS(manifest_df=manifest, geometry=geom)
    size = NS(birth_gate_output=NS(association_output=NS(tracking_output=track)),
              admitted_family_ids=["FAM_T01"],
              family_summary_df=pd.DataFrame({"family_id": ["FAM_T01"]}))
    seg = NS(size_gate_output=size,
             family_pixel_masks={"FAM_T01": np.ones((3, 1, 2), bool)})
    events, frames = build_cme_catalog(seg, rsun_by_frame=[2., 1.6, 4/3])
    assert frames.front_rsun.tolist() == pytest.approx([4., 5., 6.])
    assert events.iloc[0].plane_of_sky_speed_km_s == pytest.approx(695700/1800)
    _, old = build_cme_catalog(seg)
    assert old.front_rsun.tolist() == [4., 4., 4.]
    with pytest.raises(ValueError, match="solar radius"):
        build_cme_catalog(seg, rsun_by_frame=[2., 0., 2.])


def test_period_views():
    events = pd.DataFrame({"event_id": ["a", "b"], "family_id": ["FAM_T01", "FAM_T02"],
        "first_observed_time": ["2010-12-11T23:00:00", "2010-12-11T22:00:00"],
        "last_observed_time": ["2010-12-12T00:00:00", "2010-12-11T22:00:00"]})
    frames = pd.DataFrame({"event_id": ["a", "a", "b"],
        "timestamp": ["2010-12-11T23:00:00", "2010-12-12T00:00:00", "2010-12-11T22:00:00"]})
    manifest = pd.DataFrame({"pair_index": [1, 2, 3], "usable_detection": [True, True, True]})
    states = pd.DataFrame({"track_id": [2, 1, 1], "pair_index": [1, 2, 3]})
    full, ev, fr = evaluation_views(events, frames, manifest, states, "20101212", "20101212")
    assert len(full) == 2
    assert ev.event_id.tolist() == ["a"]
    assert fr.timestamp.tolist() == ["2010-12-12T00:00:00"]
    assert bool(ev.iloc[0].first_mask_before_evaluation)
    assert bool(ev.iloc[0].potential_right_censoring)
    assert bool(full.iloc[1].potential_left_censoring)


def test_observation_geometry(tmp_path):
    from astropy.io import fits
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ["HPLN-TAN", "HPLT-TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.cdelt = [0.03, 0.03]
    stamps = ["2010-12-12T00:00:00", "2010-12-12T00:30:00"]
    files = []
    for i, radius in enumerate([950., 960.]):
        p = tmp_path / f"{i}.fts"
        h = fits.Header({"RSUN": radius, "DATE-OBS": stamps[i]})
        fits.PrimaryHDU(np.zeros((2,2)), header=h).writeto(p)
        files.append(str(p))
    manifest = pd.DataFrame({"pair_index": [1,2], "end_time": stamps, "end_file": files})
    result = observation_geometry(manifest, NS(wcs_header_str=w.to_header().tostring(sep="\n")))
    assert result.rsun_px.tolist() == pytest.approx(np.array([950.,960.])/108.)
    assert result.source_sha256.str.len().eq(64).all()
