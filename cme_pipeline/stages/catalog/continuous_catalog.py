"""Continuous catalog geometry and evaluation views; no upstream recomputation."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy import units as u
from cme_pipeline.core.run_layout import _hash_file
from cme_pipeline.stages.preprocessing.cadence_selection import parse_timestamp


def observation_geometry(manifest, geometry):
    """Use end-observation RSUN (arcsec) on the actual common north-up grid.

    The canonical radial raster is in pixel units; require an effectively
    isotropic grid rather than silently choosing one axis of an anisotropic WCS.
    """
    wcs = WCS(fits.Header.fromstring(geometry.wcs_header_str, sep="\n")).celestial
    scales = np.array([(v * u.Unit(unit)).to_value(u.arcsec)
                       for v, unit in zip(proj_plane_pixel_scales(wcs), wcs.wcs.cunit)])
    if scales.shape != (2,) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Invalid target WCS scale")
    if not np.isclose(scales[0], scales[1], rtol=1e-5, atol=0):
        raise ValueError("Anisotropic target WCS: scalar solar radius is not valid")
    scale = float(scales.mean())
    rows = []
    for row in manifest.itertuples(index=False):
        path = Path(row.end_file)
        header = fits.getheader(path)
        if abs((parse_timestamp(str(header["DATE-OBS"])) -
                parse_timestamp(str(row.end_time))).total_seconds()) > 1:
            raise ValueError(f"End FITS timestamp mismatch: {path}")
        angular = float(header["RSUN"])
        if not np.isfinite(angular) or angular <= 0:
            raise ValueError(f"Invalid FITS RSUN: {path}")
        rows.append(dict(pair_index=int(row.pair_index), end_time=row.end_time,
                         end_file=str(path), source_sha256=_hash_file(path),
                         rsun_arcsec=angular, target_arcsec_per_pixel=scale,
                         rsun_px=angular / scale))
    return pd.DataFrame(rows)


def evaluation_views(events, frames, manifest, track_states, start, end):
    """Keep full-history event estimates; restrict evaluation frame rows.

    Boundary flags describe observed support, not a known physical onset/end.
    A track reaching the final usable observation may be right-censored.
    """
    days = pd.to_datetime(frames.timestamp, utc=True, format="mixed").dt.strftime("%Y%m%d")
    selected = frames.loc[days.between(start, end)].copy()
    observed = events.copy()
    observed["evaluation_frames"] = observed.event_id.map(selected.groupby("event_id").size()).fillna(0).astype(int)
    first = pd.to_datetime(observed.first_observed_time, utc=True, format="mixed").dt.strftime("%Y%m%d")
    last = pd.to_datetime(observed.last_observed_time, utc=True, format="mixed").dt.strftime("%Y%m%d")
    observed["first_mask_before_evaluation"] = first.lt(start)
    observed["last_mask_after_evaluation"] = last.gt(end)
    usable = manifest.loc[manifest.usable_detection.astype(str).str.lower().eq("true"), "pair_index"]
    first_usable = usable.min()
    last_usable = usable.max()
    states = track_states.groupby("track_id").pair_index.agg(["min", "max"])
    ids = observed.family_id.str.extract(r"^FAM_T(\d+)$", expand=False)
    if ids.isna().any():
        raise ValueError("Period boundary flags require identity families")
    ids = ids.astype(int)
    observed["track_touches_first_usable"] = ids.map(states["min"]).eq(first_usable)
    observed["track_touches_last_usable"] = ids.map(states["max"]).eq(last_usable)
    observed["potential_left_censoring"] = observed.track_touches_first_usable
    observed["potential_right_censoring"] = observed.track_touches_last_usable
    evaluation = observed.loc[observed.evaluation_frames.gt(0)].copy()
    return observed, evaluation, selected
