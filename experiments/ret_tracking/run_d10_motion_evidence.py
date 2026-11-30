"""Compare angular evidence from immutable D8 volumes and archived D9 R1 paths."""
import argparse
import json
import resource
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d9_spatiotemporal_ridges as d9
from experiments.ret_tracking.d10_motion_masks import MODES, masks, regions
from experiments.ret_tracking.run_d6h_height_gaussian import height_peaks
from experiments.ret_tracking.run_d6n_raw_angular_peak_detection import smooth_profile
from experiments.ret_tracking.render_d10_motion_evidence import figures

OUT = d9.OUT.parent / "ret_d10_motion_supported_angular_evidence"
DAYS = ("20101212", "20240503", "20240510")
HEIGHTS = (2., 1.5, 5.)
D9 = d9.OUT / "v01"


def write(root, name, table):
    path = root / f"{name}.csv"
    table.to_csv(path, mode="a", header=not path.exists(), index=False)


def qualified_paths(summary, points, pair, time, p, valid, accepted, segment):
    table = points.merge(summary[["path_id", "setting", "n", "pa", "start_frame", "end_frame"]],
                         on="path_id", suffixes=("", "_summary"), validate="many_to_one")
    result = {h: [] for h in HEIGHTS}
    rounded_one_bin = {h: 0 for h in HEIGHTS}
    for path_id, rows in table.groupby("path_id", sort=False):
        f = rows.frame.to_numpy()
        b = rows.radial_bin.to_numpy()
        pa = int(rows.pa.iloc[0])
        assert len(f) == rows.n.iloc[0] and f[0] == rows.start_frame.iloc[0] and f[-1] == rows.end_frame.iloc[0]
        assert np.all(np.diff(f) == 1) and np.all(np.diff(b) >= 0)
        assert np.all(rows.pa_summary == pa) and np.all(accepted[f]) and segment[f[0]] == segment[f[-1]]
        np.testing.assert_array_equal(pair[f], rows.pair)
        np.testing.assert_array_equal(time[f], pd.to_datetime(rows.timestamp, utc=True).to_numpy(dtype="datetime64[ns]"))
        assert valid[f, pa, b].all()
        np.testing.assert_array_equal(p[f, pa, b], rows.evidence.to_numpy(dtype=p.dtype))
        height = rows.setting.iloc[0]
        if b[-1]-b[0] > 1:
            result[height].append((path_id, pa, f, b))
        else:
            assert b[-1]-b[0] == 1
            rounded_one_bin[height] += 1
    assert sum(map(len, result.values())) + sum(rounded_one_bin.values()) == len(summary)
    return result, rounded_one_bin


def metrics(root, meta, label, valid_mask, actual, p, angular0, st0, stvalid, patch, patch_available, radius, owners):
    n, npa, _ = p.shape
    mass = np.where(actual, p, 0).sum(axis=-1, dtype=float)
    angular = np.where(valid_mask.any(axis=-1), mass, np.nan)
    radial = regions(actual, radius)
    pa = np.arange(npa)
    current = actual & patch
    st_supported = actual & stvalid
    usable = valid_mask.any(axis=(1, 2))
    keys = dict(frame=np.repeat(meta["frame"], npa), pa=np.tile(pa, n))
    write(root, "radial_region_diagnostics", pd.DataFrame(dict(
        date=meta["date"], **label, **keys, evidence=angular.ravel(),
        patch_mass=np.where(patch_available[:, None], np.where(current, p, 0).sum(axis=2), np.nan).ravel(),
        st0_mass=np.where(st_supported.any(axis=2), np.where(st_supported, st0, 0).sum(axis=2), np.nan).ravel(),
        **{k: v.ravel() for k, v in radial.items()})))
    write(root, "angular_evidence_comparison", pd.DataFrame(dict(
        date=meta["date"], **label, **keys, pair=np.repeat(meta["pair"], npa),
        evidence=angular.ravel(), original=angular0.ravel())))
    total = np.where(usable, mass.sum(axis=1), np.nan)
    baseline = np.nansum(angular0, axis=1)
    bin_count = radial["bins"]
    pa_count = (bin_count > 0).sum(axis=1)
    shared = (actual & np.roll(actual, -1, axis=1)).sum(axis=(1, 2))
    write(root, "evidence_retention_by_frame", pd.DataFrame(dict(
        **meta, **label, original=baseline, mass=total, fraction=ratio(total, baseline),
        voxels=bin_count.sum(axis=1), pa_bins=pa_count,
        extent_deg=[circular_extent(row > 0) for row in bin_count],
        adjacent_exact_bin_fraction=ratio(shared, bin_count.sum(axis=1)),
        maximum=np.where(usable, np.max(mass, axis=1), np.nan))))
    write(root, "current_observation_support", pd.DataFrame(dict(
        **meta, **label, patch_available=patch_available, ret_mass=total,
        patch_mass=np.where(patch_available, np.where(current, p, 0).sum(axis=(1, 2), dtype=float), np.nan),
        patch_voxels=np.where(patch_available, current.sum(axis=(1, 2)), np.nan),
        ret_voxels_without_patch=np.where(patch_available, (actual & ~patch).sum(axis=(1, 2)), np.nan),
        st0_mass=np.where(st_supported.any(axis=(1, 2)), np.where(st_supported, st0, 0).sum(axis=(1, 2), dtype=float), np.nan),
        st0_valid_voxels=st_supported.sum(axis=(1, 2)),
        st0_positive_voxels=(st_supported & (st0 > 0)).sum(axis=(1, 2)))))
    for ref, ids in {"outer T7/T8": (7, 8), "trailing T9": (9,), "nearby T10": (10,)}.items() if meta["date"] == DAYS[0] else ():
        source = np.isin(owners, ids) & valid_mask
        overlap = source & actual
        original = np.where(source, p, 0).sum(axis=(1, 2), dtype=float)
        kept = np.where(overlap, p, 0).sum(axis=(1, 2), dtype=float)
        write(root, "reference_evidence_retention", pd.DataFrame(dict(
            **meta, **label, structure=ref, reference_mass=original, kept_mass=kept, fraction=ratio(kept, original),
            reference_voxels=(source & (p > 0)).sum(axis=(1, 2)), kept_voxels=overlap.sum(axis=(1, 2)))))
    return angular


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(b), np.nan), where=np.asarray(b) > 0)


def circular_extent(active):
    ids = np.flatnonzero(active)
    return 361-int(np.diff(np.r_[ids, ids[0]+360]).max()) if len(ids) else 0


def peaks(root, meta, label, angular):
    records = []
    for i, y in enumerate(angular):
        if not np.isfinite(y).any():
            continue
        smooth = smooth_profile(y)
        for kind, profile, height, sep in (("raw", y, 0, False), ("smooth15", smooth, 0, True),
                                            ("height10", smooth, 10, True), ("height30", smooth, 30, True)):
            ids = height_peaks(y, profile, height, distance=sep)
            records.append(dict(date=meta["date"], pair=meta["pair"][i], frame=i, **label,
                                kind=kind, count=len(ids), pa=json.dumps(ids.tolist()),
                                heights=json.dumps(profile[ids].tolist()), raw_heights=json.dumps(y[ids].tolist())))
    write(root, "angular_peak_comparison", pd.DataFrame(records))


def boundary(root, meta, valid, paths):
    records = []
    edge = valid.shape[-1]-1-valid[..., ::-1].argmax(axis=-1)
    for h, collection in paths.items():
        for pid, pa, f, b in collection:
            distance = edge[f, pa]-b
            for k in np.flatnonzero(distance <= 1):
                i = f[k]
                if k and distance[k] == distance[k-1] == 0:
                    status = "repeated outer bin"
                elif distance[k] == 0:
                    status = "outer valid bin"
                else:
                    status = "adjacent to outer bin"
                end = k == len(f)-1
                records.append(dict(date=meta["date"], height=h, path_id=pid, pair=meta["pair"][i], pa=pa,
                                    radial_bin=b[k], outer_valid_bin=edge[i, pa], status=status, path_ends=end,
                                    next_pair=meta["pair"][i+1] if i+1 < len(edge) else None,
                                    disappearance_near_edge=end and i+1 < len(edge) and meta["accepted"][i+1] and not meta["gap"][i+1]))
    fields = "date height path_id pair pa radial_bin outer_valid_bin status path_ends next_pair disappearance_near_edge".split()
    write(root, "boundary_support_diagnostics", pd.DataFrame(records, columns=fields))


def real(root, day, summary, points):
    volfile = d9.BASE/day/"evidence_volume.npz"
    with np.load(volfile) as a:
        z = dict(a)
    p, v, r, pair, ns = (z[k] for k in ("evidence", "spatial_valid", "radius_px", "pair_index", "timestamp_ns"))
    time = ns.astype("datetime64[ns]")
    qc = z["qc"]
    data = d9.Inputs(day)
    st = d9.load_st0_volume(day)
    ref_audit = pd.read_csv(d9.BASE/"volume_input_audit.csv").query("date==@num", local_dict={"num": int(day)})
    gap = ref_audit.gap_over_1_5_median.to_numpy(bool)
    accepted = z["observation_available"] & ~z["qc_excluded"]
    segment = np.full(len(pair), -1)
    for j, frames in enumerate(d9.segments(ns/1e9, z["observation_available"], z["qc_excluded"], gap)):
        segment[frames] = j
    np.testing.assert_array_equal(time, data.times.to_numpy(dtype="datetime64[ns]"))
    np.testing.assert_array_equal(time, pd.to_datetime(st["ts_str"], utc=True).to_numpy(dtype="datetime64[ns]"))
    np.testing.assert_array_equal(r, st["r_px"])
    np.testing.assert_array_equal(pair, data.manifest.pair_index)
    np.testing.assert_array_equal(qc, data.qc.status.to_numpy(str))
    sy, sx = d9.polar_patch_addresses(r, data.geometry.sx, data.geometry.sy)
    patch = (data.states[:, sy, sx] == 1)
    patch_available = (qc == "VALID") & accepted
    owners = data.owners[1][:, sy, sx]
    st0, stvalid = st["vol_ev"].transpose(0,2,1), st["vol_val"].transpose(0,2,1)
    angular0 = d9.d8.projections(p, v)[0][0]
    np.testing.assert_array_equal(angular0, z["radial_sum"])
    np.testing.assert_array_equal(angular0, np.load(d9.d8.D6/day/"angular_profiles.npy")[:, 1])
    paths, rounded_one_bin = qualified_paths(summary, points, pair, time, p, v, accepted, segment)
    write(root, "archive_qualification", pd.DataFrame([
        dict(date=day, height=h, eligible=len(paths[h]), archive_one_bin_overflags=rounded_one_bin[h])
        for h in HEIGHTS]))
    meta = dict(date=day, frame=np.arange(len(p)), pair=pair, timestamp=pd.to_datetime(time, utc=True),
                qc=qc, subset=[data.subset(i) for i in range(len(pair))], accepted=accepted, gap=gap)
    write(root, "input_audit", pd.DataFrame(dict(**meta, observation_available=z["observation_available"],
          qc_excluded=z["qc_excluded"], valid_voxels=v.sum(axis=(1,2)), patch_available=patch_available,
          segment=segment, d8_exact=True, d6b_exact=True, evidence_source=str(volfile))))
    original = v & (p > 0)
    valid_analysis = v & accepted[:, None, None]
    m0 = dict(height=0, timing="original", mode="M0")
    args = (p, angular0, st0, stvalid, patch, patch_available, r, owners)
    metrics(root, meta, m0, v, original, *args)
    peaks(root, meta, m0, angular0)
    boundary(root, meta, valid_analysis, paths)
    saved, primary = {}, None
    for h, collection in paths.items():
        result, delays, basins = masks(p, v, collection, patch, patch_available)
        assert not np.any(result[1] & ~result[0])
        saved[f"mask_h{h:g}"] = np.packbits(result, axis=-1)
        rows = [dict(date=day, height=h, path_id=pid, pa=pa, start_pair=pair[i],
                     confirmed_pair=pair[j], delay_s=(ns[j]-ns[i])/1e9, preconfirmation_observations=k)
                for pid, pa, i, j, k in delays]
        write(root, "causal_support_diagnostics", pd.DataFrame(rows))
        write(root, "basin_boundaries", pd.DataFrame(
              [(day, h, pair[i], pa, b, *vals) for (i,pa,b), vals in basins.items()],
              columns="date height pair pa ridge_bin lower upper inner_stop outer_stop ambiguous".split()))
        for timing, group in zip(("retrospective", "causal"), result):
            for mode, actual in zip(MODES, group):
                usable = valid_analysis if not mode.startswith("M3") else valid_analysis & patch_available[:, None, None]
                label = dict(height=h, timing=timing, mode=mode)
                angular = metrics(root, meta, label, usable, actual, *args)
                peaks(root, meta, label, angular)
        if h == 2:
            primary = result
    folder = root/day
    folder.mkdir()
    np.savez_compressed(folder/"motion_supported_evidence.npz", **saved, shape=p.shape,
                        modes=MODES, timings=("retrospective","causal"), pair=pair, timestamp_ns=ns,
                        patch_available=patch_available, source=str(volfile), pa_deg=z["pa_deg"], radius_px=r)
    figures(folder, day, data, z, primary, patch, patch_available, owners, paths[2.])


def synthetic(root):
    rows = []
    kinds = ("constant", "accelerating", "slow repeated bins", "outer trailing", "stationary", "inward",
             "noise", "weak near strong", "temporary missing", "long gap", "sequential distinct",
             "persistent tails", "multiple angular peaks", "nearby independent PA", "same PA overlap")
    for kind in kinds:
        angular_cases = ("multiple angular peaks", "nearby independent PA", "same PA overlap")
        time, radius, evidence, tracks, available = d9.synth_scene(
            "outer trailing" if kind == "same PA overlap" else "constant" if kind in angular_cases else kind)
        npa = 360 if kind in angular_cases[:2] else 1
        p = np.zeros((len(time), npa, len(radius)))
        if npa == 1:
            p[:, 0] = evidence
        else:
            for pa in (357, 358, 359, 0, 1, 2, 12, 13, 14):
                offset = 10 if kind == "nearby independent PA" and pa in (12, 13, 14) else 0
                p[:, pa] = np.roll(evidence, offset, axis=-1)
        valid = np.broadcast_to(available[:, None, None], p.shape)
        truth = np.zeros_like(valid)
        component_masks = []
        for center, amplitude in tracks:
            obj = np.zeros_like(valid)
            for pa in np.flatnonzero(p.any(axis=(0, 2))):
                offset = 10 if kind == "nearby independent PA" and pa in (12, 13, 14) else 0
                obj[:, pa] = (abs(radius-center[:, None]-offset) <= 2) & (amplitude[:, None] > 0)
            component_masks.append(obj & valid)
            if kind not in ("stationary", "inward"):
                truth |= obj & valid
        current = truth.copy()
        current[1::3] = False  # Known intermittent current detections for this control.
        gap = np.r_[False, np.diff(time) > 1.5*np.median(np.diff(time))]
        parts = list(d9.segments(time, available, np.zeros(len(time), bool), gap))
        for height in HEIGHTS:
            paths = []
            for pa in np.flatnonzero(p.any(axis=(0, 2))):
                candidates = {i: [(b, p[i, pa, b]) for b in d9.radial_peaks(p[i, pa], valid[i, pa])
                                  if p[i, pa, b] >= height] for i in range(len(time))}
                for segment in parts:
                    for points, _ in d9.sequential(candidates, segment, radius, time, 8., 2000.):
                        f, b = np.asarray(points).T
                        paths.append((len(paths), int(pa), f, b))
            out, delays, _ = masks(p, valid, paths, current, available)
            duplicate, _, _ = masks(p, valid, paths + paths, current, available)
            np.testing.assert_array_equal(out, duplicate)
            for timing, variants in zip(("retrospective", "causal"), out):
                for mode, active in zip(MODES, variants):
                    kept = p[active].sum()
                    truth_mass = p[truth].sum()
                    false_mass = p[valid & ~truth].sum()
                    rows.append(dict(case=kind, height=height, timing=timing, mode=mode,
                        truth_retention=ratio(p[active & truth].sum(), truth_mass),
                        false_retention=ratio(p[active & ~truth].sum(), false_mass),
                        radial_mask_iou=ratio((active & truth).sum(), (active | truth).sum()),
                        component_retention=json.dumps([float(ratio(p[active & obj].sum(), p[obj].sum()))
                                                        for obj in component_masks]),
                        current_patch_fraction=ratio(p[active & current].sum(), kept),
                        median_delay_s=np.median([time[j]-time[i] for _, _, i, j, _ in delays]) if delays else np.nan,
                        gap_bins=regions(active, radius)["gap_bins"].sum(),
                        duplicate_count=0, invalid_support=(active & ~valid).sum()))
    write(root, "synthetic_mask_validation", pd.DataFrame(rows))


def run_stage(root, day):
    progress = root/"run_progress.json"
    if not progress.exists():
        if day != DAYS[0]:
            raise ValueError(f"Start a new run with --date {DAYS[0]}")
        root.mkdir(parents=True)
        mark = perf_counter()
        synthetic(root)
        stages = {"synthetic": perf_counter()-mark}
        print("Synthetic validation complete", flush=True)
    else:
        stages = json.loads(progress.read_text())["stages"]
    next_day = next((item for item in DAYS if item not in stages), None)
    if day != next_day:
        raise ValueError(f"Expected next date {next_day}, received {day}")
    lock = root/f"{day}.started"
    lock.touch(exist_ok=False)
    mark = perf_counter()
    summary = pd.read_csv(D9/"path_summary.csv").query("method=='R1' and n>=3 and outward_over_one_bin")
    selected = summary[summary.date == int(day)]
    points = pd.read_csv(D9/"r1_path_points.csv")
    real(root, day, selected, points[points.path_id.isin(selected.path_id)])
    stages[day] = perf_counter()-mark
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    if progress.exists():
        rss = max(rss, json.loads(progress.read_text())["peak_rss_mib"])
    progress.write_text(json.dumps(dict(stages=stages, peak_rss_mib=rss), indent=2)+"\n")
    print(f"{day} complete in {stages[day]:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--date", choices=DAYS)
    action.add_argument("--assemble", action="store_true")
    args = parser.parse_args()
    root = OUT / args.run_id
    if args.date:
        run_stage(root, args.date)
        return
    start = perf_counter()
    stats = json.loads((root/"run_progress.json").read_text())
    if any(day not in stats["stages"] for day in DAYS):
        raise ValueError("Complete all date stages before assembling")
    with ZipFile(root/"diagnostic_pngs.zip", "x", ZIP_DEFLATED) as archive:
        for filename in sorted(root.glob("*/*.png")):
            archive.write(filename, filename.relative_to(root))
    info = dict(evidence_source=str(d9.BASE), path_source=str(D9), heights=HEIGHTS, modes=MODES,
                timings=["retrospective", "causal"], mask_axis_order="timing,mode,time,PA,packed_radius",
                unpack="np.unpackbits(mask, axis=-1, count=shape[-1]).astype(bool)",
                patch_available="VALID QC and available; polar sampling from original P04",
                nearest_widths=[1, 2, 4], primary_height=2, basin_fallback="ridge center on two edge stops")
    (root/"motion_mask_metadata.json").write_text(json.dumps(info, indent=2)+"\n")
    stats["seconds"] = sum(stats["stages"].values()) + perf_counter()-start
    (root/"runtime.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
