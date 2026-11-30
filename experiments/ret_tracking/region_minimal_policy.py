"""D17 outputs on the shared RET regions runner."""
import hashlib
import json
import resource
import shutil
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import ImageDraw

from experiments.ret_tracking import region_tracking_figures as fig
from experiments.ret_tracking.direct_fuzzy import lattice_labels, membership
from experiments.ret_tracking.d9_outward_ridges import max_step
from experiments.ret_tracking.minimal_fuzzy import LEVELS, eligible, solve, spatial_edges
from experiments.ret_tracking.region_fuzzy_policy import stats
from experiments.ret_tracking.region_tracking_output import (
    MODES, OUT as END_TO_END, inverse_raster, patch_frame, verify_bundle,
)
from experiments.ret_tracking import run_d9_spatiotemporal_ridges as d9

OUT = END_TO_END.parent / "ret_d17_minimal_fuzzy_tracking"
BASELINE = END_TO_END / "v01"
D14 = OUT.parent / "ret_d14_direct_fuzzy_evidence" / "v02"
DAYS = ("20101212", "20240503", "20240510")
COMPARISONS = ("retrospective", "causal", "sensitivity_retrospective", "sensitivity_causal")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(day):
    with np.load(d9.BASE / day / "evidence_volume.npz") as archive:
        z = dict(archive)
    audit = pd.read_csv(BASELINE / day / "input_audit.csv")
    np.testing.assert_array_equal(audit.pair, z["pair_index"])
    ns = z["timestamp_ns"]
    np.testing.assert_array_equal(pd.to_datetime(audit.timestamp, utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64), ns)
    segments = audit.segment.to_numpy()
    np.testing.assert_array_equal(segments >= 0, audit.accepted)
    rsun = json.loads((d9.BASE / "volume_metadata.json").read_text())["days"][day]["rsun_px"]
    steps = np.array([0] + [max_step(z["radius_px"], dt / 1e9, rsun, 2000.)
                            for dt in np.diff(ns)])
    np.testing.assert_array_equal(steps, audit.max_outward_bins)
    valid, active = eligible(z["evidence"], z["spatial_valid"], segments)
    return z, audit, segments, steps, valid, active


def setup(root):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(root)
    sources = ("minimal_fuzzy.py", "region_minimal_policy.py", "region_experiment.py",
               "direct_fuzzy.py", "region_tracking_output.py", "region_tracking_figures.py")
    files = [Path(__file__).with_name(name) for name in sources]
    main = Path(__file__).resolve().parents[3] / "stereo_cor2_clean"
    files.extend(main / name for name in ("cme_pipeline/stages/segmentation/visualization.py",
                                        "cme_pipeline/tracking_comparison.py"))
    files.extend((BASELINE / "artifacts.sha256", BASELINE / "configuration.json",
                  d9.BASE / "volume_metadata.json"))
    rows = []
    for day in DAYS:
        z, audit, segments, steps, _, active = load(day)
        prior = BASELINE / day
        files.extend((d9.BASE / day / "evidence_volume.npz", prior / "input_audit.csv",
                      *(prior / "D13-L" / mode / "ownership.npz" for mode in MODES)))
        files.extend(sorted((D14 / day / "motion_chunks").glob("*.npz")))
        files.extend(D14 / day / name for name in ("connectivity_sweep.csv", "direct_membership_and_regions.npz"))
        vertices = int(active.sum())
        spatial = sum(len(batch[-1]) for p, mask in zip(z["evidence"], active) for batch in spatial_edges(p, mask))
        temporal = sum(int(active[t-1].sum()) * 3 * (steps[t]+1)
                       for t in range(1, len(active)) if segments[t] == segments[t-1] >= 0)
        rows.append(dict(date=day, frames=len(active), vertices=vertices, spatial_candidates=spatial,
                         upper_temporal_candidates=temporal, explicit_16byte_gib=(spatial+temporal)*16/2**30,
                         principal_streamed_buffers_mib=(active.size*30+36*vertices)/2**20))
    cfg = dict(source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               checkpoint=subprocess.check_output(["git", "rev-parse", "ret-d13-end-to-end-verified^{}"], text=True).strip(),
               levels=LEVELS, primary=.3, neighborhood=[5,5], common_positive_pairs=2, max_speed_kms=2000,
               hashes={str(k):sha(k) for k in files})
    (root / "preservation_audit.json").write_text(json.dumps(dict(d13_archive=str(BASELINE),
        verified_sha256_entries=3809, baseline_regressions_passed=40,
        protected_main=subprocess.check_output(["git", "-C", str(main), "rev-parse", "HEAD"], text=True).strip()), indent=2)+"\n")
    (root / "configuration.json").write_text(json.dumps(cfg, indent=2)+"\n")
    pd.DataFrame(rows).to_csv(root / "preflight.csv", index=False)


def parity(day, p, valid, active, segments, steps, folder):
    archive = D14 / day
    parts = []
    for chunk in sorted((archive / "motion_chunks").glob("*.npz")):
        with np.load(chunk) as m:
            parts.append({k: m[k] for k in ("best", "dp", "dr")})
    motion, dp, dr = (np.roll(np.concatenate([part[k] for part in parts]), -1, axis=0)
                      for k in ("best", "dp", "dr"))
    dr[-1] = -1
    index = np.full(p.shape, -1, np.int32)
    index[active] = np.arange(active.sum(), dtype=np.int32)
    mu = membership(p, valid, 1, "rational").astype(np.float32)
    expected = pd.read_csv(archive / "connectivity_sweep.csv")
    rows = []
    with np.load(archive / "direct_membership_and_regions.npz") as archived:
        np.testing.assert_array_equal(np.column_stack(np.nonzero(active)), archived["coordinates"])
        for method, name in ((1, "E4B_overlap"), (2, "E4C_joint")):
            ids, edges = lattice_labels(index, mu, p, dp, dr, motion, segments, steps, .5, method,
                                        np.empty((0, 6), np.float32))
            np.testing.assert_array_equal(ids + 1, archived[name])
            count = len(np.unique(ids))
            row = expected.query("domain == 'positive' and method == @name and level == 0.5").iloc[0]
            assert (edges, count) == (row.edges, row.components)
            rows.append(dict(method=name, level=.5, edges=edges, components=count, exact_archived_labels=True))
    pd.DataFrame(rows).to_csv(folder / "d14_parity.csv", index=False)


def summarize(dest, polar, p, valid, data, pair, ns, segments, rp, rb, grid, merges, scope_reference, polar_detected):
    dest.mkdir(parents=True)
    cart = np.zeros((len(p), 256, 256), np.int32)
    owners = np.zeros_like(data.states, dtype=np.int32)
    ambiguity = np.zeros_like(data.states, dtype=bool)
    detected = data.states == 1
    patches, frames, tracks, refs = [], [], [], []
    no_conflict = np.zeros((256, 256), bool)
    for t in range(len(p)):
        support = grid & data.valid[t] & valid[t, rp, rb]
        cart[t] = np.where(support, polar[t,rp,rb], 0)
        owners[t], rows = patch_frame(cart[t], no_conflict, detected[t], data.valid[t])
        for row in rows:
            row.update(frame=t, pair=pair[t], utc=data.times.iloc[t])
            ambiguity[t,row["patch_row"],row["patch_col"]] = row["status"] == "ambiguity"
        patches.extend(rows)
        use = polar[t] > 0
        ids, inverse, voxel_counts = np.unique(polar[t][use], return_inverse=True, return_counts=True)
        mass = np.bincount(inverse, weights=p[t][use], minlength=len(ids))
        patch_counts = np.bincount(owners[t].ravel(), minlength=int(ids.max(initial=0))+1)[ids]
        tracks.append(pd.DataFrame(dict(frame=t, pair=pair[t], track=ids, voxels=voxel_counts,
                                        mass=mass, assigned_patches=patch_counts)))
        winner = mass.argmax() if len(ids) else None
        frames.append(dict(frame=t, pair=pair[t], utc=data.times.iloc[t], segment=segments[t],
                           subset=data.subset(t), active=len(ids), positive_voxels=int(use.sum()),
                           dominant_id=int(ids[winner]) if winner is not None else 0,
                           dominant_mass=float(mass.max(initial=0)), total_mass=float(mass.sum()),
                           peak_ret=float(p[t][use].max(initial=0)), cartesian_pixels=int(np.count_nonzero(cart[t])),
                           dominant_outside_p04_mass=float(p[t][(polar[t]==ids[winner]) & ~polar_detected[t]].sum(dtype=float)) if winner is not None else 0.,
                           outside_p04_mass=float(p[t][use & ~polar_detected[t]].sum(dtype=float)),
                           assigned_patches=int(np.count_nonzero(owners[t])), detected_patches=int(detected[t].sum()),
                           ambiguous_patches=int(ambiguity[t].sum())))
        if scope_reference is not None:
            for label, numbers in (("outer", (7,8)), ("trailing", (9,)), ("T10", (10,))):
                overlap = use & np.isin(scope_reference[t], numbers)
                if overlap.any():
                    labels, ix = np.unique(polar[t][overlap], return_inverse=True)
                    weights = np.bincount(ix, weights=p[t][overlap])
                    j = weights.argmax()
                    refs.append(dict(frame=t, pair=pair[t], reference=label, dominant=labels[j],
                                     dominant_mass=weights[j], reference_mass=weights.sum(), ids=len(labels)))
    f = pd.DataFrame(frames)
    f["unassigned_patches"] = f.detected_patches - f.assigned_patches
    f["dominant_mass_fraction"] = f.dominant_mass / f.total_mass.replace(0, np.nan)
    f.to_csv(dest/"frame_summary.csv", index=False)
    pd.DataFrame(patches).to_csv(dest/"patch_ownership.csv", index=False)
    if refs:
        pd.DataFrame(refs).to_csv(dest/"reference_overlap.csv", index=False)
    measurements = pd.concat(tracks, ignore_index=True)
    measurements.to_csv(dest/"track_measurements.csv", index=False)
    catalog = measurements.groupby("track").agg(first_frame=("frame","min"), last_frame=("frame","max"),
        observations=("frame","size"), voxels=("voxels","sum"), mass=("mass","sum"),
        patch_instances=("assigned_patches","sum")).reset_index()
    start, end = catalog.first_frame.to_numpy(), catalog.last_frame.to_numpy()
    assert np.array_equal(segments[start], segments[end])
    catalog["first_pair"], catalog["last_pair"] = pair[start], pair[end]
    catalog["duration_s"] = (ns[end]-ns[start])/1e9
    catalog["missing_between"] = end-start+1-catalog.observations
    alias = {b:a for _,a,b,_ in merges}
    final_alias = {}
    for b in sorted(alias):
        final_alias[b] = final_alias.get(alias[b], alias[b])
    catalog["canonical_alias"] = catalog.track.map(final_alias).fillna(catalog.track).astype(np.int32)
    catalog.to_csv(dest/"track_catalog.csv", index=False)
    pd.DataFrame([(t,pair[t],a,b,k) for t,a,b,k in merges],
                 columns=["frame","pair","survivor","absorbed","edge_kind"]).to_csv(dest/"merge_events.csv", index=False)
    assert not np.any((owners > 0) & (~detected | ambiguity))
    assert np.array_equal(polar > 0, valid & (p > 0))
    np.savez_compressed(dest/"ownership.npz", pair=pair, timestamp_ns=ns, polar=polar, cartesian=cart,
                        patch_owners=owners, patch_ambiguity=ambiguity, detected_p04=detected)


def date_outputs(root, day):
    started = perf_counter()
    dest = root / day
    dest.mkdir()
    z, audit, segments, steps, valid, active = load(day)
    p, r, ns, pair = (z[k] for k in ("evidence", "radius_px", "timestamp_ns", "pair_index"))
    audit.to_csv(dest/"input_audit.csv", index=False)
    final, published, merges, counts = solve(p, valid, active, segments, steps)
    pd.DataFrame(counts).assign(pair=pair).to_csv(dest/"edge_counts.csv", index=False)
    parity(day, p, valid, active, segments, steps, dest)
    data = d9.Inputs(day)
    rp, rb, grid = inverse_raster(r, data.geometry.sx, data.geometry.sy)
    py, px = d9.polar_patch_addresses(r, data.geometry.sx, data.geometry.sy)
    ref = data.owners[1][:,py,px] if day == DAYS[0] else None
    for k, level in enumerate(LEVELS):
        for mode, field in zip(MODES, (final[k], published[k])):
            summarize(dest/f"{level:g}"/mode, field, p, valid, data, pair, ns, segments,
                      rp, rb, grid, merges[k] if mode=="causal" else [], ref, data.states[:,py,px]==1)
    stats(dest, started)


def panel_track(rd, owners, ambiguous, detected, scope, name, row):
    im = fig.patch_overlay(rd, detected, owners, ambiguous, scope, True)
    ids, counts = np.unique(owners[owners > 0], return_counts=True)
    top = np.argsort(-counts, kind="stable")[:4]
    tile = fig.panel(im, f"{name} | IDs {row.active:,} | P04 {row.assigned_patches}/{row.detected_patches}")
    text = "Assigned: " + ", ".join(f"T{ids[j]} ({counts[j]})" for j in top)
    if len(ids)>len(top):
        text += f" +{len(ids)-len(top)}"
    ImageDraw.Draw(tile).text((5, 264), text if len(top) else "P04: no owner",
                              font=fig.SMALL, fill="white", stroke_width=1, stroke_fill="black")
    return tile


def render(root, day, kind):
    start = perf_counter()
    data, z, audit = fig.load_context(day, root)
    dest = root / day / "comparisons" / kind
    frames = dest/"frames"
    frames.mkdir(parents=True)
    mode = kind.removeprefix("sensitivity_")
    sensitivity = kind.startswith("sensitivity_")
    srcs = ([(f"D17 {l:g}", root/day/f"{l:g}"/mode, 3+i) for i,l in enumerate(LEVELS)]
            if sensitivity else [("D13-L", BASELINE/day/"D13-L"/mode, 0),
                                 ("D17 0.3", root/day/"0.3"/mode, 3)])
    scans = []
    for name, folder, scope in srcs:
        with np.load(folder/"ownership.npz") as a:
            owners, ambiguous = a["patch_owners"], a["patch_ambiguity"]
            np.testing.assert_array_equal(a["detected_p04"], data.states==1)
        scans.append((name, scope, owners, ambiguous, pd.read_csv(folder/"frame_summary.csv")))
    p, valid, pair = z["evidence"], z["spatial_valid"], z["pair_index"]
    scale = float(p[valid & np.isfinite(p)].max())
    paths = []
    for t, number in enumerate(pair):
        rd = fig.rd_image(data, t)
        detected = data.states[t]==1
        ret = fig.panel(fig.polar_frame(p[t], valid[t], scale), "Absolute RET | shared date scale")
        tiles = [ret] if sensitivity else [fig.panel(fig.patch_overlay(rd, detected), "Canonical RD / detected P04"), ret]
        for name, scope, owners, ambiguous, rows in scans:
            tiles.append(panel_track(rd, owners[t], ambiguous[t], detected, scope, name, rows.iloc[t]))
        path = frames/f"Pair{number:03d}.png"
        fig.canvas(tiles, fig.frame_title(data, audit, t)+f" | {mode} | independent IDs", 2).save(path, compress_level=2)
        paths.append(path)
        if day == DAYS[0] and not sensitivity and 34 <= number <= 40:
            shutil.copyfile(path, dest/f"Pair{number:03d}_comparison.png")
    fig.export(paths, dest, "comparison")
    (dest/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def assemble(root):
    exports, summary = [], []
    for day in DAYS:
        n = len(pd.read_csv(root/day/"input_audit.csv"))
        for kind in COMPARISONS:
            exports.append(verify_bundle(root/day/"comparisons"/kind, "comparison", n, day, kind, kind))
        for level in LEVELS:
            for mode in MODES:
                dest = root/day/f"{level:g}"/mode
                cat = pd.read_csv(dest/"track_catalog.csv")
                f = pd.read_csv(dest/"frame_summary.csv")
                old = pd.read_csv(BASELINE/day/"D13-L"/mode/"frame_summary.csv")
                target = f.subset != "WARMUP"
                mass = cat.mass.sum()
                summary.append(dict(date=day,level=level,mode=mode,ids=len(cat),
                    d13_l_ids=len(pd.read_csv(BASELINE/day/"D13-L"/mode/"track_catalog.csv")),
                    largest_voxels=cat.voxels.max(), largest_mass=cat.mass.max(),
                    largest_mass_fraction=cat.mass.max()/mass,
                    total_mass=mass,single_voxel_ids=int(cat.voxels.eq(1).sum()),
                    max_active=f.active.max(),first_observable_pair=f.loc[f.active.gt(0),"pair"].min(),
                    first_target_pair=f.loc[target & f.active.gt(0),"pair"].min(),
                    merge_events=len(pd.read_csv(dest/"merge_events.csv")),
                    detected=int(f.loc[target,"detected_patches"].sum()),
                    assigned=int(f.loc[target,"assigned_patches"].sum()),
                    d13_l_assigned=int(old.loc[target,"assigned_patches"].sum()),
                    ambiguous=int(f.loc[target,"ambiguous_patches"].sum())))
    pd.DataFrame(exports).to_csv(root/"export_verification.csv",index=False)
    pd.DataFrame(summary).to_csv(root/"benchmark_summary.csv",index=False)
    timings = [json.loads(p.read_text()) for p in root.rglob("runtime.json") if p.parent != root]
    (root/"runtime.json").write_text(json.dumps(dict(stages=len(timings),
        total_stage_seconds=sum(x["seconds"] for x in timings),
        peak_rss_mib=max(x.get("peak_rss_mib",0) for x in timings)), indent=2)+"\n")
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name!="artifacts.sha256")
    with (root/"artifacts.sha256").open("x") as f:
        for p in files:
            f.write(f"{sha(p)}  {p.relative_to(root)}\n")


def dispatch(args):
    root = OUT / args.run_id
    if args.stage=="setup":
        setup(root)
    elif args.stage in DAYS:
        date_outputs(root,args.stage)
    elif args.stage=="comparison" and args.date and args.comparison in COMPARISONS:
        render(root,args.date,args.comparison)
    elif args.stage=="assemble":
        assemble(root)
    else:
        raise SystemExit("minimal_fuzzy: use setup, a date, comparison with --date and --comparison, or assemble")
