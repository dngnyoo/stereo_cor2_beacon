"""Summarize the D10 benchmark and verify the packed mask export."""
import argparse
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d2j_whole_cme_h2 import polar_patch_addresses
from experiments.ret_tracking.d10_motion_masks import MODES
from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs
from experiments.ret_tracking.run_d10_motion_evidence import DAYS, HEIGHTS, OUT, ratio


def summary(folder):
    audit = pd.read_csv(folder/"input_audit.csv")
    frames = pd.read_csv(folder/"evidence_retention_by_frame.csv")
    obs = pd.read_csv(folder/"current_observation_support.csv")
    peak = pd.read_csv(folder/"angular_peak_comparison.csv")
    delay = pd.read_csv(folder/"causal_support_diagnostics.csv")
    ref = pd.read_csv(folder/"reference_evidence_retention.csv")
    selector = ["date", "frame", "height", "timing", "mode"]
    combined = frames.merge(obs[selector+["patch_available", "patch_mass"]], on=selector, validate="one_to_one")
    sums = []
    for keys, rows in combined.groupby(["date", "subset", "height", "timing", "mode"]):
        available = rows[rows.accepted & rows.mass.notna()]
        supported = available[available.patch_available]
        p = peak.merge(available[selector], on=selector)
        count = p.groupby("kind")["count"].mean()
        sums.append(dict(zip(("date", "subset", "height", "timing", "mode"), keys),
                    frames=len(available), mass=available.mass.sum(), original=available.original.sum(),
                    fraction=float(ratio(available.mass.sum(), available.original.sum())),
                    current_patch_frames=len(supported), patch_fraction=float(ratio(supported.patch_mass.sum(), supported.mass.sum())),
                    mean_pa_bins=available.pa_bins.mean(), mean_pa_extent=available.extent_deg.mean(),
                    mean_peak_count=count.get("raw", np.nan), mean_height10=count.get("height10", np.nan),
                    mean_height30=count.get("height30", np.nan),
                    adjacent_exact_bin_fraction=float(ratio((available.adjacent_exact_bin_fraction * available.voxels).sum(),
                                                           available.voxels.sum()))))
    pd.DataFrame(sums).to_csv(folder/"benchmark_summary.csv", index=False)
    dates = ["date","height"]
    delay.groupby(dates).delay_s.agg(count="size", median="median", mean="mean", maximum="max").to_csv(folder/"confirmation_summary.csv")
    refs = ref.query("34<=pair<=44").groupby(["height","timing","mode","structure"])[["kept_mass","reference_mass","kept_voxels","reference_voxels"]].sum()
    refs["fraction"] = ratio(refs.kept_mass, refs.reference_mass)
    refs["voxel_fraction"] = ratio(refs.kept_voxels, refs.reference_voxels)
    refs.to_csv(folder/"reference_summary_pairs34_44.csv")

    sector_rows = []
    patch_rows = []
    continuity_rows = []
    for day, sector in zip(DAYS, ((40,100,120), (110,240), (24,))):
        with np.load(folder/day/"motion_supported_evidence.npz") as a:
            shape = a["shape"]
            with np.load(str(a["source"])) as volume:
                evidence = volume["evidence"]
                valid = volume["spatial_valid"]
            subset = audit.query("date==@num", local_dict={"num":int(day)})
            pairs = a["pair"]
            current_available = a["patch_available"]
            segment = subset.segment.to_numpy()
            adjacent = (segment[1:] == segment[:-1]) & (segment[1:] >= 0)
            usable_pairs = np.flatnonzero(adjacent)
            if day == DAYS[0]:
                data = Inputs(day)
                iy, ix = polar_patch_addresses(a["radius_px"], data.geometry.sx, data.geometry.sy)
                patch_id = iy * data.states.shape[-1] + ix
                reference_grid = data.owners[1]
                refs = (("outer T7/T8", (7, 8)), ("trailing T9", (9,)), ("nearby T10", (10,)))
            np.testing.assert_array_equal(pairs, subset.pair)
            for height in HEIGHTS:
                mask = np.unpackbits(a[f"mask_h{height:g}"], count=shape[-1], axis=-1).astype(bool)
                assert mask.shape == (2, len(MODES), *shape)
                assert not np.any(mask & ~(valid & (evidence>0)))
                assert not mask[:, :, ~subset.accepted].any()
                assert not mask[1][~mask[0]].any()
                assert not mask[:, -2:, ~current_available].any()
                scoped = frames.query("date==@num and height==@height", local_dict={"num":int(day),"height":height})
                for g, timing in enumerate(("retrospective","causal")):
                    for k, mode in enumerate(MODES):
                        active = mask[g,k]
                        mass = np.where(active, evidence, 0).sum(axis=(1,2), dtype=float)
                        saved = scoped[(scoped["timing"]==timing) & (scoped["mode"]==mode)].mass.to_numpy()
                        np.testing.assert_allclose(mass[np.isfinite(saved)], saved[np.isfinite(saved)], atol=1e-9)
                        if day == DAYS[0]:
                            for i, pair in enumerate(pairs):
                                for label, ids in refs:
                                    ref_grid = np.isin(reference_grid[i], ids)
                                    on_grid = ref_grid[iy, ix]
                                    original_count = ref_grid.sum()
                                    sampled_count = np.unique(patch_id[on_grid & valid[i] & (evidence[i]>0)]).size
                                    kept_count = np.unique(patch_id[on_grid & active[i]]).size
                                    patch_rows.append(dict(pair=pair, height=height, timing=timing, mode=mode, structure=label,
                                        original_patches=original_count, positive_sampled_patches=sampled_count,
                                        retained_patches=kept_count))
                        if height != 2:
                            continue
                        active_pa = active.any(axis=2)
                        pair_support = (active_pa[:-1] & active_pa[1:]).sum(axis=1)
                        pair_union = (active_pa[:-1] | active_pa[1:]).sum(axis=1)
                        overlap = ratio(pair_support, pair_union)
                        for j in usable_pairs:
                            if mode.startswith("M3") and not current_available[j:j+2].all():
                                continue
                            continuity_rows.append(dict(date=day, mode=mode, timing=timing,
                                previous_pair=pairs[j], pair=pairs[j+1], pa_intersection=pair_support[j],
                                pa_union=pair_union[j], pa_jaccard=overlap[j]))
                        for pa in sector:
                            ids = (pa + np.arange(-10,11)) % 360
                            raw = np.where(valid[:,ids], evidence[:,ids], 0)
                            selected = active[:,ids]
                            for i, pair in enumerate(pairs):
                                a0 = raw[i].sum(dtype=float)
                                total = raw[i][selected[i]].sum(dtype=float)
                                sector_rows.append(dict(date=day, pair=pair, pa_center=pa,
                                    timing=timing, mode=mode, original=a0, retained=total,
                                    fraction=float(ratio(total,a0)), bins=selected[i].sum()))
        with ZipFile(folder/day/"representative.zip") as archive, Image.open(folder/day/"representative.gif") as gif:
            assert archive.testzip() is None and len(archive.namelist()) == gif.n_frames
            print(f"{day}: {gif.n_frames} GIF frames and verified PNG ZIP")
    pd.DataFrame(continuity_rows).to_csv(folder/"adjacent_frame_pa_continuity.csv",index=False)
    pd.DataFrame(patch_rows).to_csv(folder/"reference_patch_coverage.csv",index=False)
    pd.DataFrame(sector_rows).to_csv(folder/"representative_sector_retention.csv",index=False)
    with ZipFile(folder/"diagnostic_pngs.zip") as archive:
        assert archive.testzip() is None
        print(f"Verified {len(archive.namelist())} diagnostic PNGs in ZIP")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    summary(OUT/args.run_id)


if __name__ == "__main__":
    main()
