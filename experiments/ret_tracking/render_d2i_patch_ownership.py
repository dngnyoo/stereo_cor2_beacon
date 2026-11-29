"""Render full-sequence GIFs and static patch-level diagnostics from a D2-I run."""

import argparse
import colorsys
import json
import resource
from time import perf_counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.run_d2i_patch_ownership import DETECTION, DIAGNOSTICS, METHODS, OUT, ROOT

SIZE = 256
PANEL_HEIGHT = 284


def color(tid):
    return tuple(int(c * 255) for c in colorsys.hsv_to_rgb((tid * .61803398875) % 1, .72, 1.))


def gray_rd(rd, limit):
    g = np.nan_to_num(np.clip(.5 + rd / (2 * limit), 0, 1), nan=0.)
    return np.repeat(np.uint8(g * 255)[..., None], 3, axis=2)


def grid_pixels(grid):
    return np.repeat(np.repeat(grid, 4, axis=0), 4, axis=1)


def ownership(rd, active, owner, labels=True):
    view = rd.copy()
    pixels = grid_pixels(active & (owner == 0))
    view[pixels] = .4 * view[pixels] + .6 * np.array([171, 171, 171])
    locations = []
    for tid in np.unique(owner[owner > 0]):
        pixels = grid_pixels(owner == tid)
        view[pixels] = .25 * view[pixels] + .75 * np.array(color(tid))
        ys, xs = np.nonzero(owner == tid)
        idx = np.argmin((ys - ys.mean())**2 + (xs - xs.mean())**2)
        locations.append((int(tid), (int(4*xs[idx]+2), SIZE-1-int(4*ys[idx]+2))))
    img = Image.fromarray(view[::-1])
    if labels:
        draw = ImageDraw.Draw(img)
        for tid, (x, y) in locations:
            draw.text((min(x, SIZE-25), min(y, SIZE-11)), f"T{tid}", fill=color(tid),
                      stroke_width=2, stroke_fill="black")
    return img


def panels(header, items, footer=""):
    canvas = Image.new("RGB", (3 * SIZE, 25 + 2 * PANEL_HEIGHT + 18), "#171c24")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), header, fill="white")
    for i, (title, img) in enumerate(items):
        col, row = i % 3, i // 3
        x, y = col * SIZE, 25 + row * PANEL_HEIGHT
        draw.text((x+6, y+3), title, fill="white")
        canvas.paste(img, (x, y+20))
    draw.text((8, canvas.height-17), footer, fill="#d5dae5")
    return canvas


def polar_panel(values, valid, color_max, radius):
    cmap = plt.get_cmap("magma")
    values = np.where(valid, values, 0)
    rgba = cmap(np.clip(values.T[::-1] / color_max, 0, 1), bytes=True)
    rgba[~valid.T[::-1], :3] = [40, 47, 55]
    heat = Image.fromarray(rgba[..., :3]).resize((228, 224), Image.Resampling.NEAREST)
    out = Image.new("RGB", (SIZE, SIZE), "#171c24")
    out.paste(heat, (23, 0))
    draw = ImageDraw.Draw(out)
    draw.text((0, 2), str(round(float(radius[-1]))), fill="white")
    draw.text((2, 209), str(round(float(radius[0]))), fill="white")
    for value in (0, 90, 180, 270):
        draw.text((22 + int(value * 228 / 360), 226), str(value), fill="white")
    draw.text((95, 240), "PA [deg] | r [px]", fill="white")
    return out


def final_overlay(header, rd, active, owner, valid_pixels, sampler, track_rows, sx, sy):
    plot = ownership(rd, active, owner)
    draw = ImageDraw.Draw(plot)
    tracks = track_rows[track_rows.patch_count > 0]
    canvas = Image.new("RGB", (760, 540), "#171c24")
    for rec in tracks.itertuples():
        shade = color(rec.track_id)
        for pa in (rec.pa_start_deg, rec.pa_end_deg, rec.cpa_deg):
            xx, yy = pa_r_to_xy(pa, np.array([22., rec.leading_r_px]), sx, sy)
            draw.line(list(zip(xx, SIZE-1-yy)), fill=shade, width=1 if pa != rec.cpa_deg else 2)
        support = (grid_pixels(owner) == rec.track_id) & valid_pixels
        y, x = np.nonzero(support)
        pa = sampler.pa[support].astype(int)
        r = sampler.radius[support]
        # One observed, outermost owned RD pixel per integer PA where pixels exist.
        rank = np.lexsort((-r, pa))
        _, selected = np.unique(pa[rank], return_index=True)
        for j in rank[selected]:
            draw.point((int(x[j]), SIZE-1-int(y[j])), fill="white")
    canvas.paste(plot.resize((512, 512), Image.Resampling.NEAREST), (0, 24))
    text = ImageDraw.Draw(canvas)
    text.text((8, 5), header, fill="white")
    for i, rec in enumerate(tracks.itertuples()):
        y = 36 + 24*i
        text.text((520, y), f"T{rec.track_id}  {rec.v_score_kms:.0f} km/s  {rec.patch_count} patches", fill=color(rec.track_id))
        text.text((520, y+12), f"PA {rec.pa_start_deg:.1f} / {rec.cpa_deg:.1f} / {rec.pa_end_deg:.1f}  r {rec.leading_r_px:.1f}",
                  fill="white")
    text.text((520, 490), "White dots: owned leading pixels", fill="white")
    text.text((520, 505), "Rays: PA start / CPA / PA end", fill="white")
    return canvas


def series(day, out, frames, tracks, track_iou):
    eval_frame = frames[frames.subset.eq("EVALUATION")]
    eval_tracks = tracks[tracks.subset.eq("EVALUATION")]
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), layout="constrained")
    for method, group in eval_frame.groupby("method"):
        axes[0, 0].plot(group.pair, group.assigned, label=method)
        axes[2, 0].plot(group.pair, group.residual_mass, label=method, alpha=.7)
    axes[0, 0].plot(eval_frame[eval_frame.method.eq("I0")].pair,
                    eval_frame[eval_frame.method.eq("I0")].detected, color="gray", lw=1, label="Detected")
    owned = eval_tracks[eval_tracks.patch_count.gt(0)]
    for method, group in owned.groupby("method"):
        med = group.groupby("pair")[["width_deg", "leading_r_px"]].median()
        axes[0, 1].plot(med.index, med.width_deg, label=method)
        axes[1, 0].plot(med.index, med.leading_r_px, label=method)
    baseline = eval_tracks[eval_tracks.method.eq("I0") & eval_tracks.observed]
    for tid, group in baseline.groupby("track_id"):
        axes[1, 1].plot(group.pair, group.v_score_kms, ".-", color=np.array(color(tid))/255, ms=2)
    for method, group in track_iou[(track_iou.left == track_iou.right) &
                                   track_iou.subset.eq("EVALUATION")].groupby("left"):
        med = group.groupby("pair").mask_iou.median()
        axes[2, 1].plot(med.index, med.values, label=method)
    for ax, title in zip(axes.ravel(), ("Assigned patch count", "Median owned width [deg]",
                                       "Median owned leading radius [px]", "D2 velocity by observed track [km/s]",
                                       "Unallocated polar evidence mass", "Median adjacent-frame patch IoU")):
        ax.set(title=title, xlabel="Observation pair ID")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, ncol=3)
    fig.suptitle(f"{day} | Target-day observations")
    fig.savefig(out / "diagnostics" / f"{day}_timeseries.png", dpi=120)
    plt.close(fig)
    focus = {"20101212": [7, 8, 9], "20240503": [2, 3, 11, 14], "20240510": [18]}[day]
    fig, axes = plt.subplots(len(focus), 4, figsize=(14, max(3, 2.5*len(focus))),
                            squeeze=False, layout="constrained")
    for row, tid in zip(axes, focus):
        entries = tracks[tracks.track_id.eq(tid)]
        for method, group in entries.groupby("method"):
            for ax, key in zip(row, ("patch_count", "width_deg", "leading_r_px", "v_score_kms")):
                if key != "v_score_kms" or method == "I0":
                    ax.plot(group.pair, group[key], ".-", label=method if key != "v_score_kms" else "D2 velocity")
            missing = group[~group.observed]
            if method == "I3":
                row[0].scatter(missing.pair, np.zeros(len(missing)), marker="x", color="black", label="Predicted")
        for ax, title in zip(row, ("Patches", "Width [deg]", "Leading radius [px]", "Velocity [km/s]")):
            ax.set(title=f"T{tid} {title}", xlabel="Pair")
        row[0].legend(fontsize=7)
    fig.savefig(out / "diagnostics" / f"{day}_focus_tracks.png", dpi=125)
    plt.close(fig)


def run(day, out):
    start = perf_counter()
    d = load_live_tracking_input(ROOT / DETECTION[day])
    with np.load(out / "arrays" / f"{day}_diagnostic_evidence.npz") as bundle:
        maps, valid, focus, radius = (bundle[key] for key in ("maps", "valid", "focus_tracks", "radius"))
    tables = {k: pd.read_csv(out / "tables" / f"{day}_{k}.csv.gz")
              for k in ("frames", "tracks", "track_iou")}
    masks = {m: np.load(out / "arrays" / f"{day}_{m}_track_ownership_masks.npy", mmap_mode="r") for m in METHODS}
    sx, sy = d.geometry.sx, d.geometry.sy
    sampler = PatchSampling((256, 256), sx, sy, radius)
    rd_max = np.nanpercentile(np.abs(np.stack([f["rd"] for f in d.frame_cache])), 99.7)
    mass_max = float(maps.max()) or 1.
    images = {key: [] for key in ("A_cartesian_comparison", "B_evidence_diagnostics", "C_final_tracking")}
    titles = ["I0 fixed normalized", "I1 H2 normalized", "I2 H2 absolute", "I3 H2 residual-aware"]
    for i, record in enumerate(d.frame_cache):
        pair = int(record["pair_idx"])
        subset = d.manifest_df.iloc[i]["warmup_or_eval"]
        header = f"{day} | Pair {pair} | {record['timestamp']:%Y-%m-%d %H:%M:%S} UTC | {subset} | {record['observation_status']}"
        rd = gray_rd(record["rd"], rd_max)
        active = d.patch_activation_grid4[i]
        raw = np.uint8(grid_pixels(active) * 255)
        current = [ownership(rd, active, masks[m][i]) for m in METHODS]
        a = panels(header, [("Original RD", Image.fromarray(rd[::-1])),
                            ("Detected 4 x 4 patches", Image.fromarray(raw[::-1]).convert("RGB")),
                            *zip(titles, current)], "Gray patches are detected and unassigned. Track colors are fixed by ID.")
        maps_rendered = [polar_panel(m, valid[i], mass_max, radius) for m in maps[i]]
        track_label = f"T{focus[i]} assigned evidence" if focus[i] else "No observed track evidence"
        b = panels(header, [*zip(("Positive RET evidence", "H2 summed fit", "Total explained",
                                 "Unassigned residual", track_label), maps_rendered),
                            ("I3 patch ownership", current[-1])],
                   f"Common five-panel evidence scale 0 to {mass_max:.2f}. Dark gray: invalid. Focus track has greatest explained mass.")
        table = tables["tracks"]
        c = final_overlay(header, rd, active, masks["I3"][i], sampler.support(valid[i], record["val"]),
                          sampler, table[(table.frame == i) & (table.method == "I3")], sx, sy)
        for (name, frames), img in zip(images.items(), (a, b, c)):
            if pair in DIAGNOSTICS[day] or (day == "20240503" and pair in (103, 137)):
                img.save(out / "diagnostics" / f"{day}_pair{pair}_{name}.png")
            frames.append(img.quantize(colors=256))
    for name, frames in images.items():
        frames[0].save(out / "animations" / f"{day}_{name}.gif", save_all=True,
                       append_images=frames[1:], duration=250, loop=0, optimize=False)
    series(day, out, **tables)
    (out / "logs" / f"{day}_render_runtime.json").write_text(json.dumps(
        dict(seconds=perf_counter()-start, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
        indent=2))
    print(day, "render complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dates", nargs="+", choices=list(DETECTION))
    parser.add_argument("--out", type=Path, default=OUT)
    config = parser.parse_args()
    for date in config.dates:
        run(date, config.out)
