"""Render saved D2-I masks using the main tracking and detection display conventions."""

import argparse
import csv
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_STORED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.collections import PatchCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

from cme_pipeline.family_colors import track_color
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.utils.geometry import compute_wcs_rasters
from cme_pipeline.stages.segmentation.visualization import GIF_DURATION_MS, VMAX_RD, VMIN_RD, get_rd_cmap, prepare_rd
from cme_pipeline.tracking_comparison import _frame_tracks
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.run_d2i_patch_ownership import DETECTION, METHODS, OUT, ROOT

MAIN = ROOT.parent / "stereo_cor2_clean"
V2 = OUT / "visualization_v2"
KEY_PAIRS = {"20101212": 36, "20240503": 103, "20240510": 134}
KINDS = ("A_cartesian_comparison", "B_evidence_diagnostics", "C_final_tracking")
LABELS = ("I0 | Fixed normalized", "I1 | H2 normalized", "I2 | H2 absolute", "I3 | H2 residual-aware")
STROKE = [patheffects.withStroke(linewidth=2.2, foreground="black")]


def base(ax, frame):
    im = ax.imshow(prepare_rd(frame["rd"], frame["val"]), origin="lower", cmap=get_rd_cmap(),
                   vmin=VMIN_RD, vmax=VMAX_RD, interpolation="nearest")
    ax.set(xlim=(-.5, 255.5), ylim=(-.5, 255.5), xlabel="X (pixel)", ylabel="Y (pixel)", aspect="equal")
    return im


def detection(ax, states, meta, *, guides=True):
    y, x = np.nonzero(states == 1)
    if len(y):
        ax.add_collection(PatchCollection(
            [Rectangle((4*int(col)-.5, 4*int(row)-.5), 4, 4) for row, col in zip(y, x)],
            facecolor="none", edgecolor="#FF00FF", linewidth=.65, alpha=.9))
    if guides and meta.get("floor_mode") in ("outer_background", "outer_background_mad", "outer_p95"):
        inner, outer = meta.get("outer_floor_inner_px"), meta.get("outer_floor_outer_px")
        if inner is not None and outer is not None:
            for rad in (inner, outer):
                ax.add_patch(Circle((127.5, 127.5), float(rad), fill=False, linestyle="--",
                                    linewidth=1.2, edgecolor="cyan"))
    ax.set_title(f"Activated P04: {len(y)} patches")


def tracking(ax, owners, geom, records, *, velocity=False):
    """Main single-run A5b annotation geometry using saved D2 observed CPA."""
    sx, sy = geom.sx, geom.sy
    for t in _frame_tracks(owners, geom.patch_pa, geom.patch_rad):
        tid = t["track_id"]
        rec = records.loc[tid]
        assert rec.observed
        colour = track_color(tid)
        coords = np.arange(64)*4+1.5
        ax.contour(coords, coords, t["mask"].astype(float), levels=[.5], colors=[colour], linewidths=1.6)
        rad = t["observed_front_radius_px"]
        start, end, span = (t[k] for k in ("pa_arc_start_deg", "pa_arc_end_deg", "pa_span_deg"))
        cpa = rec.cpa_d2_deg if np.isfinite(rec.cpa_d2_deg) else t["observed_cpa_deg"]
        for angle, style, scale, label in ((start, "-", .52, "PA"), (end, "-", .60, "PA"),
                                            (cpa, "--", .82, "CPA")):
            x, y = pa_r_to_xy(angle, rad, sx, sy)
            ax.plot([sx, x], [sy, y], color=colour, lw=1.5, ls=style)
            x, y = pa_r_to_xy(angle, max(12., rad*scale), sx, sy)
            ax.text(x, y, f"{label} {angle:.0f}°", fontsize=7, color=colour,
                    ha="center", va="center", path_effects=STROKE)
        arc = start + np.linspace(0, span, max(20, int(span*2)+1))
        ax.plot(*pa_r_to_xy(arc, rad, sx, sy), color=colour, lw=2.3)
        ax.scatter(t["front_x"], t["front_y"], marker="*", s=65,
                   color="yellow", edgecolors="black", linewidths=.5, zorder=5)
        x, y = pa_r_to_xy(start+span/2, min(123., rad+3), sx, sy)
        label = f"T{tid} F {rad:.0f}px"
        if velocity:
            label += f" | {rec.v_score_kms:.0f} km/s"
        ax.text(x, y, label, fontsize=7, color=colour, ha="center", va="center", path_effects=STROKE)


class Inputs:
    def __init__(self, day):
        self.det_dir = ROOT / DETECTION[day]
        self.meta = json.loads((self.det_dir / "detection_metadata.json").read_text())
        self.pre = Path(self.meta["input_dir"])
        self.manifest = pd.read_csv(self.pre / "01_rd_manifest.csv")
        self.qc = pd.read_csv(self.det_dir / "frame_detection_summary.csv")
        self.times = pd.to_datetime(self.manifest.end_time, utc=True)
        np.testing.assert_array_equal(self.manifest.pair_index, self.qc.pair_index)
        np.testing.assert_array_equal(self.times, pd.to_datetime(self.qc.end_time, utc=True))
        self.rd = np.load(self.pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        self.valid = np.load(self.pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
        assert self.rd.shape == self.valid.shape == (len(self.manifest), 256, 256)
        hdr = fits.Header.fromstring((self.pre / "target_wcs_header.txt").read_text(), sep="\n")
        wcs = WCS(hdr)
        sx, sy = wcs.world_to_pixel_values(0., 0.)
        assert np.isfinite([sx, sy]).all()
        rasters = compute_wcs_rasters(wcs, center_xy=(sx, sy), patch_size=4)
        self.geometry = SimpleNamespace(sx=float(sx), sy=float(sy),
                                        patch_pa=rasters["patch_pa"], patch_rad=rasters["patch_rad"])
        self.states = np.load(self.det_dir / "patch_state_p04.npy", mmap_mode="r")
        self.owners = [np.load(OUT / "arrays" / f"{day}_{m}_track_ownership_masks.npy", mmap_mode="r")
                       for m in METHODS]
        for mask in self.owners:
            assert mask.shape == self.states.shape
        tracks = pd.read_csv(OUT / "tables" / f"{day}_tracks.csv.gz")
        self.records = {i: rows.set_index("track_id") for i, rows in tracks[tracks.method.eq("I3")].groupby("frame")}
        self.empty = tracks.iloc[:0].set_index("track_id")

    def frame(self, i):
        return dict(rd=self.rd[i], val=self.valid[i], pair_idx=int(self.manifest.pair_index.iloc[i]),
                    timestamp=self.times.iloc[i], observation_status=self.qc.status.iloc[i])

    def subset(self, i):
        requested = str(self.qc.in_requested_date.iloc[i]).lower() == "true"
        return "EVALUATION" if requested else "WARMUP"

    def header(self, i):
        frame = self.frame(i)
        dt = pd.Timestamp(frame["timestamp"])
        subset = self.subset(i)
        return f"Pair {frame['pair_idx']} | {dt:%Y-%m-%d %H:%M:%S UTC} | {frame['observation_status']} | {subset}"

    def owner_panel(self, ax, i, method, *, velocity=False):
        im = base(ax, self.frame(i))
        values = self.owners[method][i]
        assert not np.any((values > 0) & (self.states[i] != 1))
        tracking(ax, values, self.geometry, self.records.get(i, self.empty), velocity=velocity)
        ax.set_title(f"{LABELS[method]} | Owned={np.count_nonzero(values)}")
        return im


def cartesian(data, i):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    flat = axes.ravel()
    im = base(flat[0], data.frame(i))
    flat[0].set_title("North-up RD")
    base(flat[1], data.frame(i))
    detection(flat[1], data.states[i], data.meta)
    for method, ax in enumerate(flat[2:]):
        data.owner_panel(ax, i, method)
    fig.suptitle(data.header(i))
    fig.colorbar(im, ax=flat.tolist(), shrink=.75, label="RD (DN/s)")
    return fig


def evidence(data, i, archive, vmax):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    flat = axes.ravel()
    radius = archive["radius"]
    focus = archive["focus_tracks"][i]
    titles = ("Positive RET evidence", "H2 summed fit", "Total explained", "Unassigned residual",
              f"T{focus} assigned evidence" if focus else "No observed track evidence")
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#282f37")
    for j, ax in enumerate(flat[:5]):
        image = np.where(archive["valid"][i], archive["maps"][i, j], np.nan)
        im = ax.imshow(image.T, origin="lower", extent=(-.5,359.5,radius[0]-.5,radius[-1]+.5),
                       aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=vmax)
        ax.set(title=titles[j], xlabel="PA (deg)", ylabel="Radius (pixel)")
    rd = data.owner_panel(flat[5], i, 3)
    fig.colorbar(im, ax=flat[:5].tolist(), shrink=.75, label="RET evidence")
    fig.colorbar(rd, ax=flat[5], shrink=.75, label="RD (DN/s)")
    fig.suptitle(data.header(i))
    return fig


def final(data, i):
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    im = data.owner_panel(ax, i, 3, velocity=True)
    fig.suptitle(data.header(i))
    fig.colorbar(im, ax=ax, shrink=.8, label="RD (DN/s)")
    return fig


def save(fig, path, dpi=108):
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def rectangles(ax):
    return sorted(tuple(np.ravel(p.vertices)) for c in ax.collections if isinstance(c, PatchCollection)
                  for p in c.get_paths())


def rgba(artist):
    values = artist.get_array()
    return artist.cmap(artist.norm(values), bytes=True)


def validate(day, data):
    """Run the protected main detection renderer on an isolated saved pair.

    Bypass the unrelated diagnostic z-score panel in memory. The main RD,
    patch and QC plotting statements execute unchanged.
    """
    directory = V2 / "validation"
    directory.mkdir(parents=True, exist_ok=True)
    pair = KEY_PAIRS[day]
    i = int(np.flatnonzero(data.manifest.pair_index.eq(pair))[0])
    src = Path(data.meta["input_dir"])
    main_path = MAIN / "cme_pipeline/detection_diagnostics.py"
    module = runpy.run_path(str(main_path))
    function = module["save_detection_diagnostics"]
    qc = pd.read_csv(data.det_dir / "frame_detection_summary.csv").iloc[[i]]
    manifest = pd.read_csv(src / "01_rd_manifest.csv").iloc[[i]]
    assert int(qc.iloc[0].pair_index) == int(manifest.iloc[0].pair_index) == pair
    output = {}
    native_save = Figure.savefig

    def capture(fig, path, *args, **kwargs):
        ax = next(a for a in fig.axes if a.get_title().startswith("Activated P04:"))
        im = ax.images[0]
        output.update(image=im, rectangles=rectangles(ax), rings=[(p.center, p.radius) for p in ax.patches])
        return native_save(fig, directory / f"{day}_pair{pair}_canonical_detection.png", *args, **kwargs)

    def capture_rd(fig, path, *args, **kwargs):
        output["rd_reference"] = fig.axes[0].images[0]
        return native_save(fig, directory / f"{day}_pair{pair}_canonical_rd.png", *args, **kwargs)

    with TemporaryDirectory(prefix="d2i-display-") as temp:
        temp = Path(temp)
        for name in ("north_up_RD_DNs_per_second.npy", "north_up_pair_valid_masks.npy"):
            np.save(temp / name, np.load(src / name, mmap_mode="r")[i:i+1])
        np.save(temp / "patch_state_p04.npy", data.states[i:i+1])
        qc.to_csv(temp / "frame_detection_summary.csv", index=False)
        manifest.to_csv(temp / "01_rd_manifest.csv", index=False)
        (temp / "detection_metadata.json").write_text(json.dumps({**data.meta, "input_dir": str(temp)}))
        with patch.object(Figure, "savefig", capture), patch.dict(
            function.__globals__, {"_smooth_and_z": lambda *a, **kw: (None, None, None, None)}
        ):
            function(temp, date=day, all_frames=True, output_dir=temp / "reference")
        (temp / "preprocessing_metadata.json").write_text(json.dumps({"unit": "DN/s"}))
        rd_reference = runpy.run_path(str(MAIN / "cme_pipeline/rd_diagnostics.py"))["save_rd_diagnostics"]
        with patch.object(Figure, "savefig", capture_rd):
            rd_reference(temp, date=day, all_frames=True, output_dir=temp / "rd_reference")

    fig = cartesian(data, i)
    rd_panels = [ax.images[0] for ax in fig.axes if ax.images][:6]
    ref = output["image"]
    reference_rd = output["rd_reference"]
    for im in rd_panels:
        np.testing.assert_array_equal(im.get_array().mask, ref.get_array().mask)
        np.testing.assert_array_equal(im.get_array().compressed(), ref.get_array().compressed())
        np.testing.assert_array_equal(rgba(im), rgba(ref))
        assert im.get_extent() == ref.get_extent()
        assert im.origin == ref.origin and im.get_clim() == ref.get_clim()
        np.testing.assert_array_equal(rgba(im), rgba(reference_rd))
        assert im.get_interpolation() == reference_rd.get_interpolation()
        assert im.get_extent() == reference_rd.get_extent()
    ax = fig.axes[1]
    assert rectangles(ax) == output["rectangles"]
    assert [(p.center, p.radius) for p in ax.patches] == output["rings"]
    save(fig, directory / f"{day}_pair{pair}_corrected_comparison.png")
    save(final(data, i), directory / f"{day}_pair{pair}_corrected_tracking.png")
    record = dict(pair=pair, rd_panels=len(rd_panels), pixels=256**2, detected=len(output["rectangles"]),
                  identical_mask_rd_rgba_extent=True, identical_patch_vertices_and_rings=True,
                  identical_rd_reference_interpolation=True)
    (directory / f"{day}_verification.json").write_text(json.dumps(record, indent=2)+"\n")
    print(day, record, flush=True)


def package(day, manifest):
    """Use chronologically ordered PNGs for one GIF and paged sheets per view."""
    for kind in KINDS:
        paths = [V2 / r[kind] for r in manifest]
        frames = []
        for i in range(0, len(paths), 24):
            thumbnails = []
            for p in paths[i:i+24]:
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    frames.append(rgb.quantize())
                    rgb.thumbnail((286, 205))
                    thumbnails.append(rgb)
            height = max(t.height for t in thumbnails)
            page = Image.new("RGB", (4*286, ((len(thumbnails)+3)//4)*height), "white")
            for j, item in enumerate(thumbnails):
                page.paste(item, ((j%4)*286, (j//4)*height))
                item.close()
            page.save(V2 / "contact_sheets" / f"{day}_{kind}_{i//24+1:02d}.png")
        frames[0].save(V2 / "animations" / f"{day}_{kind}.gif", save_all=True, append_images=frames[1:],
                       duration=GIF_DURATION_MS, loop=0)
        for frame in frames:
            frame.close()
    with ZipFile(V2 / "archives" / f"{day}_PNG_frames.zip", "w", compression=ZIP_STORED) as archive:
        for r in manifest:
            for kind in KINDS:
                archive.write(V2 / r[kind], r[kind])
        archive.write(V2 / "frames" / day / "manifest.csv", f"frames/{day}/manifest.csv")


def export(day, data):
    assert (V2 / "validation" / f"{day}_verification.json").is_file()
    frame_root = V2 / "frames" / day
    frame_root.mkdir(parents=True, exist_ok=False)
    for directory in ("animations", "contact_sheets", "archives"):
        (V2 / directory).mkdir(exist_ok=True)
    with np.load(OUT / "arrays" / f"{day}_diagnostic_evidence.npz") as resource:
        archive = {k: resource[k] for k in resource.files}
    vmax = float(archive["maps"].max()) or 1.
    timeline = []
    ordered = sorted(range(len(data.manifest)), key=lambda i: (data.frame(i)["timestamp"], i))
    for i in ordered:
        frame = data.frame(i)
        dt = pd.Timestamp(frame["timestamp"])
        pair = frame["pair_idx"]
        label = f"pair_{pair:03d}_{dt:%Y%m%dT%H%M%SZ}.png"
        row = dict(pair=pair, timestamp=dt.isoformat(), qc=frame["observation_status"],
                   subset=data.subset(i))
        for kind, fig in zip(KINDS, (cartesian(data,i), evidence(data,i,archive,vmax), final(data,i))):
            path = frame_root / kind / label
            path.parent.mkdir(exist_ok=True)
            save(fig, path)
            row[kind] = path.relative_to(V2).as_posix()
        timeline.append(row)
    with (frame_root / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=timeline[0])
        writer.writeheader()
        writer.writerows(timeline)
    package(day, timeline)
    print(day, f"exported {len(timeline)} observations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "export"))
    parser.add_argument("dates", nargs="+", choices=list(KEY_PAIRS))
    args = parser.parse_args()
    for day in args.dates:
        (validate if args.mode == "validate" else export)(day, Inputs(day))
