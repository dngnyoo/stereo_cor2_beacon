"""Observed per-family temporal products; no spatial or temporal interpolation."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from cme_pipeline.core.sparse_masks import active_items

PRODUCTS = ("union", "first_arrival", "last_arrival", "occupancy")


def temporal_maps(stack, eligible):
    """Return maps on the original grid; arrival indices are global, zero-based."""
    if len(stack.shape) != 3 or stack.dtype != np.bool_:
        raise ValueError("Expected 3D Boolean family masks")
    eligible = np.asarray(eligible, dtype=bool)
    if eligible.shape != (stack.shape[0],):
        raise ValueError("Frame eligibility shape mismatch")
    first = np.full(stack.shape[1:], -1, dtype=np.int32)
    last = first.copy()
    occupancy = np.zeros(stack.shape[1:], dtype=np.uint32)
    indices = []
    for i, frame in active_items(stack):
        if not eligible[i]:
            continue
        first[frame & (first == -1)] = i
        last[frame] = i
        occupancy[frame] += 1
        indices.append(i)
    return dict(zip(PRODUCTS, (occupancy > 0, first, last, occupancy))), indices


def write_temporal_products(families, manifest, destination):
    """Stream one family at a time into ordinary NumPy-compatible NPZ archives."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    manifest = manifest.reset_index(drop=True)
    if not np.array_equal(manifest["mask_index"], np.arange(len(manifest))):
        raise ValueError("Temporal mask manifest alignment mismatch")
    eligible = (manifest["warmup_or_eval"].eq("EVALUATION")
                & manifest["usable_detection"].astype(str).str.lower().eq("true")).to_numpy()
    paths = {f"family_temporal_{name}_maps" if name != "union" else
             "family_temporal_union_masks": destination / (
                 f"family_temporal_{name}_maps.npz" if name != "union" else
                 "family_temporal_union_masks.npz") for name in PRODUCTS}
    rows = []
    from contextlib import ExitStack
    with ExitStack() as resources:
        archives = [resources.enter_context(ZipFile(path, "w", compression=ZIP_DEFLATED,
                                                     allowZip64=True))
                    for path in paths.values()]
        for fid, stack in sorted(families.items()):
            maps, indices = temporal_maps(stack, eligible)
            if not indices:
                continue
            key = "mask_" + fid
            for archive, name in zip(archives, PRODUCTS):
                with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, maps[name], allow_pickle=False)
            rows.append({
                "family_id": fid, "mask_key": key,
                "start_time": manifest.iloc[indices[0]]["end_time"],
                "end_time": manifest.iloc[indices[-1]]["end_time"],
                "first_mask_index": indices[0], "last_mask_index": indices[-1],
                "n_frames": len(indices), "union_pixels": int(maps["union"].sum()),
            })
    path = destination / "family_temporal_union_manifest.csv"
    pd.DataFrame(rows, columns=["family_id", "mask_key", "start_time", "end_time",
                                "first_mask_index", "last_mask_index", "n_frames",
                                "union_pixels"]).to_csv(path, index=False)
    paths["family_temporal_union_manifest"] = path
    return paths


def render_temporal_products(run, metadata, destination):
    """Render saved maps one family at a time, without recomputing segmentation."""
    from contextlib import ExitStack
    import matplotlib.pyplot as plt
    outputs = metadata["outputs"]
    if "family_temporal_union_manifest" not in outputs:
        return []
    def path(key):
        return Path(run) / outputs[key]["path"]
    rows = pd.read_csv(path("family_temporal_union_manifest"))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    with ExitStack() as resources:
        archives = [resources.enter_context(np.load(path(key), allow_pickle=False))
                    for key in ("family_temporal_union_masks",
                                "family_temporal_first_arrival_maps",
                                "family_temporal_last_arrival_maps",
                                "family_temporal_occupancy_maps")]
        for row in rows.itertuples(index=False):
            fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), constrained_layout=True)
            try:
                for ax, archive, name in zip(axes, archives, PRODUCTS):
                    array = archive[row.mask_key]
                    if name == "union":
                        image = ax.imshow(array, origin="lower", cmap="gray",
                                          vmin=0, vmax=1, interpolation="nearest")
                    else:
                        masked = np.ma.masked_where(array < 0 if "arrival" in name
                                                   else array == 0, array)
                        cmap = plt.get_cmap("viridis").copy()
                        cmap.set_bad("black")
                        image = ax.imshow(masked, origin="lower", cmap=cmap,
                                          interpolation="nearest")
                        fig.colorbar(image, ax=ax, shrink=.75,
                                     label="Frame index" if "arrival" in name else "Frames")
                    ax.set(title=name.replace("_", " ").title(), xlabel="X (pixel)",
                           ylabel="Y (pixel)", aspect="equal")
                fig.suptitle(f"{row.family_id} | {row.n_frames} observed frames | "
                             f"{row.start_time} – {row.end_time} UTC")
                target = destination / (row.family_id + ".png")
                fig.savefig(target, dpi=130)
                paths.append(target)
            finally:
                plt.close(fig)
    return paths
