"""Read-only mixed-resolution calibration audit; no production policy change."""
import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from astropy.wcs import WCS
from scipy.ndimage import zoom, binary_erosion

from cme_pipeline.stages.preprocessing.secchi_idl import calibrate_no_msb, block_reduce
from cme_pipeline.stages.preprocessing.north_up_preprocessing import (
    load_cor2_mask, downsample_static_mask, historical_central_occulter,
    target_north_up_wcs, reproject_historical,
)


def reduced_header(h, k):
    """Pixel-center mapping for full-field integer block reduction."""
    h = h.copy()
    for suffix in ("", "A"):
        if "CRPIX1"+suffix not in h:
            continue
        for axis in (1, 2):
            p = f"CRPIX{axis}{suffix}"
            h[p] = .5 + (h[p]-.5)/k
            d = f"CDELT{axis}{suffix}"
            if d in h:
                h[d] *= k
        # CD matrix, when present, takes precedence over CDELT.
        for i in (1, 2):
            for j in (1, 2):
                key = f"CD{i}_{j}{suffix}"
                if key in h:
                    h[key] *= k
    h["NAXIS1"] = h["NAXIS2"] = 256
    return h


def run(manifest, output):
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    mask, _, _ = load_cor2_mask()
    native = downsample_static_mask(mask)
    occ = historical_central_occulter(native)

    @lru_cache(maxsize=8)
    def load(path):
        im, h = calibrate_no_msb(Path(path))
        n = im.shape[0]
        if im.shape != (n,n) or n not in (256,512,1024,2048):
            raise ValueError(f"Unsupported shape {im.shape}: {path}")
        k = n//256
        if k == 1:
            return {"standard": im}, h, 0.
        rh = reduced_header(h,k)
        xy = np.array([[0,0],[127,127],[255,255],[0,255],[255,0]],float)
        old_xy = k*(xy+.5)-.5
        a = WCS(h).celestial.all_pix2world(old_xy,0)
        b = WCS(rh).celestial.all_pix2world(xy,0)
        delta = a-b
        delta[:,0] = (delta[:,0]+180)%360-180
        err = float(np.max(np.abs(delta)))
        if not np.isfinite(err) or err > 1e-8:
            raise ValueError(f"WCS reduction error {err}: {path}")
        # Do not blend masked detector pixels into diagnostic blocks.
        high_valid = downsample_static_mask(mask,shape=(n,n))
        valid = block_reduce((high_valid & np.isfinite(im)).astype(float),k,mode="mean") == 1.
        versions = {
            "linear": zoom(im,(1/k,1/k),order=1),
            "mean": block_reduce(im,k,mode="mean"),
            "sum": block_reduce(im,k,mode="sum"),
        }
        for arr in versions.values():
            arr[~valid] = np.nan
        return versions,rh,err

    def project(im,h,target):
        w = WCS(h).celestial
        p, foot = reproject_historical(im,w,target,order="bilinear")
        v, vf = reproject_historical(native.astype(float),w,target,order="nearest-neighbor")
        o, of = reproject_historical(occ.astype(float),w,target,order="nearest-neighbor")
        good = (foot>0)&(vf>0)&(of>0)&(v>=.5)&(o<.5)&np.isfinite(p)
        return p,binary_erosion(good,iterations=2)

    records = []
    for i,row in enumerate(rows,1):
        a,ha,ea = load(row["start_path"])
        b,hb,eb = load(row["end_path"])
        if ("standard" in a)==("standard" in b):
            raise ValueError("Expected exactly one high-resolution endpoint")
        high,hh,low,hl = (b,hb,a,ha) if "standard" in a else (a,ha,b,hb)
        target = target_north_up_wcs([ha,hb])
        low_im,lv = project(low["standard"],hl,target)
        high_proj = {m:project(im,hh,target) for m,im in high.items()}
        good = lv.copy()
        for _,v in high_proj.values():
            good &= v
        # Common positive-brightness annulus, excluding occulter and outer edge.
        yy,xx = np.indices((256,256))
        cx,cy = target.world_to_pixel_values(0.,0.)
        radius = np.hypot(xx-cx,yy-cy)
        good &= (radius>=40)&(radius<110)&(low_im>0)
        for p,_ in high_proj.values():
            good &= p>0
        if good.sum()<100:
            raise ValueError(f"Insufficient common valid pixels: {row}")
        lo = low_im[good].astype(float)
        for mode,(p,_) in high_proj.items():
            hi = p[good].astype(float)
            radial = []
            for r in range(40,110,10):
                g = good&(radius>=r)&(radius<r+10)
                if g.sum()>=100:
                    radial.append(float(np.median(p[g])/np.median(low_im[g])))
            records.append({
                "start_time":row["start_time"],"end_time":row["end_time"],
                "high_resolution":row["end_resolution"] if "standard" in a else row["start_resolution"],
                "mode":mode,"n_valid":int(good.sum()),
                "median_ratio":float(np.median(hi/lo)),
                "median_brightness_ratio":float(np.median(hi)/np.median(lo)),
                "median_abs_rd":float(np.median(np.abs(hi-lo))),
                "normalized_abs_rd":float(np.median(np.abs(hi-lo))/np.median(lo)),
                "radial_ratio_median":float(np.median(radial)),
                "wcs_error_deg":max(ea,eb),
            })
        if i%10==0 or i==len(rows):
            print(f"Progress: {i}/{len(rows)}",flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    groups=defaultdict(list)
    for r in records:
        groups[r["high_resolution"],r["mode"]].append(r)
    print("resolution mode pairs median_ratio median_normalized_RD median_radial_ratio max_WCS_error")
    for (res,mode),g in sorted(groups.items()):
        print(res,mode,len(g),*(f"{np.median([r[k] for r in g]):.6g}" for k in
              ("median_ratio","normalized_abs_rd","radial_ratio_median")),
              f"{max(r['wcs_error_deg'] for r in g):.6g}")
    print("Saved:",output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.manifest,a.out)
