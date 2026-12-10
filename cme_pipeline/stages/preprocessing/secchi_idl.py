"""Opt-in SECCHI IDL-derived partial calibration (No-MSB).

References: SolarSoft scc_img_trim.pro v2.4, scc_sebip.pro v1.16,
get_biasmean.pro v1.8, get_exptime.pro v1.3. Not full SECCHI_PREP.
Invalid precommission bounds are rejected, not silently repaired.
"""
from pathlib import Path
from collections import Counter

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


def parse_ip_operations(text):
    text = str(text)
    if not 58 <= len(text) <= 60:
        raise ValueError("Expected 58-60 characters in IP_00_19")
    ops = [int(text.rjust(60)[i:i+3]) for i in range(0, 60, 3)]
    if ops.count(117) == 1:
        ops = ops[ops.index(117):]
        ops += [0] * (20 - len(ops))
    return tuple(ops)


def correct_sebip(image, header):
    """Reverse documented SEB operations in IDL order; update IP history."""
    ops = parse_ip_operations(header["IP_00_19"])
    header["IP_00_19"] = "".join(f"{op:3d}" for op in ops)
    c = Counter(ops)
    flag = header["DIV2CORR"]
    if isinstance(flag, (bool, np.bool_)):
        already = bool(flag)
    elif str(flag).strip().upper() in ("T", "TRUE", "F", "FALSE"):
        already = str(flag).strip().upper() in ("T", "TRUE")
    else:
        raise ValueError(f"Invalid DIV2CORR: {flag!r}")
    out = np.asarray(image, dtype=np.float32).copy()
    out *= 2.0 ** max(0, c[1] - int(already))
    if c[2]:
        out **= 2.0 ** c[2]
    out *= 64.0 ** (c[16] + c[17])
    out *= 4.0 ** c[50]
    if float(header["IPSUM"]) > 1:
        out *= 4.0 ** c[53]
    for op in range(82, 89):
        out *= float(2 ** (op - 81)) ** c[op]
    out *= 3.0 ** c[118]
    header.add_history("SECCHI IDL-derived SEBIP v1.16")
    return out


def get_biasmean(header):
    """IDL bias rule, including its literal substring checks."""
    text = str(header["IP_00_19"])
    if any(token in text for token in ("103", " 37", " 38")):
        return 0.0
    bias = float(header["BIASMEAN"])
    if str(header["DETECTOR"]).startswith("HI"):
        bias -= bias / float(header["N_IMAGES"])
    if float(header["OFFSETCR"]) > 0:
        return 0.0
    ipsum = float(header["IPSUM"])
    if ipsum > 1:
        bias *= 4.0 ** (ipsum - 1)
    if not np.isfinite(bias):
        raise ValueError("Nonfinite bias")
    return bias


def trim_image(image, header):
    """Crop the CCD valid region in NumPy (row, column) order."""
    if image.ndim != 2 or image.shape != (header["NAXIS2"], header["NAXIS1"]):
        raise ValueError("FITS shape mismatch")
    x0, x1 = int(header["DSTART1"])-1, int(header["DSTOP1"])
    y0, y1 = int(header["DSTART2"])-1, int(header["DSTOP2"])
    if not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]):
        raise ValueError("Invalid trim bounds; PRECOMMCORRECT not implemented")
    if (x0, x1, y0, y1) == (0, image.shape[1], 0, image.shape[0]):
        return image, header
    out = image[y0:y1, x0:x1].copy()
    ny, nx = out.shape
    b = 2 ** (float(header["SUMMED"]) - 1)
    header["R1COL"] += int(x0*b)
    header["R2COL"] = header["R1COL"] + int(nx*b)-1
    header["R1ROW"] += int(y0*b)
    header["R2ROW"] = header["R1ROW"] + int(ny*b)-1
    for axis, shift, n in ((1, x0, nx), (2, y0, ny)):
        header[f"DSTART{axis}"] = 1
        header[f"DSTOP{axis}"] = n
        header[f"NAXIS{axis}"] = n
        for suffix in ("", "A"):
            key = f"CRPIX{axis}{suffix}"
            if key in header:
                header[key] -= shift
    w = WCS(header)
    center = w.all_pix2world([[(nx-1)/2, (ny-1)/2]], 0)[0]
    # Astropy may normalize WCS units; retain native header units.
    from astropy import units as u
    for i, key in enumerate(("XCEN", "YCEN")):
        unit = header.get(f"CUNIT{i+1}")
        header[key] = float((center[i] * u.Unit(w.wcs.cunit[i])).to_value(u.Unit(unit))) if unit else float(center[i])
    header.add_history("SECCHI IDL-derived trim v2.4; NumPy axes")
    return out, header


def calibrate_no_msb(path: Path):
    """Native resolution only; no photometric calibration or binning."""
    with fits.open(path, memmap=False) as hdul:
        image = np.asarray(hdul[0].data, dtype=np.float32).copy()
        header = hdul[0].header.copy()
    image, header = trim_image(image, header)
    exposure = float(header["EXPTIME"])
    if not np.isfinite(exposure) or exposure <= 0:
        raise ValueError(f"Invalid EXPTIME: {path}")
    # Apply nonlinear SEBIP inversion in raw DN, before exposure normalization.
    image = correct_sebip(image, header)
    bias = get_biasmean(header)
    image -= bias
    image /= exposure
    header["BUNIT"] = "DN/s"
    header["EXPNORM"] = True
    header["SEBIPAPP"] = True
    header["MSBAPP"] = False
    header["CMADBKG"] = False
    header["BIASDN"] = bias
    header["CALMETH"] = "secchi_idl_no_msb"
    WCS(header).celestial
    return image, header


def block_reduce(image, factor, *, mode):
    """Experimental numerical primitive; no implicit physical scaling/WCS.

    Not used by the production calibration path until brightness validation.
    """
    if factor not in (1, 2, 4, 8) or image.ndim != 2 or any(n % factor for n in image.shape):
        raise ValueError("Unsupported block reduction")
    h, w = image.shape
    blocks = image.reshape(h//factor, factor, w//factor, factor)
    if mode == "sum":
        return blocks.sum(axis=(1, 3))
    if mode == "mean":
        return blocks.mean(axis=(1, 3))
    raise ValueError("Specify sum or mean")


def reduce_to_256(image, header, detector_mask):
    """E12 approved resolution policy; return image, header, valid mask.

    1024 frames must be excluded in the input manifest, never silently
    substituted here. Native metadata (IPSUM, SUMMED, BIASDN) describe
    acquisition/calibration and are retained; BINFACT records resampling.
    """
    n = image.shape[0]
    if image.shape != (n, n) or n not in (256, 512, 2048):
        raise ValueError(f"E12 unsupported or excluded calibrated shape: {image.shape}")
    from cme_pipeline.stages.preprocessing.north_up_preprocessing import downsample_static_mask
    k = n // 256
    valid = downsample_static_mask(detector_mask, shape=(n,n))
    if k == 1:
        return image, header, valid & np.isfinite(image)
    h = header.copy()
    source = WCS(header).celestial
    if source.has_distortion:
        raise ValueError("Distorted WCS cannot use simple block reduction")
    for suffix in ("", "A"):
        if "CRPIX1"+suffix not in h:
            continue
        for axis in (1,2):
            p = f"CRPIX{axis}{suffix}"
            h[p] = .5 + (h[p]-.5)/k
            d = f"CDELT{axis}{suffix}"
            if d in h:
                h[d] *= k
        for i in (1,2):
            for j in (1,2):
                key = f"CD{i}_{j}{suffix}"
                if key in h:
                    h[key] *= k
    h["NAXIS1"] = h["NAXIS2"] = 256
    h["DSTART1"] = h["DSTART2"] = 1
    h["DSTOP1"] = h["DSTOP2"] = 256
    h["BINFACT"] = k
    h.add_history(f"E12 calibrated DN/s block sum {k}x{k}; native acquisition metadata retained")
    xy = np.array([[0,0],[127,127],[255,255],[0,255],[255,0]],float)
    delta = source.all_pix2world(k*(xy+.5)-.5,0)-WCS(h).celestial.all_pix2world(xy,0)
    delta[:,0] = (delta[:,0]+180)%360-180
    if not np.isfinite(delta).all() or np.max(np.abs(delta)) > 1e-8:
        raise ValueError("Block-sum WCS validation failed")
    good = block_reduce((valid & np.isfinite(image)).astype(np.float32), k, mode="mean") == 1.
    out = block_reduce(image,k,mode="sum")
    good &= np.isfinite(out)
    out[~good] = np.nan
    return out,h,good
