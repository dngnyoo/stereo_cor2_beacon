"""Reproducible acquisition and parser for official SOHO/LASCO CDAW v2 catalogs.

Downloads monthly text files from:
  https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL_ver2/text_ver/univYYYY_MM.txt
Preserves unmodified raw files and SHA-256 provenance separately from normalized CSVs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

BASE_URL = "https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL_ver2/text_ver"
DEFAULT_MONTHS = ("2009_12", "2010_12", "2024_05")
EVENT_LINE_RE = re.compile(r"^\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}\s+")


def _to_float(token: str) -> float:
    t = token.strip().rstrip("*")
    if t in {"", "----", "-------", "------", "-----", "---", "Halo", "HALO"}:
        return float("nan")
    try:
        return float(t)
    except ValueError:
        return float("nan")


def parse_cdaw_text(text: str, *, source_file: str, source_url: str) -> pd.DataFrame:
    """Parse an official CDAW UNIVERSAL_ver2 monthly text catalog into a DataFrame.

    Preserves missing values as NaN without inventing replacements.
    Never treats 'First Appearance' as physical solar launch time.
    """
    rows = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not EVENT_LINE_RE.match(line):
            continue
        parts = line.split()
        # Official CDAW v2 columns:
        # 0:Date  1:Time  2:CPA(deg or Halo)  3:Width(deg)  4:Linear_Speed(km/s)
        # 5:2nd_Init_Speed  6:2nd_Final_Speed  7:2nd_20R_Speed  8:Accel(m/s^2)
        # 9:Mass(g)  10:KE(erg)  11:MPA(deg)  12+:Remarks
        if len(parts) < 12:
            continue
        date_tok, time_tok = parts[0], parts[1]
        cpa_tok, width_tok = parts[2], parts[3]
        dt_str = f"{date_tok.replace('/', '-')}T{time_tok}Z"
        is_halo = cpa_tok.lower() == "halo"
        cpa = float("nan") if is_halo else _to_float(cpa_tok)
        width = _to_float(width_tok)
        remarks = " ".join(parts[12:]) if len(parts) > 12 else ""
        rem_low = remarks.lower()
        pa_tag = "HALO" if is_halo else (f"PA{int(round(cpa)):03d}" if np.isfinite(cpa) else "PAUNK")
        event_id = f"LASCO_CDAW_{date_tok.replace('/', '')}_{time_tok.replace(':', '')}_{pa_tag}"

        rows.append({
            "event_id": event_id,
            "first_appearance_utc": dt_str,
            "cpa_deg": cpa,
            "angular_width_deg": width,
            "is_halo": bool(is_halo or (np.isfinite(width) and width >= 360.0)),
            "is_partial_halo": bool("partial halo" in rem_low),
            "linear_speed_km_s": _to_float(parts[4]),
            "speed_2nd_init_km_s": _to_float(parts[5]),
            "speed_2nd_final_km_s": _to_float(parts[6]),
            "speed_2nd_20rsun_km_s": _to_float(parts[7]),
            "acceleration_m_s2": _to_float(parts[8]),
            "mass_g": _to_float(parts[9]),
            "kinetic_energy_erg": _to_float(parts[10]),
            "mpa_deg": _to_float(parts[11]),
            "quality_remarks": remarks,
            "is_poor_event": bool("poor event" in rem_low and "very poor event" not in rem_low),
            "is_very_poor_event": bool("very poor event" in rem_low),
            "is_only_c2": bool("only c2" in rem_low),
            "is_only_c3": bool("only c3" in rem_low),
            "measurement_uncertain": bool("*" in line or "uncertain" in rem_low),
            "source_file": source_file,
            "source_line": line_no,
            "source_url": source_url,
        })
    return pd.DataFrame(rows)


def _download_bytes(url: str, timeout: int = 30) -> bytes:
    req = Request(url, headers={"User-Agent": "stereo-cor2-research-validator/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", type=Path, default=Path("external_catalogs/lasco_cdaw"))
    p.add_argument("--months", nargs="+", default=list(DEFAULT_MONTHS))
    args = p.parse_args()

    raw_dir = args.out_root / "raw"
    proc_dir = args.out_root / "processed"
    meta_dir = args.out_root / "metadata"
    doc_dir = args.out_root / "documentation"
    for d in (raw_dir, proc_dir, meta_dir, doc_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest = []
    all_dfs = []
    for ym in args.months:
        fname = f"univ{ym}.txt"
        url = f"{BASE_URL}/{fname}"
        dst = raw_dir / fname
        status = "REUSED"
        if not dst.is_file():
            try:
                data = _download_bytes(url)
                dst.write_bytes(data)
                status = "DOWNLOADED"
            except (HTTPError, URLError, TimeoutError) as exc:
                manifest.append({"month": ym, "url": url, "status": "FAILED", "error": str(exc)})
                print(f"[FAIL] {url}: {exc}")
                continue
        raw_bytes = dst.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        text = raw_bytes.decode("latin-1", errors="replace")
        df = parse_cdaw_text(text, source_file=fname, source_url=url)
        df.to_csv(proc_dir / f"lasco_cdaw_{ym}.csv", index=False)
        all_dfs.append(df)
        manifest.append({
            "month": ym, "file": str(dst), "url": url, "status": status,
            "bytes": len(raw_bytes), "sha256": sha,
            "parsed_events": int(len(df)),
            "fetched_utc": datetime.now(timezone.utc).isoformat(),
        })
        print(f"[{status}] {fname}: {len(df)} events (sha256={sha[:12]})")

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined.to_csv(proc_dir / "lasco_cdaw_benchmark_months.csv", index=False)
        print(f"Combined normalized table: {len(combined)} events")

    # Probe official CDAW documentation / data-gap index pages (best effort).
    probes = {
        "cdaw_cme_list_index.html": "https://cdaw.gsfc.nasa.gov/CME_list/",
        "cdaw_data_gaps_check.txt": "https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL/text_ver/data_gap.txt",
        "cdaw_ver2_index.html": "https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL_ver2/text_ver/",
    }
    probe_results = []
    for name, url in probes.items():
        try:
            body = _download_bytes(url, timeout=20)
            (doc_dir / name).write_bytes(body)
            probe_results.append({"name": name, "url": url, "status": "OK", "bytes": len(body)})
            print(f"[DOC OK] {name} ({len(body)} bytes)")
        except Exception as exc:
            probe_results.append({"name": name, "url": url, "status": "UNAVAILABLE", "error": str(exc)})
            print(f"[DOC UNAVAIL] {name}: {exc}")

    (meta_dir / "download_manifest.json").write_text(json.dumps({
        "catalogs": manifest,
        "documentation_probes": probe_results,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
