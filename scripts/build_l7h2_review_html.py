#!/usr/bin/env python3
"""L7-H2: Build standalone local HTML blinded review interface for all 135 cases."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import pandas as pd

OUT_ROOT = Path("results/l7_case_visualization_001")

GROUP_ORDER = [
    ("1_S1_ISOLATED", "1. Verified Simple & Isolated CMEs"),
    ("2_S2_FAST", "2. Fast CMEs (≥1,000 km/s)"),
    ("3_S3_SLOW", "3. Slow CMEs (≤300 km/s)"),
    ("4_S4_FAINT", "4. Faintness Screening Candidates"),
    ("5_S5_S6_HALO", "5. Halo & Partial Halo CMEs"),
    ("6_S7_NARROW", "6. Narrow CMEs (≤30°)"),
    ("7_S8_S9_MULT_COMPLEX", "7. Multiple & Complex CMEs"),
    ("8_S10_QUIET", "8. Catalog-Quiet Periods"),
    ("9_L7_DISAGREE", "9. L7 Disagreement Cases"),
    ("10_HIST", "10. Historical Regression Cases"),
]


def assign_group(suite: str, category: str) -> str:
    if suite == "HISTORICAL_REGRESSION" or "HIST" in category:
        return "10_HIST"
    if suite == "L7_DIAGNOSTIC_60":
        return "9_L7_DISAGREE"
    if suite == "FAINT_SCREENING" or category == "S4_FAINT_SCREENING":
        return "4_S4_FAINT"
    if category == "S1_SIMPLE_ISOLATED":
        return "1_S1_ISOLATED"
    if category == "S2_FAST_GE1000":
        return "2_S2_FAST"
    if category == "S3_SLOW_LE300":
        return "3_S3_SLOW"
    if category in ("S5_FULL_HALO", "S6_PARTIAL_HALO"):
        return "5_S5_S6_HALO"
    if category == "S7_NARROW_LE30":
        return "6_S7_NARROW"
    if category in ("S8_MULTIPLE_WITHIN_2H", "S9_COMPLEX_CANDIDATE"):
        return "7_S8_S9_MULT_COMPLEX"
    if category == "S10_QUIET_PERIOD":
        return "8_S10_QUIET"
    return "9_L7_DISAGREE"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    args = p.parse_args()
    out = args.out_dir

    q = pd.read_csv(out / "case_visual_review_queue.csv")
    vis = pd.read_csv(out / "case_visualization_inventory.csv")
    fa = pd.read_csv(out / "frame_extraction_audit.csv")
    ts_range = fa.groupby("case_id")["end_time"].agg(["min", "max"]).reset_index()
    m = q.merge(vis, on="case_id", how="left").merge(ts_range, on="case_id", how="left")

    cases = []
    for _, r in m.iterrows():
        cid = str(r["case_id"])
        safe_cid = cid.replace(":", "_")
        grp = assign_group(str(r["suite"]), str(r["category"]))
        cases.append({
            "case_id": cid,
            "safe_cid": safe_cid,
            "group": grp,
            "suite": str(r["suite"]),
            "category": str(r["category"]),
            "is_pilot": bool(r.get("is_pilot", False)),
            "years": str(r.get("years_x", r.get("years", ""))),
            "n_frames": int(r["n_frames_rendered"]) if pd.notna(r.get("n_frames_rendered")) else int(r.get("n_rd_frames_mapped", 0)),
            "n_families": int(r["n_active_families"]) if pd.notna(r.get("n_active_families")) else 0,
            "vmin": float(r["rd_display_vmin_dns"]) if pd.notna(r.get("rd_display_vmin_dns")) else None,
            "vmax": float(r["rd_display_vmax_dns"]) if pd.notna(r.get("rd_display_vmax_dns")) else None,
            "t_start": str(r["min"])[:19] if pd.notna(r.get("min")) else "",
            "t_end": str(r["max"])[:19] if pd.notna(r.get("max")) else "",
            "rd_png": f"../cases/{safe_cid}/rd_only/contact_sheet_rd_only.png",
            "seg_png": f"../cases/{safe_cid}/segmentation/contact_sheet_segmentation.png",
            "gif": f"../cases/{safe_cid}/animation/evolution.gif",
            "kin_png": f"../cases/{safe_cid}/kinematics/kinematics_review.png",
            "case_dir": f"../cases/{safe_cid}/",
        })

    # Sort by group order then case_id
    g_rank = {k: i for i, (k, _) in enumerate(GROUP_ORDER)}
    cases.sort(key=lambda x: (g_rank.get(x["group"], 99), x["case_id"]))

    group_json = json.dumps(GROUP_ORDER)
    cases_json = json.dumps(cases)

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>STEREO-A COR2 — L7-H2 Blinded Case Review ({len(cases)} cases)</title>
<style>
  body {{ margin:0; font-family: system-ui, -apple-system, sans-serif; background:#0f172a; color:#e2e8f0; display:flex; height:100vh; }}
  #sidebar {{ width:320px; border-right:1px solid #334155; display:flex; flex-direction:column; background:#111827; }}
  #sidebar header {{ padding:12px; border-bottom:1px solid #334155; }}
  #sidebar select, #sidebar input {{ width:100%; box-sizing:border-box; margin-top:6px; padding:6px 8px; background:#1e293b; color:#e2e8f0; border:1px solid #475569; border-radius:6px; }}
  #caseList {{ flex:1; overflow-y:auto; padding:6px; }}
  .item {{ padding:8px 10px; margin-bottom:4px; border-radius:6px; cursor:pointer; font-size:12.5px; border:1px solid transparent; display:flex; justify-content:space-between; align-items:center; }}
  .item:hover {{ background:#1e293b; }}
  .item.active {{ background:#0369a1; border-color:#38bdf8; }}
  .badge {{ font-size:10px; padding:2px 6px; border-radius:10px; background:#334155; }}
  .badge.done {{ background:#15803d; }}
  #main {{ flex:1; display:flex; flex-direction:column; overflow:hidden; }}
  #topbar {{ padding:10px 16px; border-bottom:1px solid #334155; display:flex; gap:8px; align-items:center; flex-wrap:wrap; background:#0f172a; }}
  button {{ padding:6px 11px; border-radius:6px; border:1px solid #475569; background:#1e293b; color:#e2e8f0; cursor:pointer; font-size:12.5px; }}
  button.active {{ background:#0284c7; border-color:#38bdf8; }}
  button:hover {{ background:#334155; }}
  #workspace {{ flex:1; display:flex; overflow:hidden; }}
  #viewer {{ flex:1; overflow:auto; padding:14px; text-align:center; }}
  #viewer img {{ max-width:100%; border:1px solid #334155; border-radius:6px; background:#000; }}
  #reviewPane {{ width:330px; border-left:1px solid #334155; padding:14px; overflow-y:auto; background:#111827; font-size:13px; }}
  #reviewPane label {{ display:block; margin:6px 0; cursor:pointer; }}
  #reviewPane select, #reviewPane textarea, #reviewPane input[type=text] {{ width:100%; box-sizing:border-box; margin-top:4px; padding:6px; background:#1e293b; color:#e2e8f0; border:1px solid #475569; border-radius:6px; }}
  #contextBox {{ margin-top:10px; padding:8px; background:#1e293b; border:1px dashed #64748b; border-radius:6px; font-size:12px; display:none; }}
  .muted {{ color:#94a3b8; font-size:11.5px; }}
</style>
</head>
<body>
<div id="sidebar">
  <header>
    <div><strong>L7-H2 Case Review</strong> <span class="muted">({len(cases)} cases)</span></div>
    <select id="groupFilter"><option value="ALL">All 10 Review Groups</option></select>
    <input id="searchBox" type="text" placeholder="Search case_id..."/>
    <div style="margin-top:8px;display:flex;gap:6px;">
      <button onclick="exportCSV()">Export CSV</button>
      <button onclick="exportJSON()">Export JSON</button>
    </div>
  </header>
  <div id="caseList"></div>
</div>
<div id="main">
  <div id="topbar">
    <button onclick="step(-1)">&larr; Prev</button>
    <button onclick="step(1)">Next &rarr;</button>
    <strong id="curTitle" style="margin:0 8px;"></strong>
    <button id="tab-rd" class="active" onclick="setMode('rd')">RD-Only (Blinded)</button>
    <button id="tab-seg" onclick="setMode('seg')">Segmentation</button>
    <button id="tab-gif" onclick="setMode('gif')">Animation (GIF)</button>
    <button id="tab-kin" onclick="setMode('kin')">Kinematics</button>
    <button onclick="toggleContext()">Reveal Context / Catalog Details</button>
    <a id="dirLink" href="#" target="_blank" style="color:#38bdf8;font-size:12px;margin-left:auto;">Case Folder</a>
  </div>
  <div id="workspace">
    <div id="viewer">
      <div id="metaLine" class="muted" style="margin-bottom:8px;"></div>
      <img id="mainImg" src="" alt="Case visualization"/>
    </div>
    <div id="reviewPane">
      <h4 style="margin:0 0 8px 0;">Blinded Human Assessment</h4>
      <div class="muted">Status: saved locally in browser (blank by default). Export CSV/JSON when finished.</div>
      <hr style="border-color:#334155;"/>
      <label><input type="checkbox" id="chk_cme"/> CME-like outward motion</label>
      <label><input type="checkbox" id="chk_faint"/> Faint transient</label>
      <label><input type="checkbox" id="chk_streamer"/> Streamer-associated structure</label>
      <label><input type="checkbox" id="chk_noise"/> Background / noise-like structure</label>
      <label><input type="checkbox" id="chk_frag"/> Possible fragmentation</label>
      <label><input type="checkbox" id="chk_merge"/> Possible merging</label>
      <div style="margin-top:8px;">Segmentation quality
        <select id="sel_segq">
          <option value="">(unreviewed)</option>
          <option value="GOOD">Good</option>
          <option value="PARTIAL">Partial</option>
          <option value="POOR">Poor</option>
          <option value="NA">N/A (no mask)</option>
        </select>
      </div>
      <div style="margin-top:8px;">Confidence
        <select id="sel_conf">
          <option value="">(unreviewed)</option>
          <option value="HIGH">High</option>
          <option value="MEDIUM">Medium</option>
          <option value="LOW">Low</option>
        </select>
      </div>
      <div style="margin-top:8px;">Reviewer initials
        <input type="text" id="txt_rev" placeholder="e.g. DY"/>
      </div>
      <div style="margin-top:8px;">Reviewer notes
        <textarea id="txt_notes" rows="4" placeholder="Morphology, timing, artifacts..."></textarea>
      </div>
      <button style="margin-top:10px;width:100%;background:#0284c7;" onclick="saveCurrent()">Save Review for Case</button>
      <div id="contextBox"></div>
    </div>
  </div>
</div>
<script>
const GROUPS = {group_json};
const CASES = {cases_json};
const STORE_KEY = 'stereo_cor2_l7h2_reviews_v1';
let reviews = JSON.parse(localStorage.getItem(STORE_KEY) || '{{}}');
let filtered = [...CASES];
let curIdx = 0;
let mode = 'rd';
let contextVisible = false;

const gf = document.getElementById('groupFilter');
GROUPS.forEach(([k, label]) => {{
  const opt = document.createElement('option');
  opt.value = k; opt.textContent = label;
  gf.appendChild(opt);
}});

function applyFilter() {{
  const g = gf.value;
  const q = document.getElementById('searchBox').value.trim().toLowerCase();
  filtered = CASES.filter(c => (g === 'ALL' || c.group === g) && (!q || c.case_id.toLowerCase().includes(q)));
  curIdx = 0;
  renderList();
  renderCurrent();
}}
gf.onchange = applyFilter;
document.getElementById('searchBox').oninput = applyFilter;

function renderList() {{
  const el = document.getElementById('caseList');
  el.innerHTML = '';
  filtered.forEach((c, i) => {{
    const div = document.createElement('div');
    div.className = 'item' + (i === curIdx ? ' active' : '');
    const done = !!reviews[c.case_id]?.saved_at;
    div.innerHTML = `<span>${{c.case_id}}</span><span class="badge ${{done ? 'done' : ''}}">${{done ? 'DONE' : c.n_frames + 'f'}}</span>`;
    div.onclick = () => {{ curIdx = i; renderList(); renderCurrent(); }};
    el.appendChild(div);
  }});
}}

function setMode(m) {{
  mode = m;
  ['rd','seg','gif','kin'].forEach(k => document.getElementById('tab-'+k).classList.toggle('active', k===m));
  renderCurrent();
}}
function toggleContext() {{
  contextVisible = !contextVisible;
  document.getElementById('contextBox').style.display = contextVisible ? 'block' : 'none';
}}
function step(d) {{
  if (!filtered.length) return;
  curIdx = (curIdx + d + filtered.length) % filtered.length;
  renderList(); renderCurrent();
}}

function renderCurrent() {{
  if (!filtered.length) {{ document.getElementById('curTitle').textContent = 'No matching cases'; return; }}
  const c = filtered[curIdx];
  document.getElementById('curTitle').textContent = c.case_id;
  document.getElementById('dirLink').href = c.case_dir;
  const src = mode === 'rd' ? c.rd_png : mode === 'seg' ? c.seg_png : mode === 'gif' ? c.gif : c.kin_png;
  document.getElementById('mainImg').src = src;
  document.getElementById('metaLine').textContent = `Frames: ${{c.n_frames}} | UTC: ${{c.t_start}} .. ${{c.t_end}} | Display scale: [${{c.vmin}}, ${{c.vmax}}] DN/s`;
  document.getElementById('contextBox').innerHTML =
    `<strong>Hidden Context (unblinded)</strong><br/>Suite: ${{c.suite}}<br/>Category: ${{c.category}}<br/>Group: ${{c.group}}<br/>Years: ${{c.years}}<br/>Active E12 families: ${{c.n_families}}<br/>Pilot: ${{c.is_pilot}}`;
  const r = reviews[c.case_id] || {{}};
  document.getElementById('chk_cme').checked = !!r.cme_like;
  document.getElementById('chk_faint').checked = !!r.faint_transient;
  document.getElementById('chk_streamer').checked = !!r.streamer_assoc;
  document.getElementById('chk_noise').checked = !!r.noise_like;
  document.getElementById('chk_frag').checked = !!r.possible_frag;
  document.getElementById('chk_merge').checked = !!r.possible_merge;
  document.getElementById('sel_segq').value = r.seg_quality || '';
  document.getElementById('sel_conf').value = r.confidence || '';
  document.getElementById('txt_rev').value = r.reviewer || '';
  document.getElementById('txt_notes').value = r.notes || '';
}}

function saveCurrent() {{
  if (!filtered.length) return;
  const c = filtered[curIdx];
  reviews[c.case_id] = {{
    case_id: c.case_id,
    cme_like: document.getElementById('chk_cme').checked,
    faint_transient: document.getElementById('chk_faint').checked,
    streamer_assoc: document.getElementById('chk_streamer').checked,
    noise_like: document.getElementById('chk_noise').checked,
    possible_frag: document.getElementById('chk_frag').checked,
    possible_merge: document.getElementById('chk_merge').checked,
    seg_quality: document.getElementById('sel_segq').value,
    confidence: document.getElementById('sel_conf').value,
    reviewer: document.getElementById('txt_rev').value,
    notes: document.getElementById('txt_notes').value,
    saved_at: new Date().toISOString(),
  }};
  localStorage.setItem(STORE_KEY, JSON.stringify(reviews));
  renderList();
}}

function download(name, text, mime) {{
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {{type: mime}}));
  a.download = name; a.click();
}}
function exportJSON() {{
  download('l7h2_human_reviews.json', JSON.stringify(reviews, null, 2), 'application/json');
}}
function exportCSV() {{
  const cols = ['case_id','cme_like','faint_transient','streamer_assoc','noise_like','possible_frag','possible_merge','seg_quality','confidence','reviewer','notes','saved_at'];
  const lines = [cols.join(',')];
  CASES.forEach(c => {{
    const r = reviews[c.case_id] || {{case_id: c.case_id}};
    lines.push(cols.map(k => JSON.stringify(r[k] ?? '')).join(','));
  }});
  download('l7h2_human_reviews.csv', lines.join('\\n'), 'text/csv');
}}

renderList();
renderCurrent();
</script>
</body>
</html>
"""
    out_html = out / "review" / "index.html"
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    print(f"[OK] Wrote {out_html} ({len(cases)} cases, {out_html.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
