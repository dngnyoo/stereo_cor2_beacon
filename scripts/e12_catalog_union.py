"""P5-F1: immutable annual evaluation union, not a deduplicated catalog."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from cme_pipeline.core.stage_lineage import StageArtifacts
import pandas as pd

EXPECTED_REV = "a705fb81c9d9fc73cd912a41e2986162417bdfa1"
EXPECTED = {"identity": (25423, 230979), "r1": (25477, 249504)}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    require(not a.out.exists(), "Output already exists; choose a new directory")
    provenance = json.loads((a.root/"reports/annual_provenance_002.json").read_text())
    require(provenance["revision"] == EXPECTED_REV, "Unexpected source revision")
    sources = {}
    def load(path):
        sources[str(path.resolve())] = digest(path)
        return pd.read_csv(path, float_precision="round_trip")
    records = []
    for y in range(2007, 2027):
        path = a.root/"reports"/f"e12_{y}_002_completed.json"
        sources[str(path.resolve())] = digest(path)
        r = json.loads(path.read_text())
        require(r["year"] == y and r["status"] == "COMPLETED" and r["revision"] == EXPECTED_REV, f"Invalid completion record {y}")
        for m in EXPECTED:
            require(Path(r[m]).resolve() == (a.runs/f"e12_{y}_{m}_002").resolve(), f"Run path mismatch {y} {m}")
        records.append(r)
    require(sum(r["evaluation_pairs"] for r in records) == 296807, "RD total differs")
    outputs = {}
    summaries = []
    for method, expected in EXPECTED.items():
        events, frames, fullframes = [], [], []
        for y in range(2007, 2027):
            base = a.runs/f"e12_{y}_{method}_002"
            artifacts = StageArtifacts(base, "catalog")
            e = load(artifacts.path("evaluation_events"))
            f = load(artifacts.path("evaluation_frames"))
            h = load(artifacts.path("height_time"))
            require(e.event_id.is_unique, f"Duplicate events {y} {method}")
            def lineage(v):
                ids = ast.literal_eval(str(v))
                require(isinstance(ids, list) and bool(ids) and all(type(i) is int for i in ids) and len(ids)==len(set(ids)), f"Invalid membership {v}")
                return str(y)+":"+",".join(map(str,sorted(ids)))
            e["lineage_key"] = e.member_track_ids.map(lineage)
            require(e.lineage_key.is_unique, f"Duplicate lineage {y} {method}")
            e["global_event_id"] = e.event_id.map(lambda v: f"E12_{y}_{method.upper()}_{v}")
            e["run_year"] = y
            e["method"] = method
            lookup = e.set_index("event_id")
            require(set(f.event_id) == set(e.event_id), f"Evaluation frame coverage {y} {method}")
            h = h[h.event_id.isin(e.event_id)].copy()
            for t in (f,h):
                require(not t.duplicated(["event_id","pair_index"]).any(), f"Duplicate frames {y} {method}")
                require(t.family_id.eq(t.event_id.map(lookup.family_id)).all(), f"Family mismatch {y} {method}")
                t["global_event_id"] = t.event_id.map(lookup.global_event_id)
                t["lineage_key"] = t.event_id.map(lookup.lineage_key)
                t["run_year"] = y
                t["method"] = method
            require(pd.to_datetime(f.timestamp,utc=True,format="mixed").dt.year.eq(y).all(), f"Evaluation time scope {y}")
            require(e.event_id.map(f.groupby("event_id").size()).eq(e.evaluation_frames).all(), f"Evaluation count mismatch {y}")
            require(e.event_id.map(h.groupby("event_id").size()).eq(e.n_observed_frames).all(), f"History count mismatch {y}")
            require(e.event_id.map(h.groupby("event_id").segmented_pixels.sum()).eq(e.total_mask_pixels).all(), f"Pixel total mismatch {y}")
            events.append(e); frames.append(f); fullframes.append(h)
            summaries.append(dict(year=y,method=method,events=len(e),evaluation_frames=len(f),history_frames=len(h)))
        e,f,h = map(lambda items: pd.concat(items,ignore_index=True),(events,frames,fullframes))
        require((len(e),len(f)) == expected, f"Unexpected totals {method}")
        require(e.global_event_id.is_unique and e.lineage_key.is_unique, f"Global key collision {method}")
        outputs[f"{method}_catalog.csv"] = e
        outputs[f"{method}_evaluation_frames.csv"] = f
        outputs[f"{method}_history_frames.csv"] = h
    left = outputs["identity_catalog.csv"]
    right = outputs["r1_catalog.csv"]
    keys = ["lineage_key","global_event_id","event_id","family_id"]
    correspondence = left[keys].merge(right[keys],on="lineage_key",how="outer",suffixes=("_identity","_r1"),indicator=True,validate="one_to_one")
    require(correspondence._merge.value_counts().get("both",0)==25423 and correspondence._merge.value_counts().get("right_only",0)==54 and correspondence._merge.value_counts().get("left_only",0)==0,"Lineage counts differ")
    outputs["event_lineage_map.csv"] = correspondence
    outputs["annual_summary.csv"] = pd.DataFrame(summaries)
    # Keep all boundary candidates as evidence, never as approved merges.
    for name in ("boundary_summary.csv","boundary_candidates.csv","crossing_events.csv","boundary_events.csv"):
        outputs[name] = load(a.root/"reports/p5_e6"/name)
    a.out.mkdir(parents=True,exist_ok=False)
    for name, table in outputs.items():
        table.to_csv(a.out/name,index=False)
    report = dict(status="COMPLETED",policy="annual evaluation union; no boundary merging; full history estimates preserved",annual_provenance=provenance,source_sha256=sources,output_sha256={name:digest(a.out/name) for name in outputs},rows={name:len(t) for name,t in outputs.items()})
    (a.out/"integrity_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["rows"],indent=2))
    print("P5-F1 COMPLETED",a.out)

if __name__ == "__main__":
    main()
