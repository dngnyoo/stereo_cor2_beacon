"""Target-day chronological and within-observation D36 diagnostics."""
import argparse
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d31_review import contours, polar, rd_panel
from experiments.ret_tracking.d32_review import overlay
from experiments.ret_tracking.d33_review import ray
from experiments.ret_tracking.d33_inputs import load, records, d29
from experiments.ret_tracking.d35_review import profile
from experiments.ret_tracking.run_d31 import frame_at
from experiments.ret_tracking.run_d36 import OUT
from experiments.ret_tracking.d36_fit import support
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling

DISPLAY = ("O0","E2","E3","E7")
TOPICS = ("gaussian_fitting","sequential_fitting","angular_exclusion","gaussian_rd",
          "count_ablation","ownership","upper_left_comparison","nested_component_audit")


def render(root, day):
    loc = root/day
    d, rad, _, _, _ = load(day,"B2-100")
    rd = ref.d19.d18.Inputs(day)
    z, _, saved, _ = ref.read(d29.base.D22, day)
    inds = np.flatnonzero(d.target)
    assert len(inds) == (33 if day == "20101212" else 43)
    if day == "20240510":
        assert (~d.accepted[inds]).sum() == 12
    rows = {}
    for a in records(loc/"fitting/models.jsonl.gz"):
        rows.setdefault(a["mode"], {})[a["frame"]] = a["model"]
    histories = {(a["frame"],a["mode"]):a for a in records(loc/"fitting/search.jsonl.gz")}
    stats = pd.read_csv(loc/"fitting/fit_summary.csv")
    with np.load(loc/"tracking/ownership.npz") as f:
        masks = {m: (f["online"][k], f["pending"][k]) for k,m in enumerate(f["methods"])}
    scale = float(d.evidence[inds].max()) or 1.
    sampler = PatchSampling(rd.rd.shape[1:], rd.geometry.sx, rd.geometry.sy, rad)
    decisions = {(a["mode"],a["frame"]):a["objects"] for a in records(loc/"tracking/decisions.jsonl.gz")}
    for topic in (TOPICS if day == "20101212" else TOPICS[:6]):
        out = loc/"animations"/topic
        path = out/"frames"
        path.mkdir(parents=True)
        files = []
        for i in inds:
            pair = int(d.pairs[i])
            fig, axes = plt.subplots(2,2,figsize=(9,6),layout="constrained")
            im = ref.fig.rd_image(rd,i)
            sample = sampler.support(d.valid[i],rd.valid[i])
            modes = DISPLAY if topic != "count_ablation" else ("O0","F3-0","E3","E7")
            for ax,m in zip(axes.flat,modes):
                row = rows[m][i]
                x,k,_,f = frame_at(d,i,row)
                title = f"{m.replace('O0','E0')}   K={row['accepted']}   R={row['r']:.4f}"
                if topic in ("gaussian_fitting","count_ablation"):
                    profile(ax,d.pa,d.projection[i],x,k,title)
                elif topic in ("angular_exclusion","sequential_fitting"):
                    polar(ax,np.where(d.valid[i],d.evidence[i],np.nan),rad,title,scale)
                    h = histories.get((i,m),{})
                    rule = "none" if m == "O0" else "sigma" if m == "E2" else "background"
                    for mask in (support(q,row["background"],d.pa,rule) for q in row["parameters"]):
                        ax.fill_betweenx(d.pa,rad[0],rad[-1],where=mask,color="cyan",alpha=.14)
                    if topic == "sequential_fitting" and h.get("attempts"):
                        chosen = [str(a["seed"]) for a in h["attempts"] if a.get("selected")]
                        ax.set_title(title+" · accepted seed PA: "+", ".join(chosen))
                elif topic == "nested_component_audit":
                    r = stats[(stats.frame == i) & (stats["mode"] == m.replace("O0","E0"))].iloc[0]
                    ax.axis("off")
                    ax.text(.02,.9,f"{title}\n\nProfile containment {r.profile_containment:.3f}\n"
                                 f"Angular containment {r.angular_containment:.3f}\nQ IoU {r.q_iou:.3f}",
                            va="top",transform=ax.transAxes)
                else:
                    s,p = masks[m]
                    rd_panel(ax,overlay(im,s[i],p[i])[::-1],title+f" · P04={np.count_nonzero(s[i])}")
                    angles = (20,80) if topic=="upper_left_comparison" else [q[0] for q in f.params] if topic=="gaussian_rd" else []
                    if topic in ("gaussian_rd","upper_left_comparison"):
                        contours(ax,np.where(sample,sampler.sample(f.q),np.nan),
                                 decisions[m,i],scale,rad,rd.geometry)
                    if topic == "gaussian_rd" and m != "O0":
                        rule = "sigma" if m == "E2" else "background"
                        for q in row["parameters"]:
                            zone = support(q,row["background"],d.pa,rule)
                            for j in np.flatnonzero(zone != np.roll(zone,1)):
                                ray(ax,d.pa[j],rad,rd.geometry,"cyan",":")
                    for deg in angles:
                        ray(ax,deg,rad,rd.geometry,"yellow","--")
            fig.suptitle(rd.header(i))
            png = path/f"Pair{pair:03d}.png"
            fig.savefig(png,dpi=85)
            plt.close(fig)
            files.append(png)
        ref.frames_export(out,files,inds,rd,z,saved)
        with ZipFile(out/"tracking.zip") as f:
            assert all(f.read(p.name)==p.read_bytes() for p in files)
        thumbnails = []
        for file in files:
            with Image.open(file) as img:
                thumbnails.append(img.convert("RGB").resize((230,154)))
        sheet = Image.new("RGB",(230*5,154*((len(thumbnails)+4)//5)), "white")
        for j,img in enumerate(thumbnails):
            sheet.paste(img,(230*(j%5),154*(j//5)))
        sheet.save(out/"contact_sheet.png")
    if day == "20101212":
        for pair in (36,37,42,43):
            i = int(np.flatnonzero(d.pairs==pair)[0])
            h = histories.get((i,"E7"))
            if h is None:
                continue
            out = loc/"steps"/f"Pair{pair:03d}"
            out.mkdir(parents=True)
            files = []
            for step in h["history"]:
                fig,axes = plt.subplots(2,1,figsize=(9,5),layout="constrained")
                a,b = axes
                a.plot(d.pa,d.projection[i],label="Observed")
                a.axhline(step["background"],color="grey",label="B")
                a.legend()
                b.plot(d.pa,step["residual"],label="Signed residual")
                b.fill_between(d.pa,0,1,where=np.logical_not(step["available"]),
                               transform=b.get_xaxis_transform(),color="grey",alpha=.2)
                b.legend()
                fig.suptitle(f"{rd.header(i)} · E7 · K={step['k']}")
                png = out/f"step_{step['k']:02d}.png"
                fig.savefig(png,dpi=95)
                plt.close(fig)
                files.append(png)
            if files:
                ref.fig.export(files,out,"steps")
                with Image.open(out/"steps.gif") as im:
                    assert im.n_frames == len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date",required=True)
    parser.add_argument("--run-id",default="v01")
    args = parser.parse_args()
    render(OUT/args.run_id,args.date)
