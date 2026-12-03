"""Canonical comparisons of angular fits, whole-Q fields, and missed-CME stages."""
import argparse
import json
from time import perf_counter
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d31_review import rd_panel,polar,contours
from experiments.ret_tracking.d32_review import overlay
from experiments.ret_tracking.d33_review import ray
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.d35_audit import OUT,area
from experiments.ret_tracking.d32_initial import STATIC
from experiments.ret_tracking.d33_inputs import load,d29,records
from experiments.ret_tracking.run_d31 import frame_at,write

BASE=("gaussian_fitting","gaussian_spatial","gaussian_rd","overlap","ownership")
EXTRA=("missed_cme_audit","independent_ridge_audit","upper_left_comparison")
DISPLAY=("O0","O1-0.003","O2-0.01","O3-0.01")
COLOR=("#d55e00","#0072b2","#009e73","#cc79a7","#e69f00","#56b4e9")


def cart(ax,bg,p,rad,geo):
    rd_panel(ax,bg[::-1],"Angular boundaries and whole Q")
    for j,z in enumerate(p):
        color=COLOR[j%len(COLOR)]
        for factor,style in ((0,"-"),(1,"--"),(2,":")):
            angles=(z[0],) if not factor else (z[0]-factor*z[1],z[0]+factor*z[1])
            for a in angles:
                ray(ax,a,rad,geo,color,style,.65)


def profile(ax,pa,y,z,k,title):
    p=z["p"][k]
    g=z["g"][k]
    total=g.sum(0)+z["b"]
    ax.plot(pa,y,c="black",lw=1.2,label="Observed")
    ax.plot(pa,total,c="#666",ls="--",label="Fitted")
    ax.plot(pa,y-total,c="#b17e55",lw=.6,label="Signed residual")
    ax.axhline(z["b"],c="#888",ls=":",lw=.9,label="B")
    for j,(g0,p0,mass) in enumerate(zip(g,p,z["m"][k])):
        color=COLOR[j%len(COLOR)]
        ax.plot(pa,g0,linewidth=1.,c=color,label=f"G{j} {p0[0]:.1f}±{p0[1]:.1f}°, M={mass:.0f}")
    ax.set(title=title,xlim=(0,360),xlabel="PA (deg)")
    ax.legend(fontsize=6,loc="upper right")


def render(root,day):
    start=perf_counter()
    loc=root/day
    d,rad,rsun,_,_=load(day,"B2-100")
    rd=ref.d19.d18.Inputs(day)
    sampler=PatchSampling(rd.rd.shape[1:],rd.geometry.sx,rd.geometry.sy,rad)
    z,_,saved,_=ref.read(d29.base.D22,day)
    it=np.flatnonzero(d.target)
    models=records(loc/"fitting/models.jsonl.gz")
    rows={m:[r["model"] for r in models if r["mode"]==m] for m in DISPLAY}
    with np.load(loc/"tracking/ownership.npz") as f:
        order=list(f["methods"])
        scientific,pending=f["online"],f["pending"]
        arrays={m:(scientific[order.index(m)],pending[order.index(m)]) for m in DISPLAY}
    assert not np.any((scientific>0)&(pending>0))
    trail=records(loc/"tracking/decisions.jsonl.gz")
    steps={m:[r for r in trail if r["mode"]==m] for m in DISPLAY}
    ov=pd.read_csv(loc/"fitting/overlap.csv")
    summary=pd.read_csv(loc/"fitting/fit_summary.csv")
    scale=max(float(d.evidence[it].max()),1e-12)
    rect_scale=scale
    if day=="20101212":
        aud=loc/"missed_cme_audit"
        st=pd.read_csv(aud/"upper_left_stage_audit.csv").set_index("pair")
        witness=pd.read_csv(aud/"upper_left_available_only_discovery.csv")
        time=pd.read_csv(d29.prior.OUT.parent/"ret_d32_initial_evidence_preservation/v01"/day/"rd_timetable.csv")
        with np.load(d29.base.D22/day/"inputs.npz") as f:
            positive=f["polar"][0].transpose(0,2,1)
        archives={}
        for k in (0,3):
            with np.load(STATIC/"v01"/day/f"S{k}-P/evidence.npz") as f:
                archives[k]={key:f[key] for key in ("outward","static","signed","n_eff")}
        rect_scale=max(float(np.nanmax(archives[0]["outward"][it])),scale)
    else:
        st=witness=None
    def draw(path,topic,i,local=False):
        pair=int(d.pairs[i])
        im=ref.fig.rd_image(rd,i)
        mask=sampler.support(d.valid[i],rd.valid[i])
        view={m:frame_at(d,i,rows[m][i]) for m in DISPLAY}
        if topic in BASE:
            fig,ax=plt.subplots(2,2,figsize=(11.8,7.7),layout="constrained")
            for a,m in zip(ax.flat,DISPLAY):
                x,k,_,f=view[m]
                snap=rows[m][i]
                label=f"{m} · K={snap['accepted']} · R={snap['r']:.3g}"
                sci,pend=arrays[m]
                image=overlay(im,sci[i],pend[i])
                if topic=="gaussian_fitting":
                    profile(a,d.pa,d.projection[i],x,k,label)
                elif topic=="overlap":
                    q=ov[(ov.pair==pair)&(ov["mode"]==m)]
                    a.axis("off")
                    lines=[label,"pair       min         cosine     contained     interval    Q IoU"]
                    lines.extend(f"G{r.a} / G{r.b}    {r.O1:.3f}       {r.O2:.3f}       {r.O3:.3f}       {r.angular_containment:.3f}      {r.spatial_q_iou:.3f}"
                                 for r in q.itertuples())
                    a.text(.05,.91,"\n".join(lines),va="top",fontfamily="monospace",fontsize=8)
                elif topic=="gaussian_spatial":
                    e=np.where(d.valid[i],d.evidence[i],np.nan)
                    polar(a,e,rad,label,scale)
                    for j,(p,v) in enumerate(zip(f.params,f.q)):
                        c=COLOR[j%len(COLOR)]
                        if v.max(initial=0)>.08*scale:
                            a.contour(rad,d.pa,v,[.08*scale],colors=[c],linewidths=1.)
                        for offset in (0,-1,1,-2,2):
                            val=(p[0]+offset*p[1])%360
                            a.axhline(val,c=c,lw=.55,ls="-" if offset==0 else "--" if abs(offset)==1 else ":")
                else:
                    if topic=="gaussian_rd":
                        cart(a,image,f.params,rad,rd.geometry)
                        contours(a,np.where(mask,sampler.sample(f.q),np.nan),steps[m][i]["objects"],scale,rad,rd.geometry)
                    else:
                        rd_panel(a,image[::-1],label)
                    a.set_title(label+f" · P04={int((sci[i]>0).sum())}")
        elif topic=="upper_left_comparison":
            fig,ax=plt.subplots(2,2,figsize=(11.8,7.4),layout="constrained")
            for a,m in zip(ax.flat,DISPLAY):
                sc,pe=arrays[m]
                rd_panel(a,overlay(im,sc[i],pe[i])[::-1],m)
                x,k,_,f=view[m]
                for pa in (20,80):
                    ray(a,pa,rad,rd.geometry,"yellow","--")
                contours(a,np.where(mask,sampler.sample(f.q),np.nan),steps[m][i]["objects"],scale,rad,rd.geometry)
        else:
            fig,axes=plt.subplots(3,4,figsize=(17,10.5),layout="constrained")
            a=list(axes.flat)
            x,k,_,f=view["O0"]
            sc,pe=arrays["O0"]
            rd_panel(a[0],im[::-1],"Canonical RD and diagnostic wedge")
            for deg in (20,80):
                ray(a[0],deg,rad,rd.geometry,"yellow","--")
            ar=archives[3 if time["first"].iloc[i] else 0]
            fields=[positive[i],ar["outward"][i],ar["static"][i],ar["signed"][i],d.evidence[i]]
            titles=["ST0 positive input","Matched outward winner","Matched Maximum Static","Signed difference","Final positive RET"]
            for b,e,t in zip(a[1:6],fields,titles):
                if t=="Signed difference":
                    b.imshow(e,origin="lower",extent=(rad[0],rad[-1],0,360),aspect="auto",
                             vmin=-rect_scale,vmax=rect_scale,cmap="coolwarm")
                    b.set_title(t)
                else:
                    polar(b,e,rad,t,rect_scale if not local else max(float(np.nanmax(e,initial=0)),1e-9))
            profile(a[6],d.pa,d.projection[i],x,k,"O0 actual PA Sum and Gaussian fit")
            rd_panel(a[7],overlay(im,sc[i],pe[i])[::-1],"Scientific and pending · projected Q")
            contours(a[7],np.where(mask,sampler.sample(f.q),np.nan),steps["O0"][i]["objects"],scale,rad,rd.geometry)
            polar(a[8],d.evidence[i],rad,"Native evidence and selected diagnostic ridges",scale)
            target={j for j,p in enumerate(f.params) if 20<=p[0]<=80}
            lines=[]
            for o in steps["O0"][i]["objects"]:
                if o["component"] in target:
                    h=o.get("fit") or {}
                    lines.append(f"G{o['component']} · P{o['group']} [{o['support']}/3] · {h.get('decision','no ridge')}")
                    if "angle" in h:
                        a[8].scatter(h["radius"],h["angle"],s=44,c="cyan",marker="x")
            a[9].axis("off")
            a[9].text(0,.95,"Current target Gaussian decision\n"+"\n".join(lines),va="top",fontsize=8)
            a[10].axis("off")
            w=witness[witness.pair==pair]
            lines=[f"{r.diagnostic} · n={r.n} · PA={r.angle:g} · {r.velocity:g} km/s" for r in w.head(11).itertuples()]
            a[10].text(0,.95,"Counterfactual available-only native search\n"+"\n".join(lines),va="top",fontsize=8)
            a[11].axis("off")
            if pair in st.index:
                r=st.loc[pair]
                a[11].text(0,.95,f"Outward {r.outward:.0f} · Static {r.static:.0f}\nFinal target RET {r.final:.0f}\n"
                    f"Target P04 science {r.scientific_p04} · pending {r.pending_p04}\n"
                    f"{r.earliest_verified_block.replace('_',' ')}",va="top",fontsize=8)
        fig.suptitle(rd.header(i)+f" | {topic.replace('_',' ')}"+(" | diagnostic local scale" if local else ""))
        fig.savefig(path,dpi=78)
        plt.close(fig)
    exports=[]
    for topic in (*BASE,*(EXTRA if day=="20101212" else ())):
        dest=loc/"animations"/topic
        (dest/"frames").mkdir(parents=True)
        files=[]
        for i in it:
            p=dest/"frames"/f"Pair{d.pairs[i]:03d}.png"
            draw(p,topic,i)
            files.append(p)
        ref.frames_export(dest,files,it,rd,z,saved)
        with ZipFile(dest/"tracking.zip") as f:
            assert all(f.read(p.name)==p.read_bytes() for p in files)
        meta=dest/"export.json"
        meta.write_text(json.dumps(dict(json.loads(meta.read_text()),background="causal online; H1/H2 diagnostic only"),indent=2))
        exports.append(dict(date=day,topic=topic,frames=len(it),qc=int((~d.accepted[it]).sum())))
    out=loc/"figures"
    out.mkdir()
    for i in it:
        pair=int(d.pairs[i])
        if day=="20101212" and pair in (36,37,42,43):
            draw(out/f"Pair{pair:03d}_dashboard.png","missed_cme_audit",i)
            draw(out/f"Pair{pair:03d}_local.png","missed_cme_audit",i,True)
        if pair in (37,112,113,120):
            draw(out/f"Pair{pair:03d}_gaussians.png","gaussian_fitting",i)
    if day=="20101212":
        fig,ax=plt.subplots(2,2,figsize=(12,7),layout="constrained")
        for a,key in zip(ax.flat,("outward","static","final","target_q")):
            a.plot(st.index,st[key],marker="o",lw=1)
            a.set(title=key,xlabel="RET Pair",ylabel="Target-sector mass")
        fig.savefig(out/"target_timeline.png",dpi=110);plt.close(fig)
    a=summary[summary.target&summary.valid]
    fig,ax=plt.subplots(1,3,figsize=(12,3.5),layout="constrained")
    for fam in ("O1","O2","O3"):
        p=a[a["mode"].str.startswith(fam)].groupby("lambda_")[["k","r","containment_max"]].mean()
        for ax0,key in zip(ax,("k","r","containment_max")):
            ax0.plot(p.index,p[key],marker="o",label=fam)
            ax0.set(xscale="log",title=key,xlabel="λ")
            ax0.legend(fontsize=7)
    fig.savefig(out/"penalty_sensitivity.png",dpi=105);plt.close(fig)
    write(loc/"verified_exports.csv",exports)
    (loc/"render_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,fixed_spatial_scale=scale)))
    print(day,"rendered",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    p.add_argument("--date",choices=d29.DAYS,required=True)
    a=p.parse_args()
    render(OUT/a.run_id,a.date)


if __name__=="__main__":
    main()
