"""Show frozen competition, persistent model geometry and actual P04 residuals."""
import argparse
import gzip
import json
from time import perf_counter
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

from experiments.ret_tracking.d31_review import ref,rd_panel,polar,contours,rgba
from experiments.ret_tracking.d32_review import overlay,PENDING_ALPHA,CONFIRMED_ALPHA
from experiments.ret_tracking.d33_review import row_model,ray,trajectory
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.d34_audits import ROOT,patch_decomposition
from experiments.ret_tracking.d34_compete import transport
from experiments.ret_tracking.d33_inputs import load,FOCUS,d29
from experiments.ret_tracking.run_d31 import frame_at,write

TOPICS=("ownership","gaussian_rd","competition","persistent_model","residual_ownership")
SHOW=("C0","C1","C2","C3")


def last_models(record,method):
    r=record["modes"][method]
    return [(s,[t for t in r["trials"] if t["track"]==s["track"]]) for s in r["states"]]


def competition_panel(pic,rad,geo,context,ax,summary,methods):
    for index,(label,cases) in enumerate(methods):
        top=next(((s,t) for s,t in cases if sum(bool(v.get("eligible")) for v in t)>1),None)
        if top is None:
            top=next(((s,t) for s,t in cases if any(v.get("accepted") for v in t)),None)
        if top is None and cases:
            top=cases[0]
        rd_panel(ax[index],pic[::-1],f"{label} · frozen prediction and update domain")
        if top is None:
            summary.text(0,1.-index*.31,f"{label} · no active candidate",va="top",fontsize=8)
            continue
        state,trials=top
        color=rgba(state["track"],False)
        ray(ax[index],state["cpa"],rad,geo,color)
        for angle in state["bounds"] or []:
            ray(ax[index],angle,rad,geo,color,"--")
        ray(ax[index],state["old"]["pa"],rad,geo,"yellow",":")
        from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
        xx,yy=pa_r_to_xy(state["old"]["pa"],state["predicted_px"],geo.sx,geo.sy)
        ax[index].scatter(xx,yy,c="yellow",marker="x",s=25)
        detail=[f"{label}  T{state['track']}  anchor Pair {context.pairs[state['anchor'][0]]}  "
                f"old {state['old']['pa']:g}° / {state['old']['velocity']:g} km/s"]
        for t in trials[:4]:
            detail.append(f"G{t['component']}  S2={t['s2']:.4f}  raw={t['absolute']:.1f}  "
                          f"J={t['aligned']:.3f}  {t['reason']}")
            if t["accepted"]:
                ray(ax[index],t["accepted"]["pa"],rad,geo,"cyan")
        summary.text(0,1.-index*.31,"\n".join(detail),va="top",fontsize=8)


def overview(path,topic,d,rd,i,fit,events,arrays,rad,rsun,sampler,scale):
    x,keep,_,frame=frame_at(d,i,fit[i])
    rec=events[i]
    image=ref.fig.rd_image(rd,i)
    masks=sampler.support(d.valid[i],rd.valid[i])
    q=np.where(masks,sampler.sample(frame.q),np.nan)
    if topic in ("ownership","gaussian_rd"):
        fig,ax=plt.subplots(2,2,figsize=(10.3,7.7),layout="constrained")
        for a,m in zip(ax.flat,SHOW):
            s,p=arrays[m]
            rd_panel(a,overlay(image,s[i],p[i])[::-1],f"{m} · science {(s[i]>0).sum()} · pending {(p[i]>0).sum()}")
            if topic=="gaussian_rd":
                contours(a,q,rec["modes"][m]["objects"],scale,rad,rd.geometry)
    elif topic=="competition":
        fig,ax=plt.subplots(2,3,figsize=(14,7.6),layout="constrained")
        a=list(ax.flat)
        rd_panel(a[0],image[::-1],"Canonical RD — unmodified")
        for j,m in enumerate(("C1","C2","C3")):
            s,p=arrays[m]
            rd_panel(a[j+3],overlay(image,s[i],p[i])[::-1],f"{m} P04 · science {(s[i]>0).sum()} · pending {(p[i]>0).sum()}")
            contours(a[j+3],q,rec["modes"][m]["objects"],scale,rad,rd.geometry)
        a[1].axis("off")
        competition_panel(image,rad,rd.geometry,d,a[3:],a[1],[(m,last_models(rec,m)) for m in ("C1","C2","C3")])
        # Preserve the scientific overlays while adding model rays.
        for j,m in enumerate(("C1","C2","C3")):
            s,p=arrays[m]
            a[j+3].images[-1].set_data(overlay(image,s[i],p[i])[::-1])
            a[j+3].set_title(f"{m} · frozen rays · scientific {(s[i]>0).sum()} · pending {(p[i]>0).sum()}")
        total=d.evidence[i]
        polar(a[2],np.where(d.valid[i],total,np.nan),rad,"Positive RET and actual Q contours",scale)
        for j,v in enumerate(frame.q):
            if v.max(initial=0)>scale*.08:
                a[2].contour(rad,d.pa,v,[scale*.08],linewidths=.7)
            if v.any():
                ai,ri=np.unravel_index(v.argmax(),v.shape)
                a[2].text(rad[ri],d.pa[ai],f"G{j}",color="white")
    elif topic=="persistent_model":
        fig,ax=plt.subplots(2,3,figsize=(14,7.2),layout="constrained")
        for j,m in enumerate(("C1","C2","C3")):
            sc,pn=arrays[m]
            rd_panel(ax[0,j],overlay(image,sc[i],pn[i])[::-1],f"{m} · confirmed {(sc[i]>0).sum()}")
            contours(ax[0,j],q,rec["modes"][m]["objects"],scale,rad,rd.geometry)
            axes=ax[1,j]
            for s,candidates in last_models(rec,m)[:3]:
                col=rgba(s["track"],False)
                t=int(d.times[i])
                before=row_model(s["old"])
                trajectory(axes,before,t,rsun,f"T{s['track']} old",col,"--")
                best=next((u for u in candidates if u["accepted"]),None)
                if best:
                    trajectory(axes,row_model(best["accepted"]),t,rsun,"accepted",col,"-")
                    for h in (best["new_support"] if best["proposed"] and best["accepted"]==best["proposed"] else best["old_support"]):
                        axes.scatter((h["utc"]-t)/6e10,h["predicted_radius"],s=12,c=[col])
            axes.set(title="Radius–time · lines predict, points support",xlabel="Minutes to current",ylabel="Radius (px)",
                     xlim=(-150,5),ylim=(rad[0],rad[-1]))
            if axes.get_legend_handles_labels()[0]:
                axes.legend(fontsize=6)
    else:
        fig,ax=plt.subplots(2,4,figsize=(15,7.2),layout="constrained")
        a=list(ax.flat)
        rd_panel(a[0],image[::-1],"Original RD")
        ids=np.asarray(rec["modes"]["C1"]["ids"],np.int32)
        own,pending=arrays["C1"]
        rd_panel(a[1],overlay(image,own[i],pending[i])[::-1],"C1 complete Q and pending P04")
        contours(a[1],q,rec["modes"]["C1"]["objects"],scale,rad,rd.geometry)
        e=d.evidence[i]
        science=frame.q[ids>0].sum(0)
        other=frame.q[ids==0].sum(0)+x["w"][~keep].sum(0)[:,None]*e
        pictures=(science,other,x["bg"][:,None]*e,x["un"][:,None]*e,e-science)
        titles=("Associated Gaussian Q","Other Gaussian Q","Fitted background","Unexplained","Actual effective residual")
        for ax0,v,title in zip(a[2:7],pictures,titles):
            polar(ax0,np.where(d.valid[i],v,np.nan),rad,title,scale)
        draw=np.full(d.states[i].shape,np.nan)
        scores=patch_decomposition(d,i,x,keep,ids)
        for r in scores:
            draw[r["row"],r["col"]]=1 if r["owner"] else 2 if r["status"]=="residual" else 3
        a[7].imshow(draw,origin="lower",vmin=1,vmax=3,cmap="viridis")
        a[7].set(title="P04 winners · purple science · green residual · yellow other",xlabel="Patch column",ylabel="Patch row")
        if scores:
            b=max(scores,key=lambda r:r["effective_residual"])
            a[7].text(0,-.25,f"Patch {b['patch_id']} · Q={b['confirmed_q']:.2g} · residual={b['effective_residual']:.2g}",
                      transform=a[7].transAxes,fontsize=8)
    fig.suptitle(rd.header(i)+" | B2/F3-100 · scientific and pending layers separate",fontsize=11)
    fig.savefig(path,dpi=77)
    plt.close(fig)


def overlap_figure(path,d,rad,rsun,fit,event,i,scale):
    rec=event[i]
    state,candidates=next(((s,r) for s,r in last_models(rec,"C3") if sum(bool(u["eligible"]) for u in r)>1),(None,[]))
    if state is None:
        return
    a,j=state["anchor"]
    _,_,_,past=frame_at(d,a,fit[a])
    _,_,_,now=frame_at(d,i,fit[i])
    old=past.q[j]
    c=[r for r in candidates if r["eligible"]]
    fig,ax=plt.subplots(len(c),6,figsize=(17.,3.4*len(c)),squeeze=False,layout="constrained")
    for row,(axes,item) in enumerate(zip(ax,c)):
        moved=transport(old,past.valid,now.valid,item["shift_bins"])
        q=now.q[item["component"]]
        v=(old,moved,q,np.minimum(moved,q),np.maximum(moved,q),moved-np.minimum(moved,q))
        labels=("Last associated Q","Transported Q",f"Current G{item['component']}","Shared evidence","Grid union",
                f"Unmatched retained; FOV/invalid loss {item['unmatched_previous_mass']:.1f}")
        for a1,z,t in zip(axes,v,labels):
            polar(a1,z,rad,t,scale)
        axes[0].set_ylabel(f"PA · J={item['aligned']:.3f}")
    fig.suptitle(f"Pair {d.pairs[i]} · frozen {state['old']['velocity']:g} km/s · valid full-mass overlap")
    fig.savefig(path,dpi=90)
    plt.close(fig)


def review(root,day):
    t=perf_counter()
    loc=root/day
    d,rad,rsun,fit,_=load(day,"B2-100")
    rd=ref.d19.d18.Inputs(day)
    z,_,saved,_=ref.read(d29.base.D22,day)
    tune=loc/"B2-100"
    primary=np.flatnonzero(d.target)
    events=[]
    with gzip.open(tune/"decisions.jsonl.gz","rt") as f:
        for r in map(json.loads,f):
            r["modes"]={m:{k:v for k,v in s.items() if k!="hypotheses"} for m,s in r["modes"].items() if m in SHOW}
            events.append(r)
    with np.load(tune/"ownership.npz") as f:
        keys=list(f["methods"])
        science,pending=f["online"],f["pending"]
        arrays={m:(science[keys.index(m)],pending[keys.index(m)]) for m in SHOW}
    sampler=PatchSampling(rd.rd.shape[1:],rd.geometry.sx,rd.geometry.sy,rad)
    assert not np.any((science>0)&(pending>0))
    scale=max(float(d.evidence[primary].max()),1e-12)
    exports=[]
    for topic in TOPICS:
        dest=loc/"animations"/topic
        (dest/"frames").mkdir(parents=True)
        paths=[]
        for i in primary:
            p=dest/"frames"/f"Pair{d.pairs[i]:03d}.png"
            overview(p,topic,d,rd,i,fit,events,arrays,rad,rsun,sampler,scale)
            paths.append(p)
        ref.frames_export(dest,paths,primary,rd,z,saved)
        with ZipFile(dest/"tracking.zip") as f:
            assert all(f.read(p.name)==p.read_bytes() for p in paths)
        meta=dest/"export.json"
        m=json.loads(meta.read_text())
        m["background"]="causal online, fixation and residual scores are diagnostic"
        meta.write_text(json.dumps(m,indent=2))
        exports.append(dict(date=day,topic=topic,frames=len(primary),qc=int((~d.accepted[primary]).sum())))
    out=loc/"figures"
    out.mkdir()
    for i in primary:
        pair=int(d.pairs[i])
        if (day=="20101212" and 35<=pair<=44) or pair in (49,55,106,112,113,120,122,123):
            overview(out/f"Pair{pair:03d}_competition.png","competition",d,rd,i,fit,events,arrays,rad,rsun,sampler,scale)
        if pair in (37,38,112,113,120):
            overview(out/f"Pair{pair:03d}_residual.png","residual_ownership",d,rd,i,fit,events,arrays,rad,rsun,sampler,scale)
        if pair in FOCUS[day]:
            overlap_figure(out/f"Pair{pair:03d}_overlap.png",d,rad,rsun,fit,events,i,scale)
    write(loc/"verified_exports.csv",exports)
    (loc/"render_config.json").write_text(json.dumps(dict(seconds=perf_counter()-t,pending_alpha=PENDING_ALPHA,
        confirmed_alpha=CONFIRMED_ALPHA,absolute_scale=scale)))
    print(day,"visualized",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--date",choices=d29.DAYS,required=True)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    review(ROOT/a.run_id,a.date)


if __name__=="__main__":
    main()
