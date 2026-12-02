"""Render actual patches, accepted anchors and evaluated persistent model curves."""
import argparse
import gzip
import json
from time import perf_counter
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

from experiments.ret_tracking.d31_review import ref,rd_panel,polar,contours,rgba,colors,LEVELS
from experiments.ret_tracking.d32_review import overlay,PENDING_ALPHA,CONFIRMED_ALPHA
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.d33_inputs import OUT,FOCUS,load,d29
from experiments.ret_tracking.d33_model import Model,distance
from experiments.ret_tracking.run_d31 import frame_at,write

TOPICS=("ownership","gaussian_rd","persistent_model","angular_constraint","motion_history")
MODES=("P0","P1","P2","P4-1")


def row_model(d):
    return Model(**d) if d else None


def ray(ax,angle,rad,geometry,c,ls="-",lw=.8):
    rx,ry=pa_r_to_xy(angle,rad[[0,-1]],geometry.sx,geometry.sy)
    ax.plot(rx,ry,ls=ls,lw=lw,c=c)


def trajectory(ax,model,utc,rsun,label,color,ls,earliest=-150):
    if model is None:
        return
    off=np.array([earliest,0.])
    axis=np.array([model.at(int(utc+t*6e10),rsun) for t in off])
    ax.plot(off,axis,label=f"{label} {model.pa:g}°/{model.velocity:g}",c=color,ls=ls)


def sampleplot(path,topic,d,rd,i,frames,steps,arrays,rad,rsun,scale,profscale,sampler,birth_maps):
    record=steps[i]
    r=record["modes"]
    utc=int(d.times[i])
    pic=ref.fig.rd_image(rd,i)
    x,k,_,frame=frame_at(d,i,frames[i])
    cart=np.where(sampler.support(d.valid[i],rd.valid[i]),sampler.sample(frame.q),np.nan)
    if topic in ("ownership","gaussian_rd"):
        fig,axes=plt.subplots(2,2,figsize=(10,7.8),layout="constrained")
        for ax,m in zip(axes.flat,MODES):
            sci,pend=arrays[m]
            rendered=overlay(pic,sci[i],pend[i])
            rd_panel(ax,rendered[::-1],f"{m} · confirmed {int((sci[i]>0).sum())} · pending {int((pend[i]>0).sum())}")
            if topic=="gaussian_rd":
                contours(ax,cart,r[m]["objects"],scale,rad,rd.geometry)
    elif topic=="angular_constraint":
        fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout="constrained")
        for ax,m in zip(axes.flat,("P4-0.5","P4-1","P4-2","P5-1")):
            scl,pen=arrays[m]
            rd_panel(ax,overlay(pic,scl[i],pen[i])[::-1],f"{m} · anchored on last accepted Gaussian")
            for j,s in enumerate(r[m]["states"]):
                c=rgba(s["track"],False)
                ray(ax,s["cpa"],rad,rd.geometry,c)
                if s["bounds"] and s["domain_bins"]<360:
                    for pa in s["bounds"]:
                        ray(ax,pa,rad,rd.geometry,c,"--")
                ray(ax,s["old"]["pa"],rad,rd.geometry,"yellow",":")
                for trial in r[m]["trials"]:
                    if trial["track"]==s["track"] and trial["proposed"]:
                        accepted=trial["accepted"]==trial["proposed"]
                        ray(ax,trial["proposed"]["pa"],rad,rd.geometry,"cyan" if accepted else "white","-" if accepted else ":",1.)
                ax.text(3,250-13*j,f"T{s['track']} • Pair {d.pairs[s['anchor'][0]]} • {s['domain_bins']} bins",color=c,
                        fontsize=7,backgroundcolor="#161616")
    else:
        fig,axes=plt.subplots(3,3,figsize=(16,10.3),layout="constrained")
        a=list(axes.flat)
        science,pending=arrays["P4-1"]
        combined=overlay(pic,science[i],pending[i])
        rd_panel(a[0],pic[::-1],"Canonical signed RD")
        rd_panel(a[1],combined[::-1],"P4-1σ · P04 science and diagnostic")
        rd_panel(a[2],combined[::-1],"Whole Gaussian-owned Q")
        q=r["P4-1"]
        contours(a[2],cart,q["objects"],scale,rad,rd.geometry)
        rd_panel(a[3],pic[::-1],"Last Gaussian domain · CPA · old PA")
        for s in q["states"]:
            c=rgba(s["track"],False)
            ray(a[3],s["cpa"],rad,rd.geometry,c)
            for angle in s["bounds"] or []:
                ray(a[3],angle,rad,rd.geometry,c,"--")
            ray(a[3],s["old"]["pa"],rad,rd.geometry,"yellow",":")
        a[4].plot(d.pa,d.projection[i],label="Observed PA Sum",c="black")
        a[4].axhline(x["b"],c="#888",ls=":",label="Background")
        for g,o in zip(x["g"][k],q["objects"]):
            c,ls,legend=colors(o)
            a[4].plot(d.pa,g,c=c,ls=ls,label=legend)
        a[4].set(title="Frozen PA Gaussian fits",xlabel="PA (deg)",xlim=(0,360),ylim=(0,profscale))
        a[4].legend(fontsize=6)
        if topic=="motion_history":
            polar(a[5],birth_maps[i,0],rad,"Actual global birth score projection",.15)
        else:
            polar(a[5],np.where(d.valid[i],d.evidence[i],np.nan),rad,"Actual RET evidence and candidate anchors",scale)
        lines=[]
        for s in q["states"][:4]:
            tid=s["track"]
            c=rgba(tid,False)
            a[5].scatter(s["predicted_px"],s["old"]["pa"],marker="x",c=[c])
            t=[T for T in q["trials"] if T["track"]==tid]
            top=next((z for z in t if z["accepted"]),None)
            if top is None:
                top=next((z for z in t if z["proposed"]),t[0] if t else None)
            trajectory(a[6],row_model(s["initial"]),utc,rsun,f"T{tid} initial","#999",":")
            trajectory(a[6],row_model(s["old"]),utc,rsun,f"T{tid} previous",c,"--")
            if top:
                candidate=row_model(top["proposed"])
                if candidate:
                    a[5].scatter(candidate.at(utc,rsun),candidate.pa,edgecolors=[c],facecolors="none")
                    trajectory(a[6],candidate,utc,rsun,"proposed",c,"-.")
                accepted=row_model(top["accepted"])
                if accepted:
                    trajectory(a[6],accepted,utc,rsun,"accepted",c,"-")
                for witness in (top["new_support"] if candidate else top["old_support"]):
                    if witness["qualified"]:
                        a[6].scatter((witness["utc"]-utc)/6e10,witness["predicted_radius"],c=[c],s=8)
                lines.append(f"T{tid} · anchor {d.pairs[s['anchor'][0]]} · {top['reason']} · {top['n_grid']:,} grid lines")
            else:
                lines.append(f"T{tid} · anchor {d.pairs[s['anchor'][0]]} · {s['state']}")
        a[6].set(title="Radius–time · points mark supported samples",xlabel="Minutes to current",ylabel="Radius px",
                 xlim=(-150,4),ylim=(rad[0],rad[-1]))
        if a[6].get_legend_handles_labels()[0]:
            a[6].legend(fontsize=6,loc="upper left")
        for j in range(max(0,i-13),i+1):
            for m in ("P0","P4-1"):
                objects=steps[j]["modes"][m]["objects"]
                _,_,_,past=frame_at(d,j,frames[j])
                for o in objects:
                    if m=="P4-1":
                        p0=past.params[o["component"]]
                        a[7].plot([d.pairs[j]]*2,[p0[0]-p0[1],p0[0]+p0[1]],lw=.8,color="#bbb")
                    if o["track"]:
                        a[7].scatter(d.pairs[j],o["fit"]["angle"],s=14,
                                     marker="x" if m=="P0" else "o",c=[rgba(o["track"],False)])
        a[7].set(title="PA–time · x P0 · o P4-1 · gray Gaussian ±σ",xlabel="Pair",ylabel="PA (deg)",ylim=(0,360))
        a[8].axis("off")
        a[8].text(0,1,"Existing-model decisions\n"+"\n".join(lines)+"\n\n"+
            f"Current support: {len(q['objects'])} Gaussian objects\n"
            f"Confirmed P04: {int((science[i]>0).sum())}\nPending P04: {int((pending[i]>0).sum())}",
            va="top",fontsize=9)
    fig.suptitle(rd.header(i)+" | solid confirmed · dashed pending · prediction is diagnostic",fontsize=11)
    fig.savefig(path,dpi=77)
    plt.close(fig)


def traces(loc):
    used=set((*MODES,"P4-0.5","P4-2","P5-1"))
    out=[]
    with gzip.open(loc/"decisions.jsonl.gz","rt") as f:
        for a in map(json.loads,f):
            a["modes"]={m:{k:v for k,v in r.items() if k!="hypotheses"} for m,r in a["modes"].items() if m in used}
            out.append(a)
    return out


def review(root,day):
    tick=perf_counter()
    loc=root/day
    d,rad,rsun,models,_=load(day,"B2-100")
    rd=ref.d19.d18.Inputs(day)
    z,_,saved,_=ref.read(d29.base.D22,day)
    primary=np.flatnonzero(d.target)
    steps=traces(loc/"B2-100")
    with np.load(loc/"B2-100/ownership.npz") as p:
        a,b=p["online"],p["pending"]
        names=list(p["methods"])
        arrays={m:(a[k],b[k]) for k,m in enumerate(names)}
    assert not np.any((a>0)&(b>0))
    grid=np.load(loc/"B2-100/birth_search_maps.npz")["maps"]
    sampler=PatchSampling(rd.rd.shape[1:],rd.geometry.sx,rd.geometry.sy,rad)
    scale=max(float(d.evidence[primary].max()),1e-12)
    profscale=max(float(np.nanmax(d.projection[primary])),1e-12)*1.2
    args=d,rd,models,steps,arrays,rad,rsun,scale,profscale,sampler,grid
    def draw(p,topic,i):
        sampleplot(p,topic,args[0],args[1],i,*args[2:])
    exports=[]
    for topic in TOPICS:
        p=loc/"animations"/topic
        (p/"frames").mkdir(parents=True)
        images=[]
        for i in primary:
            name=p/"frames"/f"Pair{d.pairs[i]:03d}.png"
            draw(name,topic,i)
            images.append(name)
        ref.frames_export(p,images,primary,rd,z,saved)
        with ZipFile(p/"tracking.zip") as k:
            assert all(k.read(f.name)==f.read_bytes() for f in images)
        meta=p/"export.json"
        manifest=json.loads(meta.read_text())
        manifest["background"]="causal online; pending and predicted trajectories are diagnostic"
        meta.write_text(json.dumps(manifest,indent=2))
        exports.append(dict(date=day,topic=topic,frames=len(primary),qc=int((~d.accepted[primary]).sum())))
    figs=loc/"figures"
    figs.mkdir()
    for i in primary:
        pair=int(d.pairs[i])
        if pair in (35,36,37,38,39,44,49,53,55,56,112,113,120,122):
            if day!="20101212" and pair<100:
                continue
            draw(figs/f"Pair{pair:03d}_dashboard.png","persistent_model",i)
            if pair in (36,37,38,112,113,120):
                draw(figs/f"Pair{pair:03d}_angular.png","angular_constraint",i)
        if pair in (36,38,112,113,120):
            focus=steps[i]["modes"]
            fig,ax=plt.subplots(2,2,figsize=(12,7.2),layout="constrained")
            polar(ax[0,0],grid[i,0],rad,"Native birth score projection",.15)
            polar(ax[0,1],grid[i,2]*20,rad,"Winning outward speed km/s",2000.)
            for a,m in zip(ax[1],("P2","P4-1")):
                for t in focus[m]["trials"]:
                    s=next(s for s in focus[m]["states"] if s["track"]==t["track"])
                    curve=t.get("pa_score")
                    if not curve:
                        continue
                    a.plot(np.asarray(s["domain"]),curve,ls="-" if t["accepted"] else ":",label=f"T{t['track']}/G{t['component']}")
                if a.get_legend_handles_labels()[0]:
                    a.legend(fontsize=6)
                a.set(title=f"{m} best qualified radial/velocity per PA",xlabel="Native PA bin",ylabel="S2 score",xlim=(0,360))
            fig.savefig(figs/f"Pair{pair:03d}_search.png",dpi=85)
            plt.close(fig)
    write(loc/"verified_exports.csv",exports)
    (loc/"render_config.json").write_text(json.dumps(dict(seconds=perf_counter()-tick,pending_alpha=PENDING_ALPHA,
        confirmed_alpha=CONFIRMED_ALPHA,contour_levels=[scale*a for a in LEVELS],evidence_scale=scale)))
    print(day,"visualized",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    p.add_argument("--date",choices=d29.DAYS,required=True)
    a=p.parse_args()
    review(OUT/a.run_id,a.date)


if __name__=="__main__":
    main()
