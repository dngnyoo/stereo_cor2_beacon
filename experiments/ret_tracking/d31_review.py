"""State-aware canonical RD overlays and native search diagnostics."""
import argparse
import json
from time import perf_counter
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.run_d31 import OUT,D30,SOURCE,NATIVE,FOCUS,d29,frame_at,patch,pending_patch,records,write
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec,WINDOW

TOPICS=("ownership","gaussian_rd","ridge_tracking","global_search","causal_3d")
LEVELS=(.08,.22,.50)
ALPHA=(.53,.24)


def rgba(identity,pending):
    c=ref.fig.rgb(np.array(identity),3)/255.
    return .48+.52*c if pending else c


def fill(image,confirmed,pending,display=True):
    rgb=image.copy()
    pending=np.where(confirmed>0,0,pending)
    for grid,alpha,is_pending in ((pending,ALPHA[1],True),(confirmed,ALPHA[0],False)):
        if is_pending and not display:
            continue
        grid=np.repeat(np.repeat(grid,4,axis=0),4,axis=1)[::-1]
        mask=grid>0
        if mask.any():
            rgb[mask]=np.rint((1-alpha)*rgb[mask]+255*alpha*rgba(grid[mask],is_pending)).astype(np.uint8)
    return rgb


def polar(ax,value,rad,title,scale,cmap="magma"):
    ax.imshow(value,origin="lower",extent=(rad[0],rad[-1],0,360),
              aspect="auto",cmap=cmap,vmin=0,vmax=scale,interpolation="nearest")
    ax.set(title=title,xlabel="Radius (px)",ylabel="PA (deg)")


def colors(row):
    state=row["state"]
    tid=row["track"]
    return (rgba(tid or row["group"],not tid) if state!="ambiguous" else (.92,.63,.2),
            "-" if tid else "--",
            f"T{tid}" if tid else ("ambiguous" if state=="ambiguous" else
                f"P{row['group']} [{row.get('support', (row.get('fit') or {}).get('n',1))}/3]"))


def rd_panel(ax,image,title):
    ax.imshow(image,origin="lower",extent=(-.5,255.5,-.5,255.5),interpolation="nearest")
    ax.set(title=title,xlim=(-.5,255.5),ylim=(-.5,255.5))
    ax.set_axis_off()


def contours(ax,cart,rows,scale,rad,geom):
    for field,row in zip(cart,rows):
        col,style,label=colors(row)
        levels=[scale*a for a in LEVELS if scale*a<np.nanmax(field,initial=0) and scale*a>np.nanmin(field,initial=0)]
        if levels:
            ax.contour(field,levels,colors=[col],linestyles=style,linewidths=1)
        valid=np.isfinite(field)
        if valid.any() and np.nanmax(field)>0:
            y,x=np.unravel_index(np.nanargmax(field),field.shape)
            ax.text(np.clip(x,8,223),np.clip(y,9,240),label,color=col,fontsize=7,
                    bbox=dict(facecolor="black",alpha=.65,pad=1,edgecolor="none"))


def rays(ax,params,rows,radius,geom):
    for p,row in zip(params,rows):
        c,sty,_=colors(row)
        for angle in (p[0]-p[1],p[0],p[0]+p[1]):
            x,y=pa_r_to_xy(angle,radius[[0,-1]],geom.sx,geom.sy)
            ax.plot(x,y,c=c,ls=sty,lw=1 if angle==p[0] else .6)


def render_frame(path,topic,d,rd,i,rad,rsun,models,steps,science,pending,grid,scale,profile_scale,sampler,method):
    x,keep,_,f=frame_at(d,i,models[i])
    z=steps[i]
    current=z["objects"]
    img=ref.fig.rd_image(rd,i)
    ownership=fill(img,science[i],pending[i])
    field_support=sampler.support(d.valid[i],rd.valid[i])
    cart=np.where(field_support,sampler.sample(f.q),np.nan)
    fit=[o for o in current if o.get("fit")]
    selected=[o for o in fit if o["track"]]
    if topic in ("ownership","gaussian_rd"):
        fig,aa=plt.subplots(2,3,figsize=(12.5,7.2),layout="constrained")
        a=list(aa.flat)
        rd_panel(a[0],img[::-1],"A · Canonical signed RD")
        rd_panel(a[1],ownership[::-1],"B · Confirmed + pending P04")
        rd_panel(a[2],img[::-1],"C · Projected Gaussian-owned Q")
        contours(a[2],cart,current,scale,rad,rd.geometry)
        rd_panel(a[3],ownership[::-1],"D · P04 + Gaussian-owned Q")
        contours(a[3],cart,current,scale,rad,rd.geometry)
        if topic=="ownership":
            rd_panel(a[4],np.asarray(ref.fig.patch_overlay(img,d.states[i]==1))[::-1],"E · Detected P04")
            rd_panel(a[5],img[::-1],"F · Angular Gaussian support · CPA and ±σ")
            rays(a[5],f.params,current,rad,rd.geometry)
        else:
            a[4].plot(d.pa,d.projection[i],c="black",lw=1.4,label="Observed")
            a[4].plot(d.pa,x["g"][keep].sum(0)+x["b"],c="#595959",ls=":",label="Fitted total")
            a[4].axhline(x["b"],ls="--",c="#777777",label="Background B")
            live=iter(current)
            for g,p,k,m in zip(x["g"],x["p"],keep,x["m"]):
                col,style,label=colors(next(live)) if k else ("#aaa",":","mass-rejected")
                a[4].plot(d.pa,g,c=col,ls=style,lw=1,label=f"{label} M={m:.0f} PA={p[0]:.0f} σ={p[1]:.0f}")
            a[4].set(title="E · PA Sum and archived fit",xlim=(0,360),ylim=(0,profile_scale),xlabel="PA (deg)")
            a[4].legend(fontsize=6,loc="upper right")
            polar(a[5],np.where(d.valid[i],d.evidence[i],np.nan),rad,"F · Positive RET and selected ridge anchors",scale)
            for o in fit:
                h=o["fit"]
                a[5].scatter(h["radius"],h["angle"],facecolors="none",edgecolors=[colors(o)[0]],s=40)
    elif topic=="global_search":
        fig,aa=plt.subplots(2,3,figsize=(11,6.8),layout="constrained")
        a=list(aa.flat)
        m=grid[i]
        vmax=(.15,14.,2000.,100.)
        for ax,field,title,mx in zip(a[:4],(m[0],m[1],m[2]*20,m[3]),
            ("Normalized support at count winner","Distinct observations","Winning outward velocity (km/s)",
             "Qualified velocity count after null comparison"),vmax):
            polar(ax,field,rad,title,mx)
        rd_panel(a[4],ownership[::-1],"Published and pending P04")
        a[5].axis("off")
        lines=[f"v {h['velocity']:g}  PA {h['angle']:g}  n {h['n']}  duplicates {h.get('alternatives',0)}  {h.get('decision','')}"
               for h in z["hypotheses"][:12]]
        a[5].text(0,1,"Ranked memberships\n"+"\n".join(lines),va="top",fontsize=8)
        for o in fit:
            h=o["fit"]
            a[0].scatter(h["radius"],h["angle"],facecolors="none",edgecolors=[colors(o)[0]])
    else:
        fig=plt.figure(figsize=(11,6.6),layout="constrained")
        aa=[fig.add_subplot(221),fig.add_subplot(222),fig.add_subplot(223),
            fig.add_subplot(224,projection="3d" if topic=="causal_3d" else None)]
        rd_panel(aa[0],ownership[::-1],"RD + state-aware P04")
        contours(aa[0],cart,current,scale,rad,rd.geometry)
        first=max(0,int(np.searchsorted(d.times,int(d.times[i])-WINDOW)))
        minutes=(d.times[first:i+1]-d.times[i])/6e10
        aa[1].imshow(d.projection[first:i+1].T,origin="lower",aspect="auto",
                     extent=(minutes[0]-.5,.5,0,360),cmap="magma",vmin=0,vmax=profile_scale)
        aa[1].set(title="Causal observed PA Sum",xlabel="Minutes",ylabel="PA")
        aa[2].set(title="Selected radius–time hypotheses",xlabel="Minutes",ylabel="Radius (px)")
        if topic=="causal_3d":
            aa[3].set(xlabel="PA",ylabel="Radius",zlabel="Minutes",title="Actual sampled Gaussian-owned Q")
            for frame,minute in zip(range(first,i+1),minutes):
                _,_,_,hist=frame_at(d,frame,models[frame])
                for v in hist.q:
                    n=np.flatnonzero(v.ravel()>0)
                    if len(n):
                        take=n[np.argsort(v.ravel()[n])[-36:]]
                        pa_ind,rad_ind=np.unravel_index(take,v.shape)
                        aa[3].scatter(d.pa[pa_ind],rad[rad_ind],np.full(len(take),minute),s=7,
                                      c=v.ravel()[take],cmap="magma",vmin=0,vmax=scale)
        else:
            aa[3].set(title="Selected motion-aligned radial profiles",xlabel="Aligned radius (px)",ylabel="Minutes")
        for row in fit:
            h=row["fit"]
            ws=h.get("support",h.get("witnesses",[]))
            ws=[w for w in ws if w.get("supports",True)]
            if not ws:
                continue
            delta=np.array([(w["utc"]-int(d.times[i]))/6e10 for w in ws])
            shift=kms_to_px_per_sec(h["velocity"],rsun)*delta*60
            col,sty,label=colors(row)
            aa[2].plot(delta,h["radius"]+shift,ls=sty,c=col,marker="o",ms=3,
                       label=f"{label} · {h['velocity']:g} km/s · n={h['n']}")
            if topic=="causal_3d":
                aa[3].plot(np.full(len(delta),h["angle"]),h["radius"]+shift,delta,c=col,ls=sty)
            else:
                for w,t,s in zip(ws,delta,shift):
                    _,_,_,hist=frame_at(d,w["frame"],models[w["frame"]])
                    v=hist.q[w["component"]].sum(0)
                    aa[3].plot(rad-s,t+v/max(profile_scale,1e-12)*12,c=col,ls=sty,lw=.7)
        if fit and aa[2].get_legend_handles_labels()[0]:
            aa[2].legend(fontsize=7)
    fig.suptitle(f"{rd.header(i)} | {method} | solid confirmed · dashed diagnostic",fontsize=11)
    fig.savefig(path,dpi=78)
    plt.close(fig)


def review(root,day):
    tick=perf_counter()
    loc=root/day
    d,_,rad,rsun,*_=d29.prior.load(day)
    rd=ref.d19.d18.Inputs(day)
    sampler=PatchSampling(d.rd_shape if hasattr(d,"rd_shape") else rd.rd.shape[1:],rd.geometry.sx,rd.geometry.sy,rad)
    z,_,saved,_=ref.read(d29.base.D22,day)
    primary=np.flatnonzero(d.target)
    models=[x for x in records(SOURCE/day/"models.jsonl.gz") if x["method"]=="F3-100"]
    traces=records(loc/"G1/decisions.jsonl.gz")
    steps=[r["methods"]["M4"] for r in traces]
    with np.load(loc/"G1/ownership.npz") as v:
        i=list(v["methods"]).index("M4")
        science=v["online_confirmed_ownership"][i]
        pending=v["pending_diagnostic_ownership"][i]
    np.testing.assert_array_equal((science>0)&(pending>0),False)
    assert fill(ref.fig.rd_image(rd,primary[0]),science[primary[0]],pending[primary[0]],display=False).shape==(256,256,3)
    with np.load(loc/"G1/search_maps.npz") as store:
        grid=store["maps"]
    scale=max(float(d.evidence[primary].max()),1e-12)
    profile_scale=max(float(np.nanmax(d.projection[primary])),1e-12)*1.25
    out=[]
    for topic in TOPICS:
        host=loc/"animations"/topic
        (host/"frames").mkdir(parents=True)
        files=[]
        for i in primary:
            p=host/"frames"/f"Pair{d.pairs[i]:03d}.png"
            render_frame(p,topic,d,rd,i,rad,rsun,models,steps,science,pending,grid,scale,profile_scale,sampler,"D31 G1/M4")
            files.append(p)
        ref.frames_export(host,files,primary,rd,z,saved)
        meta=host/"export.json"
        metadata=json.loads(meta.read_text())
        metadata["background"]="causal online, pending diagnostic has no scientific ownership"
        meta.write_text(json.dumps(metadata,indent=2))
        with ZipFile(host/"tracking.zip") as f:
            assert all(f.read(p.name)==p.read_bytes() for p in files)
        out.append(dict(date=day,topic=topic,frames=len(primary),qc=int((~d.accepted[primary]).sum())))
    focus=loc/"d30_retrofit"
    focus.mkdir()
    old=records(D30/day/"G1_decisions.jsonl.gz")
    old_steps=[r["ridge"]["T4"] for r in old]
    with np.load(D30/day/"G1_ownership.npz") as store:
        baseline=store["online"][list(store["methods"]).index("T4")]
    p0=np.zeros_like(baseline)
    for i in primary:
        if d.pairs[i] not in FOCUS[day]:
            continue
        x,keep,_,_=frame_at(d,i,models[i])
        route=old_steps[i]["objects"]
        ids=np.asarray(old[i]["ids"]["T4"],np.int32)
        np.testing.assert_array_equal(baseline[i],patch(d,i,x,keep,ids)[0])
        p0[i]=pending_patch(d,i,x,keep,route,baseline[i])
        render_frame(focus/f"Pair{d.pairs[i]:03d}.png","gaussian_rd",d,rd,i,rad,rsun,models,old_steps,baseline,p0,
                     None,scale,profile_scale,sampler,"D30 archived G1/T4")
    g=loc/"G1"/f"Pair{NATIVE[day]:03d}_M4_grid.npz"
    figures=loc/"figures"
    figures.mkdir()
    if g.exists():
        with np.load(g) as f:
            fig,axes=plt.subplots(2,3,figsize=(12,7),layout="constrained")
            for ax,v in zip(axes.flat,(20,100,240,400,800,1600)):
                k=int(np.argmin(abs(f["velocity"]-v)))
                polar(ax,f["volume"][k],rad,f"{f['velocity'][k]:g} km/s",.15)
            fig.savefig(figures/f"Pair{NATIVE[day]:03d}_velocity_slices.png",dpi=100)
            plt.close(fig)
    write(loc/"verified_exports.csv",out)
    (loc/"visualization_config.json").write_text(json.dumps(dict(evidence_scale=scale,profile_scale=profile_scale,
        contour_levels=[float(scale*a) for a in LEVELS],confirmed_alpha=ALPHA[0],pending_alpha=ALPHA[1],
        visualization_seconds=perf_counter()-tick)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",required=True,choices=d29.DAYS)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    review(OUT/a.run_id,a.date)


if __name__=="__main__":
    main()
