"""Fixed-scale stage audit and actual evidence contours in canonical RD geometry."""
import argparse
from functools import lru_cache
from pathlib import Path

import contourpy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.d33_inputs import records
from experiments.ret_tracking.d40_overlay import Overlay,age_factor,composite,track_color
from experiments.ret_tracking.d40_review import export
from experiments.ret_tracking.run_d40 import Inputs,D38
from experiments.ret_tracking.d40a_audit import Audit,D40,OUT,DAY,TARGET,C

LEVELS=(.10,.25,.50,.75)
FOCUS_TOPICS={"gaussian_coverage_audit":"coverage_dashboard","ret_stage_comparison":"polar_evidence",
    "angular_gaussian_fitting":"gaussian_fit","ownership_decomposition":"ownership",
    "rd_q_contour":"contours","rd_age_faded_contours":"age_faded_contours","rd_attribution_contours":"rd_attribution_contours"}
FULL_TOPICS=("rd_q_contour","rd_age_faded_contours","rd_attribution_contours")


def title(d,i):
    ns=pd.Timestamp(int(d.utc[i]),unit="ns",tz="UTC")
    return f"Pair {d.pair[i]:03d} | {ns:%Y-%m-%d %H:%M:%S UTC} | {d.meta.qc.iloc[i]}"


def quant(x,q):
    v=np.abs(x[np.isfinite(x)])
    return float(np.quantile(v,q)) if v.size and np.any(v) else 1.


def polar(ax,d,value,label,scale,units="RET score",signed=False,roi=None):
    im=ax.imshow(value,origin="lower",extent=(float(d.rad[0]),float(d.rad[-1]),0,360),aspect="auto",
        cmap="coolwarm" if signed else "magma",vmin=-scale if signed else 0,vmax=scale)
    ax.set(title=label,xlabel="Radius (native px)",ylabel="PA (°)",ylim=(0,180))
    if roi is not None and roi.any():
        ax.contour(d.rad,d.pa,roi.astype(float),[.5],colors=["cyan"],linewidths=.65)
    ax.figure.colorbar(im,ax=ax,shrink=.8,label=units)


def cart(ax,img,label,roi=None):
    ax.imshow(img[::-1],origin="lower")
    ax.set(title=label,xticks=[],yticks=[])
    if roi is not None and roi.any():
        ax.contour(roi.astype(float),[.5],colors=["cyan"],linewidths=.75)


def ray(ax,d,pa,color,ls):
    x,y=pa_r_to_xy(pa,np.asarray([d.rad[0],d.rad[-1]]),d.sx,d.sy)
    ax.plot(x,y,color=color,ls=ls,lw=.8)


def numerical_contour(ax,v,scale,relative,color=None,alpha=1.):
    if v is None or not np.isfinite(v).any():
        return
    size=float(np.nanmax(v))
    for j,f in enumerate(LEVELS):
        level=f*(size if relative else scale)
        if 0<level<size:
            ax.contour(v,[level],colors=[color or ["#6df6ff","#ffca22","#ff906b","#fff6f5"][j]],
                       linewidths=.8+(.2*j),alpha=alpha)


def fit_plot(ax,a,z,i):
    d=a.d; m=z["model"]; y=d.projection[i]
    ax.plot(d.pa,y,label="Original full PA Sum Y",color="black")
    ax.plot(d.pa,m["b"]+m["g"].sum(axis=0),label="B+ΣG",ls="--",color="darkorange")
    ax.axhline(m["b"],label=f"B={m['b']:.2f}",ls=":",lw=.8)
    ax.plot(d.pa,y-m["b"]-m["g"].sum(axis=0),label="Signed residual",lw=.7,color="#707070")
    for j,g in enumerate(m["g"]):
        c,s,amp=m["p"][j]
        ax.plot(d.pa,g,label=f"G{j}/T{z['ids'][j]} {amp:.1f}, {c:.1f}° ±{s:.1f}°, Q={m['m'][j]:.0f}",lw=.9)
    ax.fill_between(d.pa,0,1,where=a.roi.any(axis=1),transform=ax.get_xaxis_transform(),alpha=.11,color="cyan")
    ax.set(xlim=(0,360),xlabel="PA (°)",ylabel="RET PA Sum",title=f"Frozen F3 · R={d.fits[i]['r']:.4f}")
    ax.legend(fontsize=6,ncol=2)


def ownership_plot(ax,a,z):
    d=a.d; m=z["model"]
    for j,w in enumerate(m["w"]):
        ax.plot(d.pa,w,label=f"G{j} / T{z['ids'][j]}",lw=1.8 if j==z["slot"] else .8)
    ax.plot(d.pa,m["bg"],label="Background",ls="--",lw=1)
    ax.plot(d.pa,m["un"],label="Unexplained",ls=":",lw=1)
    ax.fill_between(d.pa,0,1,where=a.roi.any(axis=1),transform=ax.get_xaxis_transform(),alpha=.1,color="cyan")
    ax.set(xlim=(0,360),ylim=(0,1.03),xlabel="PA (°)",ylabel="O2 ownership fraction",title="Angular ownership")
    ax.legend(fontsize=6,ncol=2)


def radial_plot(ax,a,z,selectors=None):
    d=a.d; f=z["fields"]
    sel=a.roi if selectors is None else a.roi&selectors
    for k in ("outward","static","ret","target_q","other_gaussian_q","background_q","unexplained_q"):
        ax.plot(d.rad,np.nansum(np.where(sel,f[k],np.nan),axis=0),label=k,ls=":" if k=="static" else "-",lw=.8)
    if z["predicted"] is not None:
        ax.axvline(z["predicted"],c="grey",ls="--",lw=.8,label="Predicted radius")
    ax.set(xlabel="Radius (native px)",ylabel="ROI RET profile")
    ax.legend(fontsize=5,ncol=2,loc="upper right")


def audit_figures(root,vertices,outside=False):
    a=Audit(vertices); d=a.d
    out=root/DAY/"figures"
    out.mkdir(exist_ok=outside)
    keep=[int(np.flatnonzero(d.pair==p)[0]) for p in (38,39,40)]
    early=a.stages[0]
    scales=dict(rd=a.rdscale,pre=quant(a.pre[keep],.995),
                ret=quant(np.stack((early["outward"][keep],early["static"][keep],d.ev[keep])),.995))
    scales["fit_q"]=a.qscale
    if not outside:
        pd.DataFrame([scales]).to_csv(root/DAY/"display_scales.csv",index=False)
    focus=np.isin(d.pair,range(33,50))
    for i in np.flatnonzero((d.target&~focus) if outside else focus):
        p=int(d.pair[i])
        z=a.frame(i); f=z["fields"]; 
        def pol(ax,key):
            rd="rd" in key
            pre=key=="preprocessing"
            unit="DN/s" if rd else "Standardized input" if pre else "RET score"
            polar(ax,d,f[key],key.replace("_"," "),scales["rd" if rd else "pre" if pre else "ret"],
                  unit,key in ("signed_rd","signed_ret"),a.roi)
            if z["slot"] is not None:
                c,s,_=z["params"][z["slot"]]
                for k in (0,-1,1,-2,2):
                    ax.axhline((c+k*s)%360,lw=.4,c="lightgreen",ls="-" if k==0 else "--" if abs(k)==1 else ":")
            if z["predicted"] is not None:
                ax.axvline(z["predicted"],lw=.6,c="white",ls="--")
        def cr(ax,key):
            cart(ax,z["rd"],"RD + angular boundaries + Q",a.cart_roi)
            if z["slot"] is None:
                ax.set_title("T6 has no current accepted Gaussian")
                return
            c,s,_=z["params"][z["slot"]]
            for k in (0,-1,1,-2,2):
                ray(ax,d,(c+k*s)%360,"lime","-" if k==0 else "--" if abs(k)==1 else ":")
            numerical_contour(ax,z["cart"].get(key),a.qscale,True)
        def row1(axes):
            cart(axes[0],z["rd"],"Canonical signed RD · diagnostic ROI",a.cart_roi)
            for q,key in zip(axes[1:],("signed_rd","preprocessing","ret")): pol(q,key)
        def row2(axes):
            for q,key in zip(axes,("target_q","other_gaussian_q","background_q","unexplained_q")): pol(q,key)
        def row3(axes):
            fit_plot(axes[0],a,z,i)
            ownership_plot(axes[1],a,z)
            radial_plot(axes[2],a,z)
            cr(axes[3],"q")
        def save(fig,name):
            slot=z["slot"]
            subtitle=f"T6 slot {slot}" if slot is not None else "T6 current association unavailable"
            fig.suptitle(title(d,i)+f" | {subtitle} | diagnostic ROI")
            fig.savefig(out/f"Pair{p:03d}_{name}.png",dpi=130 if p in (38,39,40) else 93)
            plt.close(fig)
        fig,axes=plt.subplots(3,4,figsize=(17,10),layout="constrained")
        for fn,ax in zip((row1,row2,row3),axes): fn(ax)
        save(fig,"coverage_dashboard")
        if p in (38,39,40):
            for j,fn in enumerate((row1,row2,row3),1):
                fig,axes=plt.subplots(1,4,figsize=(17,3.7),layout="constrained")
                fn(axes); save(fig,f"coverage_row{j}")
        fig,axes=plt.subplots(3,4,figsize=(17,10),layout="constrained")
        for q,key in zip(axes.flat,("signed_rd","positive_rd","negative_rd","preprocessing","outward","static",
                    "ret","target_q","other_gaussian_q","background_q","unexplained_q","signed_ret")): pol(q,key)
        save(fig,"polar_evidence")
        fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
        for key in ("positive_rd","negative_rd","absolute_rd"):
            axes[0,0].plot(d.pa,np.nansum(f[key],axis=1),label=key)
        axes[0,0].set(title="Current RD PA sums",xlabel="PA (°)",ylabel="DN/s samples")
        axes[0,0].legend(fontsize=7)
        pp=axes[0,1]
        for k in ("outward","static","ret"):pp.plot(d.pa,np.nansum(f[k],axis=1),label=k)
        pp.set(xlabel="PA (°)",ylabel="RET score samples")
        twin=pp.twinx()
        twin.plot(d.pa,np.nansum(f["preprocessing"],axis=1),ls=":",color="black",label="Preprocessed positive")
        twin.set_ylabel("Standardized samples")
        pp.legend(fontsize=7,loc="upper left")
        fit_plot(axes[1,0],a,z,i); ownership_plot(axes[1,1],a,z)
        save(fig,"gaussian_fit")
        fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
        for ax,key in zip(axes.flat,("ret","target_q","other_confirmed_q","unconfirmed_q","background_q","unexplained_q")):
            pol(ax,key)
        save(fig,"ownership")
        if outside:
            continue
        fig,axes=plt.subplots(2,3,figsize=(13,8),layout="constrained")
        cr(axes[0,0],"q")
        for ax,key in zip(axes.flat[1:5],("q","positive","negative","absolute")):
            cart(ax,z["rd"],key+" relative contours",a.cart_roi)
            numerical_contour(ax,z["cart"].get(key),a.qscale,True)
        cart(axes[1,2],z["rd"],"Q fixed-sequence contours",a.cart_roi)
        numerical_contour(axes[1,2],z["cart"].get("q"),a.qscale,False)
        save(fig,"contours")
        if p in (38,39,40):
            fig,axes=plt.subplots(3,4,figsize=(17,10),layout="constrained")
            for ax,key in zip(axes.flat,("signed_rd","positive_rd","negative_rd","preprocessing","outward","static",
                    "ret","target_q","other_gaussian_q","background_q","unexplained_q","overlay")):
                if key=="overlay": cart(ax,z["all_overlay"],"D40 actual sequence-scale display",a.cart_roi)
                elif key in ("signed_rd","positive_rd","negative_rd"):
                    v=np.where(d.valid[i],d.rd[i],np.nan)
                    v=np.maximum(v,0) if key=="positive_rd" else np.maximum(-v,0) if key=="negative_rd" else v
                    ax.imshow(v,origin="lower",cmap="coolwarm" if key=="signed_rd" else "magma",
                        vmin=-scales["rd"] if key=="signed_rd" else 0,vmax=scales["rd"])
                    ax.contour(a.cart_roi.astype(float),[.5],colors=["cyan"],linewidths=.65)
                    ax.set(title=key+" · DN/s",xticks=[],yticks=[])
                else:
                    field=f[key]
                    support=d.sampler.support(np.isfinite(field),d.valid[i])
                    val=np.where(support,d.sampler.sample(np.nan_to_num(field)),np.nan)
                    ax.imshow(val,origin="lower",cmap="magma",vmin=0,
                              vmax=scales["pre"] if key=="preprocessing" else scales["ret"])
                    ax.contour(a.cart_roi.astype(float),[.5],colors=["cyan"],linewidths=.65)
                    ax.set(title=key+(" · standardized" if key=="preprocessing" else " · RET score"),xticks=[],yticks=[])
            save(fig,"cartesian_stages")
            fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
            cart(axes[0],z["all_overlay"],"D40 original composite",a.cart_roi)
            seq=a.qscale; alt=seq*.35
            for ax,scale,label in ((axes[1],seq,"Original scale"),(axes[2],alt,"0.35× scale · display only")):
                alt_image=composite(z["rd"],i,d.utc,a.overlay.rows(i,focus=TARGET),lambda j,k:d.maps(j,k)[1],0,scale)
                cart(ax,alt_image,label,a.cart_roi)
                numerical_contour(ax,z["cart"].get("q"),scale,True)
            save(fig,"opacity_comparison")
            fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
            c,s=(z["params"][z["slot"],:2] if z["slot"] is not None else (50.,30.))
            diff=abs((d.pa-c+180)%360-180)
            for ax,sel,label in zip(axes.flat,(np.ones(len(d.pa),bool),diff<=s,(diff>s)&(diff<=2*s),diff>2*s),
                    ("ROI all","Central ±σ","Shoulders","Lateral outside ±2σ")):
                radial_plot(ax,a,z,sel[:,None])
                ax.set_title(label)
                extra=ax.twinx()
                for key in ("positive_rd","negative_rd"):
                    extra.plot(d.rad,np.nansum(np.where(a.roi&sel[:,None],f[key],np.nan),axis=0),ls="--",lw=.65,label=key)
                extra.set_ylabel("RD DN/s samples")
                extra.legend(fontsize=5,loc="lower right")
            save(fig,"radial_profiles")


def contour_day(root,day):
    d=Inputs(day)
    loc=root/day
    trace=[a for a in records(D40/day/"G0/decisions.jsonl.gz") if a["mode"]=="B0"]
    o=Overlay(trace,d.utc)
    target=np.flatnonzero(d.target)
    assert len(target)==(33 if day==DAY else 43)
    assert day!="20240510" or int((~d.available[target]).sum())==12
    qscale=quant(d.ev[d.ev>0],.99)
    full=[]
    @lru_cache(maxsize=180)
    def get(i,k):
        return d.maps(i,k)[1]
    @lru_cache(maxsize=1500)
    def lines(i,k,field,relative):
        v=get(i,k)[field]
        vmax=float(np.nanmax(v,initial=0))
        g=contourpy.contour_generator(z=np.ma.masked_invalid(v))
        base=vmax if relative else qscale
        return [(f,g.lines(f*base)) for f in LEVELS if 0<f*base<vmax]

    def background(ax,i,filled=False):
        rgb=C.rd_image(d,i)
        if filled:
            trail=composite(rgb,i,d.utc,o.rows(i),get,0,qscale)
            rgb=np.asarray(.55*rgb+.45*trail,dtype=np.uint8)
        cart(ax,rgb,"")

    def draw_line(ax,tid,j,k,i,field=0,rel=True,tag=None):
        age=(int(d.utc[i])-int(d.utc[j]))/1e9
        alpha=float(age_factor(age))
        color=track_color(tid)/255
        for level,parts in lines(j,k,field,rel):
            for p in parts:
                ax.plot(p[:,0],p[:,1],color=color,alpha=alpha,lw=1.05 if j==i else .55,
                        ls="-" if j==i else "--")
            if tag:
                full.append(dict(pair=d.pair[i],witness=d.pair[j],track=tid,slot=k,field=field,level=level,
                    reference="per_observation_relative" if rel else "fixed_sequence_Q",age_minutes=age/60,
                    opacity=alpha,segments=len(parts),display=tag))
        if j==i:
            v=get(j,k)[field]
            if np.nanmax(v,initial=0)>0:
                yy,xx=np.unravel_index(np.nanargmax(v),v.shape)
                ax.text(xx,yy,f"T{tid}",color=color,fontsize=7,backgroundcolor="#1a1a1a")

    for purpose in FULL_TOPICS:
        folder=loc/"animations"/purpose
        frame=folder/"frames"
        frame.mkdir(parents=True)
        files=[]
        for i in target:
            fig,axes=plt.subplots(2,3,figsize=(11,7),layout="constrained")
            a,b,c,e,f,g=axes.flat
            rd_mode=purpose=="rd_attribution_contours"
            if rd_mode:
                options=[("Canonical RD",None),("Positive RD current",1),("Negative magnitude current",2),
                         ("Absolute RD current",3),("Current Q relative",0),("Current Q fixed",0)]
            elif purpose=="rd_age_faded_contours":
                options=[("Canonical RD",None),("V0 full contour history",0),("V0 recent-six",0),
                         ("V0 current only",0),("V1 reduced fill + current contours",0),("V2 angular rays + current Q",0)]
            else:
                options=[("Canonical RD",None),("Current relative Q",0),("Current fixed Q",0),
                         ("Full historical contours",0),("Recent-six historical contours",0),("Current ±σ/±2σ and Q",0)]
            for n,(ax,(name,field)) in enumerate(zip(axes.flat,options)):
                background(ax,i,filled=purpose=="rd_age_faded_contours" and n==4)
                ax.set_title(name)
                if field is None:
                    continue
                h="H1" if (purpose=="rd_age_faded_contours" and n==2) or (purpose=="rd_q_contour" and n==4) else "H0"
                history=(purpose=="rd_age_faded_contours" and n in (1,2)) or (purpose=="rd_q_contour" and n in (3,4))
                for tid,rows in o.rows(i,h).items():
                    for j,k in rows:
                        if j!=i and not history:
                            continue
                        rel=not ((purpose=="rd_q_contour" and n==2) or (rd_mode and n==5))
                        draw_line(ax,tid,j,k,i,field,rel,name if purpose=="rd_age_faded_contours" else None)
                        if not rd_mode and n==5 and j==i:
                            cp,s,_=d.frame(j).params[k]
                            for off in (0,1,-1,2,-2):
                                ray(ax,d,(cp+off*s)%360,track_color(tid)/255,"-" if not off else "--" if abs(off)==1 else ":")
            fig.suptitle(title(d,i)+" | causal confirmation-time backfill")
            p=frame/f"Pair{d.pair[i]:03d}.png"
            fig.savefig(p,dpi=78); plt.close(fig)
            files.append(p)
        export(folder,files)
        pd.DataFrame(dict(pair=d.pair[target],utc=d.utc[target],qc=d.meta.qc.iloc[target].to_numpy(),
                          file=[t.name for t in files])).to_csv(folder/"target_manifest.csv",index=False)
        print(day,purpose,flush=True)
    pd.DataFrame(full).to_csv(loc/"contour_metadata.csv",index=False)


def focus_exports(root):
    loc=root/DAY
    d=Inputs(DAY)
    for topic,name in FOCUS_TOPICS.items():
        dest=loc/"focused_033_049"/topic
        dest.mkdir(parents=True)
        if name in ("age_faded_contours","rd_attribution_contours"):
            topic_src="rd_age_faded_contours" if name=="age_faded_contours" else name
            files=[loc/"animations"/topic_src/"frames"/f"Pair{p:03d}.png" for p in range(33,50)]
        else:
            src=[loc/"figures"/f"Pair{p:03d}_{name}.png" for p in range(33,50)]
            frames=dest/"frames"; frames.mkdir()
            # Standard chronological filenames keep each ZIP usable on its own.
            from shutil import copyfile
            files=[frames/f"Pair{p:03d}.png" for p in range(33,50)]
            for a,b in zip(src,files):
                copyfile(a,b)
        if name in ("age_faded_contours","rd_attribution_contours"):
            from shutil import copyfile
            frames=dest/"frames"; frames.mkdir()
            files=[Path(copyfile(a,frames/a.name)) for a in files]
        export(dest,files)
        ix=np.flatnonzero(np.isin(d.pair,range(33,50)))
        pd.DataFrame(dict(pair=d.pair[ix],utc=d.utc[ix],file=[f.name for f in files])).to_csv(
            dest/"target_manifest.csv",index=False)

def full_diagnostics(root):
    d=Inputs(DAY)
    loc=root/DAY
    selected=np.flatnonzero(d.target)
    for t in ("gaussian_coverage_audit","ret_stage_comparison","angular_gaussian_fitting","ownership_decomposition"):
        folder=loc/"animations"/t
        from shutil import copyfile
        path=folder/"frames"
        path.mkdir(parents=True)
        files=[]
        for i in selected:
            pair=d.pair[i]
            source=loc/"figures"/f"Pair{pair:03d}_{FOCUS_TOPICS[t]}.png"
            files.append(Path(copyfile(source,path/f"Pair{pair:03d}.png")))
        export(folder,files)
        pd.DataFrame(dict(pair=d.pair[selected],utc=d.utc[selected],qc=d.meta.qc.iloc[selected].to_numpy(),
                          file=[f.name for f in files])).to_csv(folder/"target_manifest.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("audit","outside","contours","focus","full"))
    p.add_argument("--date",default=DAY)
    p.add_argument("--run-id",default="v01")
    p.add_argument("--roi-json",type=Path)
    a=p.parse_args()
    root=OUT/a.run_id
    if a.stage in ("audit","outside"):
        import json
        audit_figures(root,json.loads(a.roi_json.read_text()) if a.roi_json else None,a.stage=="outside")
    elif a.stage=="contours":
        contour_day(root,a.date)
    elif a.stage=="focus":
        focus_exports(root)
    else:
        full_diagnostics(root)
