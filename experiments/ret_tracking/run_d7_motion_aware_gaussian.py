"""Saved-evidence diagnostic replay for angular continuity, motion and births."""
import argparse
from collections import defaultdict
import json
import resource
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from experiments.ret_tracking.d7_sequential_gaussian import Sequential,advect,peak_list,nsse,angular
from experiments.ret_tracking.run_d6h_height_gaussian import OUT as HEIGHT
from experiments.ret_tracking.run_d6_angular_gaussian_tracking import D2I
from experiments.ret_tracking.d6_angular_tracker import Tracker,owners
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs,base,detection,track_color
from experiments.ret_tracking.render_d6_angular_tracking import export
from experiments.ret_tracking.run_d5_angular_profile_fitting import PA,FWHM,components,circular_pa_diff_deg
from experiments.ret_tracking.run_d6_controls import CASES,signals
from experiments.ret_tracking.run_d2g_real_data_diagnostic import load_st0_volume
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec

OUT=D2I.parent/"ret_d7_motion_aware_gaussian_fitting"
WEIGHTS={"T1":0.,"T2":.1,"T2_weight1":1.,"T3":.1}
CONTROLS={"20240503":(100,121,124),"20240510":(132,134,137)}


def weighted_iou(x,y):
    den=np.maximum(x,y).sum()
    return np.minimum(x,y).sum()/den if den else np.nan


class Run:
    def __init__(self,folder):
        self.folder=folder
        self.figures=folder/"figures"
        self.figures.mkdir(parents=True,exist_ok=False)
        self.rows=defaultdict(list)
        self.review={}
        self.replay=[]

    def record(self,table,meta,**values):
        self.rows[table].append(dict(**meta,**values))

    def process(self,scenes,setname,threshold,synthetic=False,data=None):
        tracker=Tracker()
        sequences={m:Sequential(threshold,w) for m,w in WEIGHTS.items() if m!="T3"}
        identities=defaultdict(list)
        births=defaultdict(list)
        first_truth={}
        saved_steps={}
        for scene in scenes:
            label,i,t,p,valid,radius,rsun,q,v,b0,enabled,event=scene
            y=np.where(valid,p,0.).sum(axis=1)
            y[~valid.any(axis=1)]=np.nan
            meta=dict(dataset=setname,frame=i,pair=label,utc_unix=t,threshold=threshold)
            ids,rs=tracker.step(b0,t)
            baseline=dict(ids=ids,final=b0,continued=b0,previous=np.empty((0,3)),proposals=[],
                          motion=[],peaks=peak_list(y,threshold) if enabled else [],residual=np.maximum(y-components(PA,b0).sum(axis=0),0))
            for track,state,reason in rs:
                self.record("temporal_continuation_diagnostics",dict(**meta,method="T0"),track_id=track.tid,state=state,
                            supported=state in ("TENTATIVE","ACTIVE"),birth=reason=="birth")
            cases={"T0":baseline}
            for m,sequential in sequences.items():
                cases[m]=sequential.step(y,i,t,enabled)
            cases["T3"]=cases["T2"]
            for m,out in cases.items():
                tag=dict(**meta,method=m)
                final=out["final"]
                self.record("model_hypothesis_comparisons",tag,model="observed final",peaks=len(out["peaks"]),
                            existing=len(out["continued"]),final=len(final),proposed=len(out["proposals"]),
                            accepted=sum(r["accepted"] for r in out["proposals"]),
                            rejected=sum(not r["accepted"] for r in out["proposals"]),nsse=nsse(y,final),
                            residual_height=np.nanmax(out["residual"]) if np.isfinite(y).any() else np.nan,
                            residual_area=np.nansum(out["residual"]))
                for tid,z in zip(out["ids"],final):
                    self.record("sequential_gaussian_parameters",tag,track_id=tid,amplitude=z[0],center=z[1],sigma=z[2],
                                fwhm=FWHM*z[2],state="OBSERVED")
                    if m!="T0" and sequences["T2" if m=="T3" else m].states[tid].birth==i:
                        births[m].append((i,tid,z.copy()))
                for r in out["motion"]:
                    k={key:value for key,value in r.items() if key not in ("previous","updated")}
                    self.record("temporal_continuation_diagnostics",tag,**k,previous=str(r["previous"].tolist()),
                                updated=str(r["updated"].tolist()))
                    self.record("angular_motion_diagnostics",tag,**k,spatial_nsse=nsse(y,out["continued"]),
                                weighted_angular_cost=k["cost"]*WEIGHTS[m])
                for r in out["proposals"]:
                    fields={key:value for key,value in r.items() if key not in ("z","expanded")}
                    self.record("residual_gaussian_proposals",tag,**fields,cpa=r["z"][1],sigma=r["z"][2],amplitude=r["z"][0])
                    self.record("model_hypothesis_comparisons",tag,model="expanded counterfactual",seed=r["seed"],
                                nsse=r["expanded_nsse"],existing_nsse=r["existing_nsse"],accepted=r["accepted"])
                if synthetic:
                    truth={e for e,_,_,_ in event}
                    for e in truth:
                        first_truth.setdefault(e,i)
                        centers=np.array([c for key,c,_,_ in event if key==e])
                        scores=components(centers,final)
                        label_ids={int(out["ids"][k]) for j,k in enumerate(scores.argmax(axis=0))} if len(final) else set()
                        identities[m].append((i,e,label_ids))
            if saved_steps and q is not None:
                prev=saved_steps[max(saved_steps)]
                if prev[7] is not None:
                    for r in cases["T3"]["motion"]:
                        if r["supported"]:
                            prior=saved_steps.get(r["previous_observed_frame"])
                            if prior and prior[7] is not None:
                                self.radial(meta,p,valid,radius,rsun,prior,t,r["previous"],r["updated"],
                                            "continuation",r["track_id"],q,v)
                    for proposal in cases["T3"]["proposals"]:
                        z=proposal["z"]
                        if len(cases["T3"]["previous"]):
                            old=min(cases["T3"]["previous"],key=lambda a:abs(circular_pa_diff_deg(a[1],z[1])))
                        else:
                            old=z
                        self.radial(meta,p,valid,radius,rsun,prev,t,old,z,"proposal",proposal["seed"],q,v)
            if data is not None and setname=="20101212" and 33<=label<=44:
                self.reference(meta,data,i,p,valid,radius,cases)
                if threshold==10:
                    self.review[label]=(i,y,p,valid,radius,cases)
            elif data is not None and setname=="20101212":
                frame=data.frame(i)
                sampler=PatchSampling((256,256),data.geometry.sx,data.geometry.sy,radius)
                for method,model in cases.items():
                    g,_,_=owners(p,valid,frame["val"],data.states[i]==1,sampler,model["final"],np.asarray(model["ids"]))
                    self.rows["primary_patch_support_history"].extend(dict(**meta,method=method,track_id=tid,
                        owned=int(np.count_nonzero(g["O1_fwhm"]==tid))) for tid in model["ids"])
            if not synthetic and threshold==10:
                self.replay.append((setname,label,y,cases))
            saved_steps[i]=scene
        if synthetic:
            for m,records in identities.items():
                pairset={(e,tid) for _,e,ids in records for tid in ids}
                unique={tid for _,tid in pairset}
                matched=set()
                delay=[]
                for e,first in sorted(first_truth.items(),key=lambda z:z[1]):
                    candidates=[(i,tid) for i,event,ids in records if event==e for tid in ids if tid not in matched]
                    if candidates:
                        i,tid=min(candidates)
                        matched.add(tid)
                        delay.append(i-first)
                self.record("synthetic_temporal_summary",dict(dataset=setname,method=m,threshold=threshold),
                    truth_events=len(first_truth),ids=len(unique),false_birth_proxy=max(0,len(unique)-len(matched)),
                    missed_birth_proxy=len(first_truth)-len(matched),confirmation_delay_frames=np.mean(delay) if delay else np.nan,
                    identity_collisions=sum(sum(t==tid for _,t in pairset)>1 for tid in unique),
                    fragmented_events=sum(sum(k==e for k,_ in pairset)>1 for e in first_truth),
                    actual_proxy_births=len(births[m]) if m!="T0" else len(unique))

    def radial(self,meta,p,valid,radius,rsun,prior,t,old,z,category,key,q,v):
        _,_,told,prior_p,prior_valid,_,_,prior_q,prior_v,*_=prior
        prior_shape=components(PA,[[1.,old[1],old[2]]])[0,:,None]
        current_shape=components(PA,[[1.,z[1],z[2]]])[0,:,None]
        shift,stationary=advect(prior_p*prior_shape,prior_valid,prior_q,prior_v,radius,rsun,t-told)
        curr=np.where(valid,p*current_shape,0.)
        domain=valid&prior_valid
        s=weighted_iou(shift[domain],curr[domain])
        base_iou=weighted_iou(stationary[domain],curr[domain])
        by_radius=curr.sum(axis=0)
        leading=np.where(by_radius>0,radius,np.nan)
        values=np.einsum("ij,ijv->v",current_shape*valid,q)
        self.record("radial_motion_diagnostics",meta,method="T3",kind=category,key=key,dt_sec=t-told,
            stationary_iou=base_iou,advected_iou=s,improvement=s-base_iou,
            unaligned_current_mass=float(np.maximum(curr[domain]-shift[domain],0).sum()),
            leading_positive_tail_r_px=np.nanmax(leading) if np.isfinite(leading).any() else np.nan,
            current_r_mass=str(by_radius.tolist()),previous_r_mass=str(stationary.sum(axis=0).tolist()),
            shifted_r_mass=str(shift.sum(axis=0).tolist()),velocity_kms=str(v.tolist()),spectrum=str(values.tolist()))
        if meta["dataset"]=="20101212" and meta["pair"] in (35,36,37,42) and meta["threshold"]==10 and category=="continuation":
            self.review["radial",meta["pair"],key]=(prior_p,shift,curr,domain,radius)

    def reference(self,meta,data,i,p,valid,radius,cases):
        frame=data.frame(i)
        b2=data.owners[1][i]
        outer=np.isin(b2,[7,8])
        trail=b2==9
        detected=data.states[i]==1
        sampler=PatchSampling((256,256),data.geometry.sx,data.geometry.sy,radius)
        for name,s in cases.items():
            grids,support,_=owners(p,valid,frame["val"],detected,sampler,s["final"],np.asarray(s["ids"]))
            grid=grids["O1_fwhm"]
            ids=np.unique(grid[grid>0])
            record=[]
            for tid in ids:
                mask=grid==tid
                pixel=np.repeat(np.repeat(mask,4,axis=0),4,axis=1)&support
                nout,ntrail=int((mask&outer).sum()),int((mask&trail).sum())
                record.append((nout+ntrail,-tid,tid,nout,ntrail,pixel))
                self.record("reference_track_support",dict(**meta,method=name),track_id=tid,outer=nout,trailing=ntrail,
                            owning_patches=int(mask.sum()),competitor=int((mask&(b2>0)&~outer&~trail).sum()))
            self.rows["primary_patch_support_history"].extend(dict(**meta,method=name,track_id=tid,
                owned=int(np.count_nonzero(grid==tid))) for tid in s["ids"])
            _,_,tid,nout,ntrail,pixel=max(record,key=lambda a:a[:2]) if record else (0,0,0,0,0,np.zeros_like(support))
            self.record("representative_event_summary",dict(**meta,method=name),dominant_id=tid if nout+ntrail else 0,
                outer_ref=int(outer.sum()),trailing_ref=int(trail.sum()),outer_dominant=nout,trailing_dominant=ntrail,
                leading_px=sampler.radius[pixel].max(initial=np.nan) if not pixel.any() else sampler.radius[pixel].max(),
                n_assigned=int(np.count_nonzero(grid)),competitor=int(((grid==tid)&(b2>0)&~outer&~trail).sum()) if tid else 0)

    def real(self,day,indices=None):
        data=Inputs(day)
        volume=load_st0_volume(day)
        with np.load(D2I/"arrays"/f"{day}_diagnostic_evidence.npz") as a:
            maps,valid,radius=a["maps"][:,0],a["valid"],a["radius"]
        cached=np.load(D2I.parent/"ret_d6_angular_gaussian_tracking"/"v01"/day/"angular_profiles.npy")[:,1]
        archived=pd.read_csv(HEIGHT/"v01"/"gaussian_candidate_parameters.csv")
        archived=archived[archived.date.eq(int(day))&archived.method.eq("H2")]
        for threshold in (10.,30.):
            frames=[]
            for i in range(len(maps)):
                f=data.frame(i)
                pair=f["pair_idx"]
                if indices is not None and pair not in indices:
                    continue
                if day=="20101212" and pair>44:
                    break
                p=np.where(valid[i],maps[i],0).astype(float)
                np.testing.assert_allclose(np.where(valid[i].any(axis=1),p.sum(axis=1),np.nan),cached[i])
                path=D2I.parent/"ret_d2j_whole_cme_h2"/day/"q"/f"pair_{pair:03}.npz"
                q,v=None,None
                if path.exists():
                    with np.load(path) as z:
                        np.testing.assert_array_equal(z["valid"],valid[i])
                        q=np.nan_to_num(z["q_out"],nan=0.)
                        v=z["velocity_kms"]
                b0=archived[archived.frame.eq(i)&archived.threshold.eq(threshold)][["amplitude","center","sigma"]].to_numpy()
                enabled=f["observation_status"] in ("VALID","WARMUP")
                frames.append((pair,i,f["timestamp"].timestamp(),p,valid[i],radius,volume["rsun_px"],q,v,b0,enabled,[]))
            if indices is None:
                self.process(frames,day,threshold,data=data)
            else:
                # The cached control q arrays do not span a consecutive series.
                # Read the real intervening projections for causal history in a local window.
                self.process(frames,day,threshold)
        return data


def synthetic(study):
    from experiments.ret_tracking.run_d6n_raw_angular_peak_detection import fit_with_seeds
    radius=np.arange(22,123,dtype=float)
    rsun=8.
    v=np.array([1.,2.,5.])/kms_to_px_per_sec(1.,rsun)/1800.
    valid=np.ones((360,len(radius)),bool)
    for key,name in enumerate(CASES+("independent similar outward motion",)):
        for threshold in (10.,30.):
            frames=[]
            for t in range(8):
                event=signals(key,t) if key<len(CASES) else [(1,105,40+2*t,1),(2,108,52+2*t,.8)]
                q=np.zeros((*valid.shape,len(v)))
                for j,(_,pa,r,amp) in enumerate(event):
                    channel=2 if key==2 and j==0 else 1 if key in (0,1,9) and (key!=0 or j<2) else 0
                    q[:,:,channel]+=100*components(PA,[[amp,pa,10]])[0,:,None]*np.exp(-.5*((radius-r)/3)**2)[None]
                p=q.max(axis=2)
                summed=p.sum(axis=1)
                model,_=fit_with_seeds(summed,peak_list(summed,threshold))
                frames.append((t,t,t*1800.,p,valid,radius,rsun,q,v,model,True,event))
            study.process(frames,name,threshold,synthetic=True)


def render(study,data):
    figs=study.figures
    rd=[]
    for pair,value in [(k,v) for k,v in study.review.items() if isinstance(k,int)]:
        i,y,p,valid,radius,cases=value
        fig,axes=plt.subplots(3,2,figsize=(12,10),layout="constrained")
        for ax,key in zip(axes.flat,("T0","T1","T2","T2_weight1")):
            c=cases[key]
            ax.plot(PA,y,color="black",label="Observed")
            ax.plot(PA,components(PA,c["previous"]).sum(axis=0),":",label="Prior")
            ax.plot(PA,components(PA,c["continued"]).sum(axis=0),"--",label="Continuation")
            ax.plot(PA,c["residual"],color="tab:orange",label="Positive residual")
            for proposal in c["proposals"][:4]:
                ax.plot(PA,components(PA,[proposal["z"]])[0],ls=":",color="tab:red",alpha=.55)
            if c["proposals"]:
                proposal=max(c["proposals"],key=lambda z:z["height"])
                ax.plot(PA,components(PA,proposal["expanded"]).sum(axis=0),color="purple",lw=1,
                        label="Expanded counterfactual")
            ax.plot(PA,components(PA,c["final"]).sum(axis=0),color="tab:blue",label="Proxy replay")
            ax.set(title=f"{key} | nSSE {nsse(y,c['final']):.3f}",ylabel="Angular Sum")
            ax.legend(fontsize=7,ncol=3)
        frame=data.frame(i)
        for ax,key in zip(axes[2],("T0","T3")):
            base(ax,frame)
            detection(ax,data.states[i],data.meta,guides=False)
            sx,sy=data.geometry.sx,data.geometry.sy
            for tid,z in zip(cases[key]["ids"],cases[key]["final"]):
                for pa in (z[1],z[1]-FWHM*z[2]/2,z[1]+FWHM*z[2]/2):
                    angle=np.deg2rad(pa)
                    ax.plot([sx,sx-115*np.sin(angle)],[sy,sy+115*np.cos(angle)],lw=.9,color=track_color(tid))
                ax.text(sx-92*np.sin(np.deg2rad(z[1])),sy+92*np.cos(np.deg2rad(z[1])),f"T{tid}",color=track_color(tid))
            ax.set_title(f"{key} sectors + original detected patches")
        fig.suptitle(data.header(i))
        path=figs/f"Pair{pair:03}_temporal_RD.png"
        fig.savefig(path,dpi=90)
        plt.close(fig)
        rd.append(path)
    if rd:
        export(rd,study.folder,"representative")
    primary=[(pair,y,r) for day,pair,y,r in study.replay if day=="20101212"]
    fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True,layout="constrained")
    z=np.asarray([y for _,y,_ in primary])
    for ax,method in zip(axes,("T0","T1","T2","T3")):
        ax.imshow(z.T,origin="lower",aspect="auto",extent=(primary[0][0]-.5,primary[-1][0]+.5,-.5,359.5),cmap="inferno")
        for pair,_,k in primary:
            r=k[method]
            for tid,s in zip(r["ids"],r["final"]):
                ax.scatter(pair,s[1],color=track_color(tid),s=13)
                for sign in (-1,1):
                    ax.scatter(pair,(s[1]+sign*FWHM*s[2]/2)%360,color=track_color(tid),s=3)
            for q in r["proposals"]:
                ax.scatter(pair,q["seed"],color="lime" if q["accepted"] else ("yellow" if q["confirmation"] else "white"),
                           marker="+" if q["confirmation"] else "x",s=13)
        ax.set_ylabel(f"{method} PA")
    axes[-1].set_xlabel("Pair (warm-up and reference)")
    fig.savefig(figs/"PA_time_birth_diagnostics.png",dpi=115)
    plt.close(fig)
    r=pd.DataFrame(study.rows["representative_event_summary"]).query("threshold==10")
    fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True,layout="constrained")
    for method,g in r.groupby("method"):
        for ax,field in zip(axes,("outer_dominant","trailing_dominant","leading_px")):
            ax.plot(g.pair,g[field],".-",label=method)
            ax.set_ylabel(field)
    axes[0].legend(ncol=5)
    axes[-1].set_xlabel("Pair")
    fig.savefig(figs/"reference_patch_and_leading_diagnostics.png",dpi=115)
    plt.close(fig)
    for (tag,pair,tid),value in [(k,v) for k,v in study.review.items() if isinstance(k,tuple)]:
        pre,shift,curr,domain,radius=value
        high=max(np.max(z[domain],initial=0.) for z in (pre,shift,curr)) or 1.
        fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
        for ax,z,label in zip(axes,(pre,shift,curr),("Previous observed P","Outward-shifted angular evidence","Current angular evidence")):
            ax.pcolormesh(PA,radius,np.where(domain,z,np.nan).T,vmin=0,vmax=high,shading="nearest",cmap="inferno")
            ax.set(title=label,xlabel="PA (deg)",ylabel="Radius (px)")
        fig.savefig(figs/f"Pair{pair:03}_T{tid}_radial.png",dpi=100)
        plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",required=True)
    root=OUT/p.parse_args().run_id
    start=perf_counter()
    study=Run(root)
    synthetic(study)
    data=study.real("20101212")
    for day,targets in CONTROLS.items():
        # Focused contiguous subwindows maintain consecutive frame semantics.
        for pair in targets:
            study.real(day,range(pair-4,pair+1))
    for name,rows in study.rows.items():
        pd.DataFrame(rows).to_csv(root/f"{name}.csv",index=False)
    render(study,data)
    with ZipFile(root/"diagnostic_pngs.zip","w",ZIP_DEFLATED) as z:
        for path in sorted(study.figures.glob("*.png")):
            z.write(path,path.name)
    stats=dict(seconds=perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (root/"runtime.json").write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=="__main__":
    main()
