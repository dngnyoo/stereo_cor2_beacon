"""Use immutable Gaussian memberships to accumulate actual signed RD and RET."""
import argparse
import hashlib
import json
import pickle
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.render_d2i_visualization_v2 import ROOT,DETECTION
from experiments.ret_tracking.d32_initial import STATIC,OUT as D32
from experiments.ret_tracking.d33_inputs import FOCUS,d29,records
from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.run_d38 import OUT as D38_OUT,ARCHIVE,Replay
from experiments.ret_tracking.d39_accumulate import Summary,circular,radial,owned,events,CHANNELS
from experiments.ret_tracking.d38_bridge import bridge

D38=D38_OUT/"v01"
OUT=D38_OUT.parent/"ret_d39_patch_free_accumulation"
MODES=("M0","M4","M5")


class Inputs:
    """Canonical preprocessing plus frozen B2 sources, without any P04 raster."""
    def __init__(self,day):
        det=ROOT/DETECTION[day]
        self.pre=Path(json.loads((det/"detection_metadata.json").read_text())["input_dir"])
        self.manifest=pd.read_csv(self.pre/"01_rd_manifest.csv")
        self.rd=np.load(self.pre/"north_up_RD_DNs_per_second.npy",mmap_mode="r")
        self.valid=np.load(self.pre/"north_up_pair_valid_masks.npy",mmap_mode="r")
        hdr=fits.Header.fromstring((self.pre/"target_wcs_header.txt").read_text(),sep="\n")
        wcs=WCS(hdr)
        self.sx,self.sy=map(float,wcs.world_to_pixel_values(0.,0.))
        self.pixel_scale=[float(v.to_value("arcsec")) for v in wcs.proj_plane_pixel_scales()]
        self.raw=STATIC/"v01"/day
        self.timing=pd.read_csv(D32/"v01"/day/"rd_timetable.csv")
        self.meta=pd.read_csv(D38/day/"bridge/shared_rd_observations.csv")
        with np.load(D38/day/"bridge/signed_bridge.npz") as f:
            self.signed=f["signed"]
            self.pa=f["pa"]
            self.rad=f["radius"]
            self.rsun=float(f["rsun"])
            self.pair=f["pair"]
            self.utc=f["utc"]
            self.target=f["target"]
        self.available=self.meta.qc.isin(("VALID","WARMUP")).to_numpy()
        self.dt=self.manifest.delta_t_min.to_numpy()*60
        with np.load(self.raw/"S0-P/evidence.npz") as f,np.load(self.raw/"S3-P/evidence.npz") as g:
            first=self.timing["first"].to_numpy(bool)
            self.ev=f["evidence"]
            self.ev[first]=g["evidence"][first]
            self.ret_valid=f["publication_valid"]
            self.neff=f["n_eff"]
            self.neff[first]=g["n_eff"][first]
            self.velocity=f["velocity"]
            self.velocity[first]=g["velocity"][first]
            np.testing.assert_array_equal(f["pair"],self.pair)
            np.testing.assert_array_equal(f["utc_ns"],self.utc)
        self.projection=d29.raw.project(self.ev,self.ret_valid,2)[0]
        self.ev=np.where(self.ret_valid,self.ev,0.)
        self.sampler=PatchSampling(self.rd.shape[1:],self.sx,self.sy,self.rad)
        self.fits=[r["model"] for r in records(ARCHIVE/day/"fitting/models.jsonl.gz") if r["mode"]=="O0"]
        self.parts=[]
        for i,fit in enumerate(self.fits):
            m=d29.model(fit["parameters"],fit["background"],self.projection[i],self.pa)
            self.parts.append((m,np.asarray(fit["keep"],bool)))
        np.testing.assert_array_equal(self.pair,self.manifest.pair_index)
        np.testing.assert_array_equal(self.utc,pd.to_datetime(self.manifest.end_time,utc=True).astype("datetime64[ns, UTC]").astype("int64"))

    def frame(self,i):
        x,k=self.parts[i]
        return Frame(i,int(self.utc[i]),x["p"][k],x["w"][k,:,None]*self.ev[i],self.ret_valid[i])

    def maps(self,i,slot):
        x,k=self.parts[i]
        w=x["w"][k][slot]
        q=w[:,None]*self.ev[i]
        native=owned(np.where(self.ret_valid[i],q,np.nan),self.signed[i],w[:,None])
        use=self.sampler.support(self.ret_valid[i],self.valid[i])
        cq=np.where(use,self.sampler.sample(q),np.nan)
        cw=np.interp(self.sampler.pa,self.pa,w,period=360.)
        cs=np.where(self.valid[i]&self.available[i],self.rd[i],np.nan)
        cart=owned(cq,cs,cw)
        return native,cart,w


def fingerprint(summary):
    h=hashlib.sha256()
    for f in (summary.total,summary.highest,summary.lowest,summary.count,summary.strongest,summary.strongest_utc):
        h.update(f.tobytes())
    return h.hexdigest()


def online(data,trace,mutation=None,resume=False,cut=None):
    """Emit digests using current and newly confirmed historical objects only."""
    state={}
    out=[]
    cut=len(trace)//2 if cut is None else cut
    for i,a in enumerate(trace):
        if resume and i==cut:
            state=pickle.loads(pickle.dumps(state))
        for o in a["objects"]:
            tid=o["track"]
            if not tid:
                continue
            slots=[tuple(x) for x in o["fit"]["members"]] if o["state"]=="confirm" else [(i,o["component"])]
            for j,k in slots:
                assert j<=i
                native,_,_=data.maps(j,k)
                utc=data.utc[j]
                if mutation is not None and j>=cut:
                    native=mutation(native)
                    utc+=4*10**9
                if tid not in state:
                    state[tid]=Summary.create(native.shape)
                state[tid].add(native,utc,data.dt[j])
        out.append(tuple((t,fingerprint(s)) for t,s in sorted(state.items())))
    return out


def observations(data,trace,membership,loc):
    measurement=[]; totals=[]; compare=[]; bridge_rows=[]
    for tid,rows in pd.DataFrame(membership).groupby("track"):
        dest=loc/"tracks"/f"T{tid:04d}"
        dest.mkdir(parents=True)
        ordered=rows.sort_values("frame")
        qn=[]; qc=[]; wn=[]; bn=[]; bc=[]; bridge_i=[]; ixs=[]
        acc={}; current={}; backed={}
        signed_hist=[]; signed_online=[]
        same_track={a.frame:a.slot for a in ordered.itertuples()}
        for a in ordered.itertuples():
            i,j=a.frame,a.slot
            native,cart,w=data.maps(i,j)
            qn.append(native[[0,1,2]])
            qc.append(cart[[0,1,2]])
            wn.append(w)
            ixs.append(i)
            for domain,values in (("polar",native),("cart",cart)):
                for subset in ("L0","L1") if data.target[i] else ("L0",):
                    key=f"{domain}_{subset}"
                    if key not in acc:
                        acc[key]=Summary.create(values.shape)
                    acc[key].add(values,data.utc[i],data.dt[i])
            params=data.frame(i).params[j]
            obj=next((o for o in trace[i]["objects"] if o["track"]==tid),None)
            model=(obj.get("fit") or {}) if obj else {}
            info=dict(track=tid,frame=i,pair=int(data.pair[i]),utc=int(data.utc[i]),published=int(data.pair[a.published]),
                historical=a.historical,target=bool(data.target[i]),gaussian_cpa=params[0],sigma=params[1],
                fwhm=min(360.,2*np.sqrt(2*np.log(2))*params[1]),model_velocity=model.get("velocity"),
                model_radius=model.get("radius"),q_mass=float(np.nansum(native[0])),
                rd_positive=float(np.nansum(cart[1])),rd_negative=float(np.nansum(cart[2])))
            for rep,val in zip(CHANNELS,native):
                rd=radial(np.nansum(val,axis=0),data.rad) if rep!="signed" else {}
                for k,v in rd.items():
                    info[f"{rep}_{k}_px"]=v
                    info[f"{rep}_{k}_rsun"]=v/data.rsun if v is not None else None
                if rep in ("q","positive","absolute"):
                    info.update({f"{rep}_{k}":v for k,v in circular(np.nansum(val,axis=1),data.pa).items()})
            pol=data.sampler.sample(np.nan_to_num(native[1]))
            both=data.sampler.support(np.isfinite(native[1]),data.valid[i])
            info["polar_cart_positive_l1"]=float(np.abs(pol[both]-cart[1][both]).sum())
            info["polar_cart_comparison_pixels"]=int(both.sum())
            measurement.append(info)
            if i-1 in same_track and data.meta.status.iloc[i]=="available":
                previous_slot=same_track[i-1]
                prev_w=data.parts[i-1][0]["w"][data.parts[i-1][1]][previous_slot]
                maps=np.stack(bridge(data.signed[i-1],data.signed[i],prev_w[:,None]))
                pa_w=np.interp(data.sampler.pa,data.pa,prev_w,period=360.)
                valid=data.valid[i-1]&data.valid[i]
                cm=np.stack(bridge(np.where(valid,data.rd[i-1],np.nan),np.where(valid,data.rd[i],np.nan),pa_w))
                bn.append(maps); bc.append(cm); bridge_i.append(i)
                mass=np.nansum(maps[0],axis=0)
                cent=radial(mass,data.rad)["centroid"]
                fr=data.frame(i)
                for slot,v in enumerate(fr.q):
                    outer=data.rad>cent if cent is not None else np.zeros(len(data.rad),bool)
                    trial=next((r for r in trace[i]["trials"] if r["track"]==tid and r["component"]==slot),{})
                    bridge_rows.append(dict(track=tid,pair=int(data.pair[i]),slot=slot,previous_slot=previous_slot,
                        bridge_centroid=cent,bridge_sum=float(np.nansum(maps[0])),cpa=fr.params[slot,0],
                        exterior_q=float(v[:,outer].sum()),raw_corridor=trial.get("absolute"),
                        predicted_radius=trial.get("predicted_px"),matched_to_current=slot==j))
        np.savez_compressed(dest/"observations.npz",frame=ixs,weights=wn,polar=qn,cart=qc,
            channel_names=["q","positive","negative"])
        arrays={}
        for prefix,k in acc.items():
            arrays.update({f"{prefix}_{key}":v for key,v in k.arrays().items()})
            a=k.arrays()
            totals.append(dict(track=tid,domain_subset=prefix,observations=k.observations,
                q_sum=float(np.nansum(a["sum"][0])),positive=float(np.nansum(a["sum"][1])),
                negative=float(np.nansum(a["sum"][2])),absolute=float(np.nansum(a["sum"][3])),
                unsigned_signed=float(np.nansum(abs(a["sum"][4]))),
                cancelled=float(np.nansum(a["sum"][3]-abs(a["sum"][4]))),
                **{f"lifetime_positive_{k0}":v for k0,v in circular(np.nansum(a["sum"][1],axis=1),data.pa).items()}
                if prefix.startswith("polar") else {}))
        np.savez_compressed(dest/"final_delayed_accumulation.npz",**arrays)
        # Histories include only changed online snapshots; absent frames carry the previous snapshot.
        data_at={f:q for f,q in zip(ixs,qn)}
        for family,group in (("online_accumulation",ordered[~ordered.historical]),("confirmation_backfill",ordered)):
            state=Summary.create((5,*data.ev.shape[1:]))
            snapshots=[]; times=[]
            for stamp,batch in group.groupby("published"):
                for f in batch.frame:
                    q,p,n=data_at[f]
                    state.add(np.stack((q,p,n,p+n,p-n)),data.utc[f],data.dt[f])
                snapshots.append(state.arrays()["sum"])
                times.append(stamp)
            np.savez_compressed(dest/(family+".npz"),published=times,sum=snapshots)
        if bridge_i:
            ar=np.asarray(bn)
            ac=np.asarray(bc)
            bdata={}
            for name,v in (("polar",ar),("cart",ac)):
                valid=np.isfinite(v)
                cnt=valid.sum(axis=0)
                total=np.where(cnt>0,np.nansum(v,axis=0),np.nan)
                bdata.update({name:v,name+"_sum":total,name+"_count":cnt,
                    name+"_max":np.where(cnt>0,np.max(np.where(valid,v,-np.inf),axis=0),np.nan),
                    name+"_mean":np.divide(total,cnt,out=np.full_like(total,np.nan),where=cnt>0)})
            np.savez_compressed(dest/"bridge_representations.npz",frame=bridge_i,**bdata)
    return pd.DataFrame(measurement),pd.DataFrame(totals),pd.DataFrame(bridge_rows)


def run(root,day,patch_free_only=False):
    start=perf_counter()
    loc=root/day
    loc.mkdir(parents=True)
    d=Inputs(day)
    src=D38/day/"G0"
    parsed=records(src/"decisions.jsonl.gz")
    traces={m:[r for r in parsed if r["mode"]==m] for m in MODES}
    tracker=Replay(d.pa,d.rad,d29.prior.V,d.rsun,MODES)
    check=[]
    partitions=[]
    candidate_arrays={}
    for i,pair in enumerate(d.pair):
        f=d.frame(i)
        for m,a,_ in tracker.step(f,bool(d.available[i] and d.ret_valid[i].any()),int(pair) in FOCUS[day]):
            original={k:v for k,v in traces[m][i].items() if k not in ("mode","frame","pair")}
            assert d29.base.fmt(a)==d29.base.fmt(original),(day,pair,m)
            check.append(dict(mode=m,frame=i,pair=pair,exact=True))
        x,k=d.parts[i]
        total=x["w"].sum(axis=0)+x["bg"]+x["un"]
        assert np.min(total)>=0 and np.max(abs(total-1))<1e-12
        assert all(np.min(v,initial=0)>=0 for v in (x["w"],x["bg"],x["un"]))
        q=x["w"][:,:,None]*d.ev[i]
        np.testing.assert_allclose(q.sum(axis=0)+(x["bg"]+x["un"])[:,None]*d.ev[i],d.ev[i],atol=1e-12,rtol=0)
        for m in MODES:
            ids=np.asarray(traces[m][i]["ids"])
            good=np.zeros(len(k),bool)
            good[k]=ids>0
            fractions=np.stack((x["w"][good].sum(0),x["w"][~good].sum(0),x["bg"],x["un"]))
            cart=np.stack([np.interp(d.sampler.pa,d.pa,w,period=360.) for w in fractions])
            assert np.max(abs(cart.sum(0)-1))<1e-12
            sig=np.where(d.valid[i]&d.available[i],d.rd[i],0.)
            amounts=cart.reshape(4,-1)@np.stack((np.maximum(sig,0).ravel(),np.maximum(-sig,0).ravel())).T
            np.testing.assert_allclose(amounts.sum(0),[np.maximum(sig,0).sum(dtype=np.float64),
                np.maximum(-sig,0).sum(dtype=np.float64)],rtol=1e-12,atol=1e-8)
            for label,v in zip(("confirmed","unconfirmed","background","unexplained"),amounts):
                partitions.append(dict(mode=m,pair=pair,group=label,rd_positive=v[0],rd_negative=v[1]))
        candidate_arrays[f"p{pair}_q"]=f.q
        candidate_arrays[f"p{pair}_w"]=x["w"][k]
        candidate_arrays[f"p{pair}_parameters"]=f.params
        candidate_arrays[f"p{pair}_background_weight"]=x["bg"]
        candidate_arrays[f"p{pair}_unexplained_weight"]=x["un"]

    pd.DataFrame(check).to_csv(loc/"patch_independent_replay.csv",index=False)
    pd.DataFrame(partitions).to_csv(loc/"rd_partitions.csv",index=False)
    d.meta.to_csv(loc/"shared_rd_observations.csv",index=False)
    np.savez_compressed(loc/"signed_rd_and_candidates.npz",canonical_signed=d.rd,canonical_valid=d.valid,
        signed_polar=d.signed,ret_valid=d.ret_valid,positive_ret=d.ev,pa=d.pa,radius=d.rad,
        radius_rsun=d.rad/d.rsun,solar_center=[d.sx,d.sy],utc=d.utc,pair=d.pair,rd_seconds=d.dt,
        target=d.target,**candidate_arrays)
    (loc/"geometry.json").write_text(json.dumps(dict(pixel_scale_arcsec=d.pixel_scale,radius_per_rsun=d.rsun,
        common_wcs=str(d.pre/"target_wcs_header.txt"),center=[d.sx,d.sy],signed_unit="DN/s")))
    files=[src/"decisions.jsonl.gz",ARCHIVE/day/"fitting/models.jsonl.gz",D38/day/"bridge/signed_bridge.npz",
        d.pre/"north_up_RD_DNs_per_second.npy",d.pre/"north_up_pair_valid_masks.npy",d.pre/"target_wcs_header.txt",
        d.raw/"S0-P/evidence.npz",d.raw/"S3-P/evidence.npz"]
    (loc/"inputs.json").write_text(json.dumps({str(f):d29.raw.sha(f) for f in files},indent=2))
    # Read archived P04 solely for optional comparisons.
    p04={}
    if not patch_free_only:
        with np.load(src/"ownership.npz") as a:
            order=list(a["methods"])
            p04={m:(a["online"][order.index(m)],a["delayed"][order.index(m)]) for m in MODES}
    causality=[]
    for label,m in zip(("T0","T1","T2"),MODES):
        run=loc/m
        run.mkdir()
        trace=traces[m]
        rows=events(trace)
        assert {(r["frame"],r["slot"]):r["track"] for r in rows}==tracker.engines[m].delayed
        measurements,totals,bridges=observations(d,trace,rows,run)
        cut=len(trace)//2
        exact=online(d,trace)
        assert online(d,trace[:cut])==exact[:cut]
        assert online(d,trace,mutation=lambda a:a*3)[:cut]==exact[:cut]
        mutated=[*trace[:cut],*(dict(a,objects=[]) for a in trace[cut:])]
        assert online(d,mutated)[:cut]==exact[:cut]
        assert online(d,trace,resume=True)==exact
        for name in ("prefix","future_rd_q_utc","future_membership","resume"):
            causality.append(dict(mode=m,case=name,exact=True))
        for a in (measurements,totals):
            a["d39_label"]=label
            a["d38_mode"]=m
        comparison=measurements.iterrows() if m in p04 else ()
        for i,r in comparison:
            f,tid=int(r.frame),int(r.track)
            online_mask,delay_mask=p04[m]
            measurements.loc[i,"online_p04"]=int((online_mask[f]==tid).sum())
            measurements.loc[i,"delayed_p04"]=int((delay_mask[f]==tid).sum())
            footprint=np.repeat(np.repeat(delay_mask[f]==tid,4,axis=0),4,axis=1)
            track=d.maps(f,int(next(x["slot"] for x in rows if x["frame"]==f and x["track"]==tid)))[1]
            for k,name in ((0,"q"),(1,"positive"),(2,"negative")):
                denom=float(np.nansum(track[k]))
                measurements.loc[i,f"{name}_p04_mass_fraction"]=float(np.nansum(track[k][footprint])/denom) if denom else np.nan
        pd.DataFrame(rows).assign(d39_label=label,d38_mode=m).to_csv(run/"track_membership.csv",index=False)
        measurements.to_csv(run/"track_observation_measurements.csv",index=False)
        measurements.to_csv(run/"patch_free_vs_p04.csv",index=False)
        if m in p04:
            measurements[(~measurements.historical)&(measurements.online_p04==0)].to_csv(
                run/"gaussian_only_observations.csv",index=False)
        totals.to_csv(run/"track_accumulation_summary.csv",index=False)
        totals.to_csv(run/"signed_cancellation.csv",index=False)
        bridges.to_csv(run/"bridge_candidates.csv",index=False)
        pd.DataFrame(partitions).query("mode == @m").to_csv(run/"conservation_checks.csv",index=False)
        d.meta.to_csv(run/"observation_metadata.csv",index=False)
        (run/"online_digest.json").write_text(json.dumps(exact))
        print(day,m,len(rows),"memberships",flush=True)
    pd.DataFrame(causality).to_csv(loc/"causality.csv",index=False)
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--date",required=True)
    a.add_argument("--run-id",default="v01")
    a.add_argument("--patch-free-only",action="store_true")
    args=a.parse_args()
    run(OUT/args.run_id,args.date,args.patch_free_only)
