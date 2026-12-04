"""Stage-by-stage evidence audit of the original 20101212 tracks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as Polygon

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
from experiments.ret_tracking.d33_inputs import d29,records
from experiments.ret_tracking.d39_accumulate import radial
from experiments.ret_tracking.d40_overlay import Overlay,age_factor,composite,magnitude
from experiments.ret_tracking.run_d40 import Inputs,D39,OUT as D40_OUT
from experiments.ret_tracking.d29_review import ref

OUT=D40_OUT.parent/"ret_d40a_gaussian_coverage_audit"
D40=D40_OUT/"v01"
DAY="20101212"
FOCUS=range(33,50)
TARGET=6


def roi_masks(d,vertices=None):
    sampler=d.sampler
    x,y=pa_r_to_xy(d.pa[:,None],d.rad[None,:],d.sx,d.sy)
    if vertices is not None:
        v=np.asarray(vertices,float)
        if v.ndim!=2 or v.shape[1]!=2 or len(v)<3:
            raise ValueError("ROI vertices must be native (x,y) pairs")
        poly=Polygon(np.vstack((v,v[0])),closed=True)
        yy,xx=np.indices(sampler.pa.shape)
        return (poly.contains_points(np.c_[xx.ravel(),yy.ravel()],radius=1e-10).reshape(xx.shape),
                poly.contains_points(np.c_[x.ravel(),y.ravel()],radius=1e-10).reshape(x.shape))
    def wedge(pa,r):
        return (pa>=20)&(pa<=80)&(r>=22)&(r<=122.5)
    return wedge(sampler.pa,sampler.radius),wedge(d.pa[:,None],d.rad[None,:])


def stage_archives(d):
    out=[]
    keys=("outward","static","signed","velocity","n_eff","trajectory_n_valid","rho_opt","candidate_count",
          "publication_valid","evidence")
    for sub in ("S0-P","S3-P"):
        with np.load(d.raw/sub/"evidence.npz") as z:
            out.append({k:z[k] for k in keys})
    return out


class Audit:
    def __init__(self,vertices=None):
        self.d=Inputs(DAY)
        d=self.d
        self.trace=[r for r in records(D40/DAY/"G0/decisions.jsonl.gz") if r["mode"]=="B0"]
        self.overlay=Overlay(self.trace,d.utc)
        self.vertices=vertices
        self.cart_roi,self.roi=roi_masks(d,vertices)
        self.main=(d.pa[:,None]>=90)&(d.pa[:,None]<=150)&np.ones((1,len(d.rad)),bool)
        self.stages=stage_archives(d)
        with np.load(d29.base.D22/DAY/"inputs.npz") as f:
            self.pre=f["polar"][0].transpose(0,2,1)
            self.pre_valid=f["polar_valid"].transpose(0,2,1)
            self.z=f["signed_z"]
            self.ts=f["ts"]
        self.qscale=float(np.quantile(d.ev[d.ev>0],.99))
        self.rdscale=float(np.quantile(abs(d.rd[d.valid]),.99))

    def frame(self,i):
        d=self.d
        a=self.trace[i]
        f=d.frame(i)
        model,keep=d.parts[i]
        ids=np.asarray(a["ids"])
        target=np.flatnonzero(ids==TARGET)
        slot=int(target[0]) if len(target) else None
        z=self.stages[int(d.timing["first"].iloc[i])]
        mask=z["publication_valid"][i]
        np.testing.assert_array_equal(np.where(mask,z["evidence"][i],0),d.ev[i])
        pre=np.where(self.pre_valid[i],self.pre[i],np.nan)
        p,n=np.maximum(d.signed[i],0),np.maximum(-d.signed[i],0)
        confirmed=(ids>0)&(ids!=TARGET)
        unconfirmed=ids==0
        q=f.q[slot] if slot is not None else np.full(f.valid.shape,np.nan)
        bg=model["bg"][:,None]*d.ev[i]
        unexplained=model["un"][:,None]*d.ev[i]
        other=f.q[confirmed].sum(axis=0)
        un=f.q[unconfirmed].sum(axis=0)
        np.testing.assert_allclose(np.nan_to_num(q)+other+un+bg+unexplained,d.ev[i],rtol=0,atol=1e-12)
        fields=dict(signed_rd=d.signed[i],positive_rd=p,negative_rd=n,absolute_rd=p+n,
                    preprocessing=pre,outward=z["outward"][i],static=z["static"][i],signed_ret=z["signed"][i],
                    ret=np.where(mask,d.ev[i],np.nan),target_q=q,other_confirmed_q=other,unconfirmed_q=un,
                    other_gaussian_q=other+un,background_q=bg,unexplained_q=unexplained)
        fields.update({k:np.where(mask,fields[k],np.nan) for k in
                       ("target_q","other_confirmed_q","unconfirmed_q","other_gaussian_q","background_q","unexplained_q")})
        shapes={}
        if slot is not None:
            _,cart,_=d.maps(i,slot)
            shapes={n:cart[j] for j,n in enumerate(("q","positive","negative","absolute","signed"))}
        trace=next((s for s in a["states"] if s["track"]==TARGET),None)
        obj=next((o for o in a["objects"] if o["track"]==TARGET),None)
        raw=C.rd_image(d,i)
        alpha=np.where(np.isfinite(shapes.get("q",np.nan)),
                       .82*magnitude(shapes.get("q",np.full(d.rd.shape[1:],np.nan)),self.qscale),0.)
        visible=composite(raw,i,d.utc,self.overlay.rows(i),lambda t,s:d.maps(t,s)[1],0,self.qscale)
        own=composite(raw,i,d.utc,self.overlay.rows(i,focus=TARGET),lambda t,s:d.maps(t,s)[1],0,self.qscale)
        return dict(fields=fields,slot=slot,model=model,keep=keep,ids=ids,params=f.params,stage=z,
                    predicted=trace["predicted_px"] if trace else None,object=obj,cart=shapes,alpha=alpha,
                    all_overlay=visible,target_overlay=own,rd=raw)


C=ref.fig


def verify_cell(a,i,pa,r,stage):
    """Reconstruct selected archived S0 outward and matched static contributions."""
    d=a.d
    raw=stage["velocity"][i,pa,r]
    rho=stage["rho_opt"][i,pa,r]
    if not np.isfinite(raw) or not np.isfinite(rho):
        return []
    win,_=get_trailing_window_indices(a.ts,i,6.)
    delta=a.ts[win]-a.ts[i]
    pos=d.rad[r]+kms_to_px_per_sec(float(raw),d.rsun)*delta
    dr=float(np.diff(d.rad).mean())
    def sample(where,field):
        rr=(where-d.rad[0])/dr
        low=np.clip(np.floor(rr).astype(int),0,len(d.rad)-2)
        k=np.clip((rr-low).astype(np.float32),0,1.)
        return (1-k)*field[win,pa,low]+k*field[win,pa,low+1]
    valid=(pos>=d.rad[0])&(pos<=d.rad[-1])&(sample(pos,a.pre_valid.astype(np.float32))>=.5)
    wt=np.where(valid,np.exp(delta/(3*3600)),0.)
    if not wt.any():
        return []
    eff=wt.sum()**2/(wt@wt)
    out=sample(pos,a.pre)*wt/np.sqrt(eff)
    sta=sample(np.full_like(pos,rho),a.pre)*wt/np.sqrt(eff)
    if not d.timing["first"].iloc[i]:
        np.testing.assert_allclose(out.sum(),stage["outward"][i,pa,r],rtol=1e-5,atol=1e-6)
        np.testing.assert_allclose(sta.sum(),stage["static"][i,pa,r],rtol=1e-5,atol=1e-6)
    return [dict(witness_pair=int(d.pair[j]),previous_radius=v,weight=w,valid=ok,positive_outward=x,
        positive_static=y,n_eff=eff,is_current=j==i) for j,v,w,ok,x,y in zip(win,pos,wt,valid,out,sta)]


def audit(root,vertices=None):
    a=Audit(vertices)
    d=a.d
    loc=root/DAY
    loc.mkdir(parents=True)
    np.savez_compressed(loc/"roi_masks.npz",cart=a.cart_roi,polar=a.roi,pa=d.pa,radius=d.rad,
                        vertices=np.asarray(vertices if vertices is not None else []).reshape(-1,2))
    (loc/"roi_geometry.json").write_text(json.dumps(dict(kind="user_pixel_polygon" if vertices else
        "fallback_retrospective_wedge",pa=[20,80] if not vertices else None,radius_px=[22,122.5] if not vertices else None,
        solar_center=[d.sx,d.sy],pixel_scale_arcsec=d.pixel_scale,px_per_rsun=d.rsun,cartesian_y="native north-up lower origin")))
    evidence=[]; ownership=[]; params=[]; static=[]; witness=[]; radial_rows=[]; opacity=[]; arrays={}; checks=[]
    for i,pair in enumerate(d.pair):
        if pair not in FOCUS:
            continue
        z=a.frame(i)
        f=z["fields"]
        slot=z["slot"]
        ref_fit=d.fits[i]
        with np.load(D39/DAY/"signed_rd_and_candidates.npz") as arc:
            np.testing.assert_array_equal(d.frame(i).q,arc[f"p{pair}_q"])
            np.testing.assert_array_equal(z["params"],arc[f"p{pair}_parameters"])
        checks.append(dict(pair=pair,Q_exact=True,parameters_exact=True,RET_exact=True,membership_source="D40 G0 B0"))
        for j,(pa,sg,amp) in enumerate(z["params"]):
            params.append(dict(pair=pair,slot=j,track=z["ids"][j],cpa=pa,sigma=sg,amplitude=amp,
                fwhm=min(360.,2*np.sqrt(2*np.log(2))*sg),background=ref_fit["background"],fit_r=ref_fit["r"],owned_q=ref_fit["mass"][j]))
        for name,roi in (("upper_left",a.roi),("main_comparison",a.main)):
            row=dict(pair=pair,roi=name,target_slot=slot,predicted=z["predicted"],samples=int(roi.sum()))
            for field,data in f.items():
                value=np.nansum(data[roi]) if np.isfinite(data[roi]).any() else np.nan
                row[field]=value
            evidence.append(row)
            ret=row["ret"]
            if ret>0:
                for field in ("target_q","other_confirmed_q","unconfirmed_q","background_q","unexplained_q"):
                    v=row[field]
                    ownership.append(dict(pair=pair,roi=name,field=field,mass=v,fraction=v/ret if np.isfinite(v) else np.nan))
        sig=z["stage"]
        support=sig["trajectory_n_valid"][i]
        pred_ratio=np.divide(f["static"],f["outward"],out=np.full(a.roi.shape,np.nan),where=f["outward"]>0)
        lost=a.roi&np.isfinite(f["signed_ret"])&(f["signed_ret"]<=0)&(f["outward"]>0)
        static.append(dict(pair=pair,static_nonpositive_cells=int(lost.sum()),static_nonpositive_positive_rd=float(np.nansum(f["positive_rd"][lost])),
            roi_ret_positive_cells=int((a.roi&(f["ret"]>0)).sum()),roi_s2_input_supported=int((a.roi&a.pre_valid[i]).sum()),
            mean_trajectory_count=float(np.nanmean(support[a.roi])),median_static_outward=float(np.nanmedian(pred_ratio[a.roi]))))
        if pair in (38,39,40):
            for kind,val in (("current_positive_peak",f["positive_rd"]),("static_removed_RD_peak",np.where(lost,f["positive_rd"],np.nan)),
                             ("target_q_peak",f["target_q"])):
                val=np.where(a.roi&np.isfinite(sig["velocity"][i]),val,np.nan)
                if not np.isfinite(val).any():
                    continue
                pa,r=np.unravel_index(np.nanargmax(val),val.shape)
                for w in verify_cell(a,i,pa,r,sig):
                    witness.append(dict(pair=pair,region=kind,pa=d.pa[pa],radius=d.rad[r],velocity=sig["velocity"][i,pa,r],
                        current_rd=f["positive_rd"][pa,r],B2=f["ret"][pa,r],**w))
        x=np.abs((d.pa-(z["params"][slot,0] if slot is not None else 50)+180)%360-180)
        sigma=z["params"][slot,1] if slot is not None else 30.
        for name,condition in (("full",np.full((len(d.pa),1),True)),("core",(x<=sigma)[:,None]),
                               ("shoulders",((x>sigma)&(x<=2*sigma))[:,None]),("lateral", (x>2*sigma)[:,None]),
                               ("outward_of_predicted",d.rad[None,:]>(z["predicted"] if z["predicted"] is not None else 75.))):
            sel=a.roi&condition
            for j,r in enumerate(d.rad):
                vals={k:np.nansum(v[:,j][sel[:,j]]) if np.isfinite(v[:,j][sel[:,j]]).any() else np.nan
                      for k,v in f.items()}
                radial_rows.append(dict(pair=pair,region=name,radius=r,radius_rsun=r/d.rsun,
                                        predicted=z["predicted"],**vals))
        q=z["cart"].get("q",np.full(d.sampler.pa.shape,np.nan))
        al=z["alpha"]
        positive=a.cart_roi&(q>0)
        dim=positive&(al<=.10)
        opacity.append(dict(pair=pair,slot=slot,scientific_q_cart_roi=np.nansum(q[a.cart_roi]) if slot is not None else np.nan,
            roi_positive_q_pixels=int(positive.sum()),q_pixels_at_alpha_le_0_10=int(dim.sum()),
            q_mass_at_alpha_le_0_10=float(np.nansum(q[dim])) if slot is not None else np.nan,
            maximum_current_alpha=float(al[a.cart_roi].max()),fixed_sequence_q_scale=a.qscale,
            projected_q_supported_pixels=int((a.cart_roi & np.isfinite(q)).sum()),
            mean_overlay_rgb_change=float(np.abs(z["all_overlay"].astype(float)-z["rd"])[a.cart_roi[::-1]].mean())))
        if pair in (38,39,40):
            arrays.update({f"p{pair}_{k}":v for k,v in f.items()})
            arrays.update({f"p{pair}_cart_{k}":v for k,v in z["cart"].items()})
            arrays.update({f"p{pair}_weights":z["model"]["w"],f"p{pair}_Y":d.projection[i],
                f"p{pair}_alpha":z["alpha"],f"p{pair}_rendered":z["all_overlay"],f"p{pair}_signed_z":a.z[i]})
    for name,rows in dict(roi_evidence_summary=evidence,roi_ownership_breakdown=ownership,gaussian_parameters=params,
        static_suppression_audit=static,temporal_cell_witnesses=witness,radial_profile_audit=radial_rows,
        overlay_opacity_audit=opacity,archive_parity=checks).items():
        pd.DataFrame(rows).to_csv(loc/(name+".csv"),index=False)
    np.savez_compressed(loc/"stage_arrays.npz",pa=d.pa,radius=d.rad,**arrays)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    p.add_argument("--roi-json",type=Path)
    q=p.parse_args()
    vertices=json.loads(q.roi_json.read_text()) if q.roi_json else None
    audit(OUT/q.run_id,vertices)
