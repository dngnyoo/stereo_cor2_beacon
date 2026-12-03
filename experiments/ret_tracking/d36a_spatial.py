"""Independent footprint and temporal-source measurements for the D36-A audit."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d32_initial import STATIC
from experiments.ret_tracking.d33_inputs import d29, load, records
from experiments.ret_tracking.d36_fit import sequential
from experiments.ret_tracking.run_d36a import DAY, SOURCE, REGIONS


def radial_summary(radius,weights):
    total=weights.sum()
    if not total:
        return dict(mass=0,peak=None,centroid=None,p10=None,p50=None,p90=None)
    q=np.interp([.1,.5,.9],np.cumsum(weights)/total,radius)
    return dict(mass=total,peak=radius[np.argmax(weights)],centroid=weights@radius/total,p10=q[0],p50=q[1],p90=q[2])


def run(root):
    rd=ref.d19.d18.Inputs(DAY)
    d,rad,rsun,_,_=load(DAY,"B2-100")
    t=pd.read_csv(root/"observation_timeline.csv")
    patches=pd.read_csv(root/"patch_decomposition.csv")
    spatial=np.load(root/"spatial_fields.npz")
    tracks=pd.read_csv(root/"track_lifecycle_audit.csv")
    a=pd.read_csv(root/"gaussian_association_audit.csv")
    selected=a[(a["mode"]=="E7")&(a.pair==41)&(a.online_track==10)]
    assert len(selected)==1
    s=spatial["E7_Pair041_online"]==10
    pa=rd.geometry.patch_pa
    radius=rd.geometry.patch_rad
    zone=(radius>=22)&(radius<=122.5)
    region_areas={name:zone&(pa>=lo)&(pa<=hi) for name,(lo,hi) in REGIONS.items()}
    mixed=[]
    for name,mask in {**region_areas,"other":~np.logical_or.reduce(list(region_areas.values()))}.items():
        y,x=np.nonzero(s&mask)
        mixed.extend(dict(region=name,patch_id=int(j*64+k),pa=pa[j,k],radius=radius[j,k]) for j,k in zip(y,x))
    assert len(mixed)==99
    pd.DataFrame(mixed).to_csv(root/"Pair041_mixed_support.csv",index=False)
    p=patches[patches.pair==39].copy()
    p["decomposition_error"]=p.residual-p.unconfirmed_q-p.background_q-p.unexplained_q
    assert np.max(np.abs(p.decomposition_error))<1e-10
    p.to_csv(root/"Pair039_patch_residuals.csv",index=False)
    patches[patches.pair==38].to_csv(root/"Pair038_patch_ownership.csv",index=False)
    fits=pd.read_csv(root/"focused_control_comparison.csv")
    fits[fits.pair==40].to_csv(root/"Pair040_control_comparison.csv",index=False)
    radial=pd.read_csv(root/"radial_profiles.csv")
    radial[radial.pair==38].to_csv(root/"Pair038_radial_profiles.csv",index=False)
    life_summary=tracks.groupby(["mode","pair"],as_index=False).agg(
        accepted_associations=("associated","sum"),active_rows=("track","size"),
        scientific_p04=("science","sum"),delayed_on_active_p04=("delayed","sum"))
    life_summary.to_csv(root/"frame_state_summary.csv",index=False)
    candidate=pd.read_csv(root/"candidate_competition.csv")
    candidate[candidate.pair==39].to_csv(root/"Pair039_candidate_competition.csv",index=False)

    i=int(t.index[t.pair==38][0])
    ang=(d.pa>=90)&(d.pa<=150)
    main=region_areas["main"]&(d.states[i]==1)
    calibr=dict(radius_px=rad,radius_rsun=rad/rsun)
    with np.load(d29.base.D22/DAY/"inputs.npz") as raw, np.load(STATIC/"v01"/DAY/"S0-P/evidence.npz") as static:
        measurement={name:static[name][i,ang] for name in
                     ("outward","static","local_outward","local_static","velocity","n_eff","n_valid","trajectory_n_valid")}
        pos=raw["polar"][0,i].T[ang]
        signed=raw["polar"][2,i].T[ang]
        measurements=[dict(radius_px=r,radius_rsun=r/rsun,positive_preprocessed=pos[:,j].sum(),
                         signed_channel=signed[:,j].sum(),**{k:np.nansum(v[:,j]) for k,v in measurement.items()
                         if k not in ("velocity","n_eff","n_valid","trajectory_n_valid")})
                     for j,r in enumerate(rad)]
        pd.DataFrame(measurements).to_csv(root/"Pair038_RET_intermediates.csv",index=False)
        np.savez_compressed(root/"Pair038_RET_intermediates.npz",**calibr,pa=d.pa[ang],
                            current_positive=pos,**measurement)
        summary=[]
        for mode in ("O0","E5","E7"):
            key=f"{mode}_Pair038"
            q=spatial[key+"_q"][0,ang]
            j,r=np.unravel_index(q.argmax(),q.shape)
            summary.append(dict(mode=mode,field="main_q",**radial_summary(rad,q.sum(axis=0)),
                                max_pa=d.pa[ang][j],max_cell_radius=rad[r],
                                **{name:v[j,r] for name,v in measurement.items()}))
        summary.extend(dict(mode="shared",field=name,**radial_summary(rad,value)) for name,value in (
            ("preprocessed_current",pos.sum(axis=0)),("accumulated_ret",d.evidence[i,ang].sum(axis=0)),
            ("p04", np.histogram(radius[main],bins=np.r_[rad-np.diff(rad).mean()/2,rad[-1]+np.diff(rad).mean()/2])[0])))
    pd.DataFrame(summary).to_csv(root/"Pair038_quantitative_spatial_summary.csv",index=False)
    i=int(t.index[t.pair==40][0])
    controls=[]
    for rule in ("none","sigma","background"):
        for alpha in (0.,.01):
            q=sequential(d.projection[i],d.pa,rule,alpha,trace=True)
            controls.append(dict(rule=rule,alpha=alpha,k=q["k"],r=q["r"],b=q["b"],stop=q["stop"],
                               excluded=int(np.any(q["masks"],axis=0).sum())))
    pd.DataFrame(controls).to_csv(root/"Pair040_equal_alpha_ablation.csv",index=False)
    (root/"regions.json").write_text('{"upper_left":{"PA":[20,80],"radius_px":[22,122.5]},"main":{"PA":[90,150],"radius_px":[22,122.5]},"semantics":"retrospective sector proxies, not event labels"}\n')


if __name__=="__main__":
    run(Path(sys.argv[1]))
