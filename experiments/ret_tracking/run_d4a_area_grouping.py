"""Evaluate evidence area on the frozen D4-O hypotheses without fitting."""
import argparse
import json
import resource
import shutil
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d4o_overlap_grouping as prior

SOURCE = prior.OUT/"v02"
OUT = prior.OUT.parent/"ret_d4_area_grouping"
AREA_LOSSES = ("A0", "A1", "A2", "A3", "A4")
FIGURES = {
    "20101212_p036_7_vs_8", "20101212_p036_7-8_vs_9", "20101212_p036_9_vs_10",
    "G-S14_distant_weak", "H-outer_trailing", "H-neighbors", "H-weak",
}


def areas(observed, components):
    additive = np.sum(components, axis=0)
    envelope = np.max(components, axis=0)
    duplicate = additive-envelope
    ds, de = observed-additive, observed-envelope
    us, os = np.maximum(ds,0), np.maximum(-ds,0)
    ue, oe = np.maximum(de,0), np.maximum(-de,0)
    excess_penalty = 2*np.minimum(ue,duplicate)
    columns = dict(additive=additive,envelope=envelope,duplicate=duplicate,under_additive=us,
                   over_additive=os,under_envelope=ue,over_envelope=oe,additional_penalty=excess_penalty)
    totals = {key:float(value.sum()) for key,value in columns.items()}
    losses = (float(np.sum(ds**2)), totals["under_additive"]+totals["over_additive"],
              totals["under_envelope"]+totals["over_envelope"], totals["duplicate"],
              totals["under_envelope"]+totals["over_envelope"]+totals["duplicate"])
    return columns, totals, losses


def math_controls():
    x=np.linspace(-160,160,641)
    a=np.exp(-.5*(x/8)**2)
    b=np.exp(-.5*((x-12)/8)**2)
    distant=np.exp(-.5*((x-135)/8)**2)
    left,right=np.where(x<0,a,0),np.where(x>=0,b,0)
    tests=[
        ("P=S",a+b,[a,b]),("P=E",np.maximum(a,b),[a,b]),("identical",2*a,[a,a]),
        ("exact disjoint",left+right,[left,right]),("distant",a+distant,[a,distant]),
        ("strong weak",a+.1*b,[a,.1*b]),("single",a,[a]),
        ("three identical",3*a,[a,a,a]),("zero target",0*a,[a,b]),
    ]
    rows=[]
    for label,y,g in tests:
        m,t,v=areas(y,g)
        assert (m["duplicate"]>=0).all()
        for mode in ("additive","envelope"):
            np.testing.assert_allclose(m[f"under_{mode}"]+m[f"over_{mode}"],abs(y-m[mode]))
        if len(g)==2:
            np.testing.assert_allclose(m["duplicate"],np.minimum(*g),atol=1e-16)
        if len(g)==3:
            np.testing.assert_allclose(m["duplicate"],2*a)
        np.testing.assert_allclose(v[4]-v[1],t["additional_penalty"],atol=1e-12)
        assert v[4]>=v[1]-1e-12
        rows.append(dict(control=label,components=len(g),**t,**dict(zip(AREA_LOSSES,v)),passed=True))
    return rows


class Replay:
    def __init__(self, folder):
        self.folder=folder
        self.figures=folder/"figures"
        self.figures.mkdir(parents=True,exist_ok=False)
        self.fits=pd.read_csv(SOURCE/"fit_log.csv",float_precision="round_trip")
        self.saved=pd.read_csv(SOURCE/"pairwise_loss_comparison.csv").query("weight == 'amplitude' and loss == 'L0'")
        self.saved=self.saved.set_index(["case","margin","subtraction"])
        self.loss_rows=[]
        self.breakdown=[]
        self.skips=[]
        self.orders=[]

    def case(self,meta,obs,valid,radius,seeds,labels,first,second,archived=None,
             saved=None,patch_context=None,truth=None,render=False):
        name=meta["case"]
        reference=sorted(first+second)
        _, domains=prior.fit_domains(seeds,reference,valid,radius)
        frozen=[i for i in range(len(seeds)) if i not in reference]
        target=np.maximum(obs-archived[frozen].sum(axis=0),0) if frozen else obs
        fit=self.fits[self.fits.case.eq(name)]
        sep,merged=(prior.maps(fit[fit.hypothesis.eq(h)][list(prior.PARAMETERS)].to_numpy(),radius)
                    for h in ("separate","merged"))
        assert (len(sep),len(merged))==(2,1)
        for margin,domain in domains.items():
            for subtraction,p in (("clipped",target),("none",obs)):
                common=dict(**meta,margin=str(margin),subtraction=subtraction,weight="amplitude")
                y=p[domain]
                mass=float(y.sum())
                power=float(y@y)
                _,s,ls=areas(y,sep[:,domain])
                _,m,lm=areas(y,merged[:,domain])
                original=self.saved.loc[(name,str(margin),subtraction)]
                np.testing.assert_allclose([power,ls[0],lm[0]],
                    original[["denominator","separate","merged"]].to_numpy(float),rtol=2e-12,atol=2e-13)
                for hypothesis,t,v in (("separate",s,ls),("merged",m,lm)):
                    gap=v[4]-v[1]
                    np.testing.assert_allclose(gap,t["additional_penalty"],rtol=1e-10,atol=1e-10)
                    self.breakdown.append(dict(**common,hypothesis=hypothesis,observed_mass=mass,
                                              valid_cells=int(domain.sum()),a4_minus_a1=gap,**t))
                for key,a,b in zip(AREA_LOSSES,ls,lm):
                    den=power if key=="A0" else mass
                    delta=a-b
                    tol=np.finfo(float).eps*max(a,b,den)
                    direction="tie" if abs(delta)<=tol else "merge" if delta>0 else "separate"
                    self.loss_rows.append(dict(**common,loss=key,separate=a,merged=b,delta=delta,
                        full_frame_peak=float(obs[valid].max(initial=0.)),
                        denominator=den,normalized_separate=a/den if den else np.nan,
                        normalized_merged=b/den if den else np.nan,normalized_delta=delta/den if den else np.nan,
                        preference=direction if mass else "unsupported"))
        if name in FIGURES:
            draw_case(self.figures,name,target,sep,merged,domains[prior.BASE],radius)


def replay_synthetic(run):
    radius,_,_=prior._grid()
    available={c["id"]:c for c in [*prior.build_15_cases(),*prior.controlled_cases()]}
    for name,fit in run.fits[run.fits.dataset.ne("real")].groupby("case",sort=False):
        first=fit.iloc[0]
        meta={k:first[k] for k in ("case","dataset","pair","category","group_a","group_b")}
        if first.dataset=="sweep":
            params=fit[fit.hypothesis.eq("separate")][list(prior.PARAMETERS)].to_numpy()
            obs=prior.maps(params,radius).sum(axis=0)
            valid=np.ones_like(obs,bool)
            seeds=params[:,1:3].tolist()
            meta.update(separation_deg=first.separation_deg,amplitude_ratio=first.amplitude_ratio)
        else:
            c=available[name]
            obs,valid,seeds=c["obs"].astype(float),c["val"],list(zip(c["pa"],c["r"]))
        run.case(meta,obs,valid,radius,seeds,[1,2],[0],[1])


def draw_case(folder,name,p,separate,merged,domain,radius):
    from matplotlib import pyplot as plt
    s,_,_=areas(p,separate)
    m,_,_=areas(p,merged)
    first=[p,s["additive"],s["envelope"],s["duplicate"],m["additive"],s["additional_penalty"]]
    prior.six_maps(folder/f"{name}_area.png",first,domain,radius,
                   ["Observed P","Separate additive S","Separate envelope E","Duplicate S-E","Merged",
                    "Additional A4−A1 penalty"],
                   ["evidence"]*3+["duplicate","evidence","penalty"])
    fields=["under_envelope","over_envelope"]
    prior.six_maps(folder/f"{name}_residuals.png",
        [s[fields[0]],s[fields[1]],s["duplicate"],m[fields[0]],m[fields[1]],m["duplicate"]],
        domain,radius,["Separate U(E)","Separate O(E)","Separate D","Merged U","Merged O","Merged D"],
        ["residual","residual","duplicate"]*2)
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    bottom=np.zeros(2)
    for field,title,color in zip([*fields,"duplicate"],["Unexplained U","Excess O","Duplicate D"],
                                 ["tab:blue","tab:orange","tab:green"]):
        value=np.array([x[field][domain].sum() for x in (s,m)])
        axs[0].bar(["Separate","Merged"],value,bottom=bottom,label=title,color=color)
        bottom+=value
    axs[0].set_ylabel("Integrated evidence mass")
    axs[0].legend()
    r=int(np.argmax(s["duplicate"].sum(axis=0)))
    idx=np.where(domain[:,r])[0]
    for y,label in ((p,"P"),(s["additive"],"S"),(s["envelope"],"E"),(m["additive"],"Merged")):
        axs[1].plot(idx,y[idx,r],label=label)
    axs[1].fill_between(idx,s["envelope"][idx,r],s["additive"][idx,r],alpha=.25,label="S−E")
    axs[1].set(xlabel="PA (deg)",ylabel="Evidence",title=f"Cross section, r={radius[r]:.1f} px")
    axs[1].legend()
    fig.suptitle(name)
    fig.savefig(folder/f"{name}_breakdown.png",dpi=125)
    plt.close(fig)


def results(run):
    from matplotlib import pyplot as plt

    losses=pd.DataFrame(run.loss_rows)
    breakdown=pd.DataFrame(run.breakdown)
    base = losses[losses.margin.eq(str(prior.BASE)) & losses.subtraction.eq("clipped")]
    decisions=base.query("loss == 'A4'")[["case","delta","normalized_delta","preference"]]
    breakdown.to_csv(run.folder/"area_loss_breakdown.csv",index=False)
    losses.to_csv(run.folder/"area_loss_comparison.csv",index=False)
    pd.DataFrame(run.orders).drop(columns="weight").to_csv(run.folder/"grouping_order_diagnostics.csv",index=False)
    for cohort,table in (("synthetic",base[base.dataset.ne("real")]),("real",base[base.dataset.eq("real")])):
        grouping=["dataset","category","loss","preference"]
        if cohort=="real":
            grouping.insert(1,"day")
        (table.groupby(grouping).size().rename("cases").reset_index()
            .to_csv(run.folder/f"{cohort}_grouping_summary.csv",index=False))
    norm=losses.assign(full_peak_delta=lambda x:x.delta/x.full_frame_peak.where(x.full_frame_peak>0)**np.where(x.loss.eq("A0"),2,1))
    norm.to_csv(run.folder/"normalization_sensitivity.csv",index=False)
    coverage_columns=["case","hypothesis","members","sigma_pa","sigma_r_px","any_bound"]
    widths=run.fits[coverage_columns].copy()
    widths["widths"]=widths.apply(lambda r:f"{r.members}: {r.sigma_pa:.8g} deg / {r.sigma_r_px:.8g} px",axis=1)
    widths=widths.groupby(["case","hypothesis"]).agg(widths=("widths","; ".join),any_bound=("any_bound","any")).reset_index()
    for filename in ("seed_coverage_diagnostics.csv","patch_ownership_diagnostics.csv"):
        original=pd.read_csv(SOURCE/filename)
        original.merge(decisions,on="case",validate="many_to_one").merge(widths,on=["case","hypothesis"],validate="many_to_one").to_csv(
            run.folder/filename,index=False)
    sweep=base[base.dataset.eq("sweep")]
    bs=breakdown[breakdown.dataset.eq("sweep")&breakdown.margin.eq(str(prior.BASE))&breakdown.subtraction.eq("clipped")]
    values=["under_additive","over_additive","under_envelope","over_envelope","duplicate"]
    wide=bs.pivot(index="case",columns="hypothesis",values=values)
    wide.columns=["_".join(x) for x in wide.columns]
    sweep.merge(wide,on="case",validate="many_to_one").to_csv(run.folder/"synthetic_separation_sweep.csv",index=False)
    fig,axs=plt.subplots(4,2,figsize=(12,12),layout="constrained",sharex="col")
    for j,(ratio,g) in enumerate(sweep.groupby("amplitude_ratio",sort=False)):
        t=g[g.loss.eq("A4")].set_index("case").join(wide).sort_values("separation_deg")
        x=t.separation_deg
        axs[0,j].semilogy(x,t.duplicate_separate,".-")
        for i,field in ((1,"under"),(2,"over")):
            for hyp in ("separate","merged"):
                axs[i,j].plot(x,t[f"{field}_envelope_{hyp}"],".-",label=hyp)
            axs[i,j].legend()
        for loss,group in g[g.loss.isin(["A1","A2","A4"])].groupby("loss"):
            group=group.sort_values("separation_deg")
            axs[3,j].plot(group.separation_deg,group.normalized_delta,".-",label=loss)
        axs[3,j].axhline(0,color="gray",lw=.6)
        axs[3,j].legend()
        axs[3,j].set_xlabel("PA separation (deg)")
        for ax,title in zip(axs[:,j],["Duplicate evidence","Unexplained evidence","Excess evidence","Global normalized delta"]):
            ax.set_title(f"{title} | amplitude ratio {ratio:g}")
    fig.savefig(run.figures/"synthetic_separation_sweep.png",dpi=125)
    plt.close(fig)
    for case in FIGURES:
        source=SOURCE/"figures"/f"{case}_rd.png"
        if source.exists():
            shutil.copyfile(source,run.figures/source.name)
    with ZipFile(run.folder/"diagnostic_pngs.zip","w",ZIP_DEFLATED) as zipf:
        for path in sorted(run.figures.glob("*.png")):
            zipf.write(path,path.name)
    assert len(losses)==len(run.saved)*5
    return len(base)//5,len(losses)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",required=True)
    a=parser.parse_args()
    started=perf_counter()
    folder=OUT/a.run_id
    run=Replay(folder)
    pd.DataFrame(math_controls()).to_csv(folder/"mathematical_verification.csv",index=False)
    replay_synthetic(run)
    prior.run_real(run)
    cases,rows=results(run)
    runtime=dict(cases=cases,loss_rows=rows,fit_calls=0,seconds=perf_counter()-started,
                 peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (folder/"runtime.json").write_text(json.dumps(runtime,indent=2))
    print(runtime)


if __name__=="__main__":
    main()
