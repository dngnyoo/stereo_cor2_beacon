"""D23 evidence summaries, retrospective D21 comparison, and target-day export."""
import argparse
import json
import resource
from time import perf_counter
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking import d22_ret_review as ref
from experiments.ret_tracking.run_d23_static_ablation import OUT, FOCUS, base
from experiments.ret_tracking.region_tracking_output import inverse_raster

MODELS = tuple(f"S{i}-{p}" for p in "PNA" for i in range(4))


def tracking(root, day):
    start = perf_counter()
    z, _, saved, source = ref.read(base.OUT/"v01",day)
    data = ref.d19.d18.Inputs(day)
    dest = root/day/"gaussian"
    dest.mkdir()
    target = np.asarray(saved.subset=="EVALUATION")
    h = (source["timestamp_ns"]-source["timestamp_ns"][0])/3.6e12
    references = ref.d19.d18.archived(day,data,z)[0]["E1 B2 pre-gate"] if day=="20101212" else None
    rows, summaries = [], []
    alpha = .01
    with (dest/"history.jsonl").open("x") as log:
        for mode in MODELS:
            with np.load(root/day/mode/"evidence.npz") as f:
                p,valid,obs = f["evidence"],f["publication_valid"],f["pa_time_sum"]
            p = np.where(valid,p,0)
            sampler = ref.d19.patch_cache(data,valid,z["radius_px"])
            for segment,g in saved[saved.segment>=0].groupby("segment"):
                ix = g.index.to_numpy()
                t = h[ix]-h[ix[0]]
                yy = obs[ix]
                tick = perf_counter()
                best,trials,reason = ref.stop_counts(ref.fit_steps(yy,np.isfinite(yy),t,z["pa_deg"],
                                                                    "min",0,{},{}),alpha,"A2",8)
                rows.append(dict(mode=mode,segment=segment,
                                 **ref.d21.pack(best,trials,reason,alpha,perf_counter()-tick)))
                par = best[0]
                model = ref.fields(par,t,z["pa_deg"],"M1")[0]
                case = dest/mode/f"{alpha:g}"/f"segment_{segment:02d}"
                ref.d21.save_case(case,par,p,valid,yy,model,segment*8+np.arange(1,len(par)+1),
                                  ix,data,sampler,z,target,references)
                summaries.append(pd.read_csv(case/"frame.csv").assign(mode=mode,segment=segment))
                for pp,rr in trials:
                    log.write(json.dumps(dict(mode=mode,segment=segment,params=pp.tolist(),**rr))+"\n")
            print(day,mode,"Gaussian complete",flush=True)
    pd.DataFrame(rows).to_csv(dest/"selected.csv",index=False)
    pd.concat(summaries,ignore_index=True).to_csv(dest/"frame_summary.csv",index=False)
    (dest/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")


def summarize(root,day):
    z,_,saved,_ = ref.read(base.OUT/"v01",day)
    data = ref.d19.d18.Inputs(day)
    loc = root/day
    pa = z["pa_deg"][:,None]
    rad = z["radius_rsun"][None,:]
    band = (pa>=87)&(pa<=135)
    regions = dict(outer=band&(rad>=7)&(rad<12),trailing=band&(rad>=4)&(rad<7),
                   lower=np.broadcast_to((pa>=25)&(pa<=55), (len(pa),rad.size)),
                   weak=np.broadcast_to((pa>=200)&(pa<=220),(len(pa),rad.size)),
                   pa110=np.broadcast_to((pa>=105)&(pa<=115),(len(pa),rad.size)))
    rp,rb,grid = inverse_raster(z["radius_px"],data.geometry.sx,data.geometry.sy)
    footprints = np.repeat(np.repeat(data.states==1,4,axis=1),4,axis=2)
    rows = []
    for mode in MODELS:
        with np.load(loc/mode/"evidence.npz") as f:
            e,static,local,out = (f[k] for k in ("evidence","static","local_static","outward"))
            valid,ps,vel,signed = (f[k] for k in ("publication_valid","pa_time_sum","velocity","signed"))
            count,n_eff = f["candidate_count"],f["n_eff"]
        prev = None
        for i,pair in enumerate(z["pair_index"]):
            v = valid[i]
            q = np.where(v,e[i],0.)
            xy = np.where(grid & data.valid[i] & v[rp,rb],q[rp,rb],0.)
            a = np.nan_to_num(ps[i])
            sim = np.nan
            if prev is not None and saved.segment.iloc[i] == saved.segment.iloc[i-1]:
                den = np.linalg.norm(a)*np.linalg.norm(prev)
                if den:
                    sim = np.dot(a,prev)/den
            prev = a if v.any() else None
            r = q.sum(axis=0,dtype=float)
            mass = r.sum()
            center = np.dot(r,rad.ravel())/mass if mass else np.nan
            width = np.sqrt(np.dot(r,(rad.ravel()-center)**2)/mass) if mass else np.nan
            speeds = vel[i][v & (q>0)]
            rows.append(dict(mode=mode,pair=pair,target=saved.subset.iloc[i]=="EVALUATION",
                available=bool(v.any()),mass=mass,inside=xy[footprints[i]].sum(),outside=xy[~footprints[i]].sum(),
                outward=np.nansum(np.where(v,out[i],np.nan)),maximum=np.nansum(np.where(v,static[i],np.nan)),
                local=np.nansum(np.where(v,local[i],np.nan)),signed=np.nansum(np.where(v,signed[i],np.nan)),
                velocity_mean=np.mean(speeds) if len(speeds) else np.nan,
                **{f"velocity_p{pct}":np.percentile(speeds,pct) if len(speeds) else np.nan for pct in (10,50,90)},
                candidates=np.mean(count[i][v]) if v.any() else np.nan,
                support=np.mean(n_eff[i][v]) if v.any() else np.nan,centroid_rsun=center,width_rsun=width,pa_cosine=sim,
                **{key:q[region].sum() for key,region in regions.items()}))
    pd.DataFrame(rows).to_csv(loc/"evidence_diagnostics.csv",index=False)
    polarity_diagnostics(loc)


def polarity_diagnostics(loc):
    curves = [pd.read_csv(loc/f"velocity_{p}.csv") for p in "PNA"]
    p,n,a = curves
    shared = p.publication_valid & p.s_stat_neff.notna() & n.s_stat_neff.notna() & a.s_stat_neff.notna()
    p,n,a = (f[shared].copy() for f in curves)
    np.testing.assert_allclose(a.s_out_neff, p.s_out_neff+n.s_out_neff,atol=3e-6,rtol=5e-6)
    assert np.all(a.s_stat_neff <= p.s_stat_neff+n.s_stat_neff+5e-6)
    assert np.all(a.s_stat_neff >= np.maximum(p.s_stat_neff,n.s_stat_neff)-5e-6)
    keys = ["pair","pa","radius_px","radius_rsun","velocity"]
    x = p[keys].assign(outward_gain=a.s_out_neff-p.s_out_neff,
          static_gain=a.s_stat_neff-p.s_stat_neff,net_gain=a.d_neff-p.d_neff,
          maximum_sum_gap=p.s_stat_neff+n.s_stat_neff-a.s_stat_neff,
          rho_P=p.rho_opt,rho_N=n.rho_opt,rho_A=a.rho_opt,
          local_dropped=p.n_valid-p.local_n_valid,candidate_count=p.candidate_count)
    ids = keys[:-1]
    pv = p.loc[p.groupby(ids).d_neff.idxmax(), keys+["d_neff"]].rename(columns={"d_neff":"base_score"})
    av = a.loc[a.groupby(ids).d_neff.idxmax(), keys+["d_neff"]].rename(columns={"velocity":"velocity_A","d_neff":"score_A"})
    x = x.merge(pv[ids+["velocity"]].assign(selected_P=True),on=keys,how="left")
    selected = x[x.selected_P==True].merge(av,on=ids)
    selected["reselection_gain"] = selected.score_A-(selected.net_gain+pv.set_index(ids).loc[
        pd.MultiIndex.from_frame(selected[ids]),"base_score"].to_numpy())
    x.to_csv(loc/"polarity_same_support.csv",index=False)
    selected.to_csv(loc/"polarity_at_positive_winner.csv",index=False)


def heat(ax,a,title,extent=None,lim=None,log=False,cmap="magma"):
    if log:
        a = np.log1p(a)
        lim = None if lim is None else tuple(np.log1p(lim))
    ax.imshow(a, origin="lower", aspect="auto", extent=extent, cmap=cmap,
              vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1])
    ax.set_title(title,fontsize=9)


def plots(root,day):
    z,t,saved,source = ref.read(base.OUT/"v01",day)
    data = ref.d19.d18.Inputs(day)
    loc = root/day
    dest = loc/"figures"
    dest.mkdir()
    frames = np.flatnonzero(np.isin(z["pair_index"],FOCUS[day]))
    radius = (z["radius_rsun"][0],z["radius_rsun"][-1],0,360)
    for pol in "PNA":
        sample = {}
        for k in range(4):
            with np.load(loc/f"S{k}-{pol}"/"evidence.npz") as f:
                sample[k] = np.where(f["publication_valid"][frames],f["evidence"][frames],np.nan)
        upper = max(np.nanmax(q) for q in sample.values()) or 1.
        for log in (False,True):
            g,axs=plt.subplots(len(frames),4,figsize=(15,2.05*len(frames)),squeeze=False,layout="constrained")
            for row,i in enumerate(frames):
                for k in range(4):
                    heat(axs[row,k],sample[k][row],f"Pair {z['pair_index'][i]:03d} | S{k}-{pol}",radius,(0,upper),log)
            g.suptitle(("log1p display" if log else "Linear evidence")+f" | shared 0–{upper:.3g}")
            g.savefig(dest/f"ablation_{pol}_{'log' if log else 'linear'}.png",dpi=103)
            plt.close(g)
    for projection in ("sum","max"):
        panels = {}
        for mode in MODELS:
            with np.load(loc/mode/"evidence.npz") as f:
                panels[mode]=f[f"pa_time_{projection}"].T
        upper=max(np.nanmax(x) for x in panels.values()) or 1.
        g,axs=plt.subplots(4,3,figsize=(15,11),layout="constrained")
        import matplotlib.dates as mdates
        tt=mdates.date2num(pd.to_datetime(z["timestamp_ns"],utc=True).to_pydatetime())
        cuts=np.r_[0,np.flatnonzero(np.diff(tt)*1440>75)+1,len(tt)]
        cmap = plt.cm.magma
        for k in range(4):
            for j,pol in enumerate("PNA"):
                ax=axs[k,j]
                for start,stop in zip(cuts[:-1],cuts[1:]):
                    ax.pcolormesh(tt[start:stop],z["pa_deg"],panels[f"S{k}-{pol}"][:,start:stop],
                                  shading="nearest",cmap=cmap,vmin=0,vmax=upper)
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
                ax.tick_params(axis="x", labelrotation=20)
                ax.set_title(f"S{k}-{pol}")
                ax.set_ylabel("PA (deg)")
        g.suptitle(f"PA–Time {projection} | shared absolute 0–{upper:.3g}")
        g.savefig(dest/f"pa_time_{projection}.png",dpi=115)
        plt.close(g)
    for i in frames:
        g,axs=plt.subplots(3,7,figsize=(24,9),layout="constrained")
        signed_z=np.where(data.valid[i],source["signed_z"][i],np.nan)
        rd=ref.fig.rd_image(data,i)
        for j,pol in enumerate("PNA"):
            axs[j,0].imshow(rd); axs[j,0].set_axis_off()
            az = max(np.nanmax(abs(signed_z)),1.)
            heat(axs[j,1],signed_z,"Signed Z",lim=(-az,az),cmap="RdBu_r")
            with np.load(loc/f"S0-{pol}"/"evidence.npz") as f:
                v=f["publication_valid"][i]
                q=[np.where(v,f[key][i],np.nan) for key in ("outward","static","local_static","signed","evidence")]
            upper=max((float(x[np.isfinite(x)].max()) for x in q if np.isfinite(x).any()),default=1.) or 1.
            for k,(x,label) in enumerate(zip(q,("Outward","Maximum static","Local static","Signed O−B","Final S0"))):
                heat(axs[j,k+2],x,pol+" | "+label,radius,(-upper,upper) if k==3 else (0,upper),
                     cmap="RdBu_r" if k==3 else "magma")
        g.suptitle(data.header(i)+" | all components sampled at S0 velocity; local uses its common support")
        g.savefig(dest/f"Pair{z['pair_index'][i]:03d}_decomposition.png",dpi=99)
        plt.close(g)
    curves_plot(loc,dest,day)
    gaussian_plot(loc,dest,z,saved)


def curves_plot(loc,dest,day):
    pair, pa = {"20101212":(36,110),"20240503":(121,110),"20240510":(134,60)}[day]
    g,axs=plt.subplots(3,3,figsize=(15,10),layout="constrained")
    for j,pol in enumerate("PNA"):
        x=pd.read_csv(loc/f"velocity_{pol}.csv").query("pair==@pair and pa==@pa")
        x=x.loc[x.radius_rsun.sub(8).abs()==x.radius_rsun.sub(8).abs().min()]
        for key in ("s_out_neff","s_stat_neff","local_static"):
            axs[0,j].plot(x.velocity,x[key],label=key)
        for key in ("d_neff","half_diff","local_diff","s_out_neff"):
            axs[1,j].plot(x.velocity,x[key],label=key)
            if x[key].notna().any():
                axs[1,j].axvline(x.loc[x[key].idxmax(),"velocity"],ls=":",alpha=.55)
        for key in ("n_valid","local_n_valid","n_eff","candidate_count"):
            axs[2,j].plot(x.velocity,x[key],label=key)
        for ax in axs[:,j]:
            ax.set_title(pol); ax.set_xlabel("km/s"); ax.legend(fontsize=7)
    g.suptitle(f"{day} Pair {pair} | PA {pa}° | near 8 solar radii")
    g.savefig(dest/"velocity_response.png",dpi=119)
    plt.close(g)


def gaussian_plot(loc,dest,z,saved):
    g,axs=plt.subplots(4,3,figsize=(16,12),layout="constrained")
    for k in range(4):
        for j,pol in enumerate("PNA"):
            mode=f"S{k}-{pol}"
            ax=axs[k,j]
            with np.load(loc/mode/"evidence.npz") as f:
                observed=f["pa_time_sum"]
            heat(ax,observed.T,mode,(0,len(observed)-1,0,360))
            for path in (loc/"gaussian"/mode/"0.01").glob("*/ownership.npz"):
                with np.load(path) as f:
                    ix=f["frame"]
                seg=saved.segment.iloc[ix[0]]
                params=pd.read_json(loc/"gaussian"/"history.jsonl",lines=True)
                selected=pd.read_csv(loc/"gaussian"/"selected.csv")
                ink=int(selected.loc[(selected["mode"]==mode)&(selected.segment==seg),"selected_k"].iloc[0])
                cand=params[(params["mode"]==mode)&(params.segment==seg)]
                p=next(np.asarray(a) for a in cand.params if len(a)==ink)
                hours=(z["timestamp_ns"][ix]-z["timestamp_ns"][ix[0]])/3.6e12
                models=ref.fields(p,hours,z["pa_deg"],"M1")[0]
                for idx,m in enumerate(models):
                    peak=np.argmax(m,axis=1) if m.shape[0]==len(ix) else np.argmax(m,axis=0)
                    if len(peak)==len(ix):
                        breaks=np.flatnonzero(abs(np.diff(peak))>180)+1
                        for part in np.split(np.arange(len(ix)),breaks):
                            ax.plot(ix[part],peak[part],lw=.8)
                        ax.text(ix[len(ix)//2],peak[len(ix)//2],str(seg*8+idx+1),fontsize=5,color="white")
    g.suptitle("D21 M1/A2 | PA–Time sum and fitted model centers | independent model IDs")
    g.savefig(dest/"gaussian_comparison.png",dpi=112)
    plt.close(g)


def animate(root,day):
    start=perf_counter()
    z,_,saved,_=ref.read(base.OUT/"v01",day)
    loc=root/day
    data=ref.d19.d18.Inputs(day)
    target=ref.d21.target_indices(saved.subset)
    selected=pd.read_csv(loc/"gaussian/selected.csv")
    for pol in "PA":
        configs=[f"S{k}-{pol}" for k in range(4)]
        evidence,owners,detail={},{},{}
        for mode in configs:
            with np.load(loc/mode/"evidence.npz") as f:
                evidence[mode]=np.where(f["publication_valid"],f["evidence"],np.nan)
            owners[mode]=np.zeros(data.states.shape,np.int32)
            detail[mode]=selected[selected["mode"]==mode].set_index("segment")
            for path in (loc/"gaussian"/mode/"0.01").glob("*/ownership.npz"):
                with np.load(path) as f:
                    owners[mode][f["frame"]]=f["patch_owners"]
        scale=max(float(np.nanmax(x[target])) for x in evidence.values()) or 1.
        for topic in ("evidence","ownership"):
            dest=loc/"animations"/f"{pol}_{topic}"
            frames=dest/"frames"
            frames.mkdir(parents=True)
            files=[]
            for i in target:
                rd=ref.fig.rd_image(data,i)
                det=data.states[i]==1
                tiles=[ref.fig.panel(Image.fromarray(rd),"Canonical RD"),
                       ref.fig.panel(ref.fig.patch_overlay(rd,det),"Detected P04")]
                for mode in configs:
                    if topic=="evidence":
                        e=evidence[mode][i]
                        tiles.append(ref.fig.panel(ref.fig.polar_frame(e,np.isfinite(e),scale),
                                                  f"{mode} | absolute 0–{scale:.3g}"))
                    else:
                        seg=saved.segment.iloc[i]
                        name=f"{mode} | QC/unavailable"
                        if seg>=0:
                            kv=detail[mode].loc[seg]
                            name=f"{mode} | K {kv.selected_k} | active {kv.active}"
                        tiles.append(ref.d19.d18.view_patch(rd,det,owners[mode][i],3,name))
                path=frames/f"Pair{z['pair_index'][i]:03d}.png"
                ref.fig.canvas(tiles,data.header(i)+" | "+topic+" | target day only",3).save(path,compress_level=2)
                files.append(path)
            ref.frames_export(dest,files,target,data,z,saved)
    (loc/"visualization_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")


def synthetic(root):
    from experiments.ret_tracking.d23_static_synthetic import run
    start=perf_counter()
    loc=root/"synthetic"
    if not (loc/"metrics.csv").is_file():
        run(loc)
    x=pd.read_csv(loc/"metrics.csv")
    c=pd.read_csv(loc/"velocity_response.csv")
    rows=[]
    for condition in ("fixed","visible"):
        for speed in (100,300,500,1000,1500):
            case=f"speed_{speed}_{condition}"
            group=c[(c.case==case)&(c.polarity=="P")].copy()
            group["extent"]=group.radius_max-group.radius_min
            true=group.loc[group.velocity==speed].iloc[0]
            matched=group[(group.n_valid==true.n_valid)&np.isclose(group.n_eff,true.n_eff)]
            rows.append(dict(case=case,true_velocity=speed,exact_support=int(true.n_valid),
                interval_at_truth=true.extent,candidates_at_truth=true.candidate_count,
                penalty_at_truth=true.s_stat_neff,within_support_n=len(matched),
                interval_penalty_pearson=(matched.extent.corr(matched.s_stat_neff)
                                         if len(matched)>2 and matched.s_stat_neff.std()>1e-7
                                         and matched.extent.std()>1e-7 else np.nan),
                **{f"S{k}_selected":x[(x.case==case)&(x.polarity=="P")&(x["mode"]==k)].selected_at_reference.iloc[0]
                   for k in range(4)}))
    pd.DataFrame(rows).to_csv(loc/"velocity_bias.csv",index=False)
    g,axs=plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
    pairs=x[(x.polarity=="P")&x.case.str.startswith(("crossing_","mixed_"))&~x.case.str.startswith("mixed_pair")]
    for ax,kind in zip(axs,("mixed","crossing")):
        for mode,t in pairs[pairs.case.str.startswith(kind)].groupby("mode"):
            t=t.sort_values("ratio")
            ax.plot(t.stationary_mass,t.moving_mass,marker="o",label=f"S{mode}")
            for r in t.itertuples():
                ax.annotate(f"{r.ratio:g}",(r.stationary_mass,r.moving_mass),fontsize=6)
        ax.set_title(kind+" | labels give stationary/moving amplitude")
        ax.set_xlabel("Stationary footprint mass"); ax.set_ylabel("Moving footprint mass"); ax.legend()
    case=c[(c.case=="speed_500_visible")&(c.polarity=="P")]
    for k in ("s_out_neff","s_stat_neff","local_static","d_neff"):
        axs[2].plot(case.velocity,case[k],label=k)
    axs[2].axvline(500,ls="--",color="black")
    axs[2].set_xlabel("km/s"); axs[2].set_title("True speed 500 km/s"); axs[2].legend(fontsize=7)
    g.savefig(loc/"tradeoffs.png",dpi=145)
    plt.close(g)
    (loc/"plot_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")


def verify(root):
    rows=[]
    for day,count in zip(base.raw.DAYS,(33,43,43)):
        loc=root/day
        z,_,saved,source=ref.read(base.OUT/"v01",day)
        target=ref.d21.target_indices(saved.subset)
        assert len(target)==count
        for mode in MODELS:
            with np.load(loc/mode/"evidence.npz") as f:
                np.testing.assert_array_equal(f["utc_ns"],z["timestamp_ns"])
                v,e=f["publication_valid"],f["evidence"]
                assert not v[~source["accepted"]].any()
                assert np.all(e[v]>=0)
                np.testing.assert_array_equal(f["pa_time_sum"],base.raw.project(e,v,2)[0])
        no_static={}
        for pol in "PNA":
            samples=[]
            for k in range(4):
                with np.load(loc/f"S{k}-{pol}"/"evidence.npz") as f:
                    samples.append((f["evidence"],f["publication_valid"]))
                    if k==2:
                        published=f["publication_valid"]
                        assert np.all(f["n_valid"][published]<=f["trajectory_n_valid"][published])
            zero, one, _, half=samples
            np.testing.assert_array_equal(zero[1],half[1])
            assert not (zero[1]&~one[1]).any()
            take=zero[1]
            assert np.all(zero[0][take]<=half[0][take]+2e-6)
            assert np.all(half[0][take]<=one[0][take]+2e-6)
            no_static[pol]=one
        for pol in "PN":
            e,v=no_static[pol]
            np.testing.assert_array_equal(v,no_static["A"][1])
            assert np.all(e[v]<=no_static["A"][0][v]+5e-6)
        for j,pol in enumerate("PNA"):
            cases=loc/"gaussian"/f"S0-{pol}"/"0.01"
            original=base.OUT/"v01"/day/"gaussian"/f"E{j}"/"0.01"
            for path in cases.glob("*/ownership.npz"):
                with np.load(path) as current, np.load(original/path.parent.name/path.name) as prior:
                    np.testing.assert_array_equal(current["frame"],prior["frame"])
                    np.testing.assert_array_equal(current["patch_owners"],prior["patch_owners"])
        for name in ("P_evidence","P_ownership","A_evidence","A_ownership"):
            d=loc/"animations"/name
            info=json.loads((d/"export.json").read_text())
            manifest=pd.read_csv(d/"target_manifest.csv")
            np.testing.assert_array_equal(manifest.pair,z["pair_index"][target])
            np.testing.assert_array_equal(pd.to_datetime(manifest.utc,utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64),
                                          z["timestamp_ns"][target])
            with Image.open(d/"tracking.gif") as im,ZipFile(d/"tracking.zip") as zipf:
                assert im.n_frames==count
                assert zipf.namelist()==manifest.filename.tolist()
                assert zipf.testzip() is None
                for filename in zipf.namelist():
                    assert zipf.read(filename)==(d/"frames"/filename).read_bytes()
            rows.append(dict(date=day,topic=name,qc_excluded=int((~source["accepted"][target]).sum()),**info))
    pd.DataFrame(rows).to_csv(root/"verified_exports.csv",index=False)
    files=sorted(f for f in root.rglob("*") if f.is_file())
    with (root/"artifacts.sha256").open("x") as out:
        for f in files:
            out.write(f"{base.raw.sha(f)}  {f.relative_to(root)}\n")


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("review","synthetic","verify"))
    a.add_argument("--run-id",default="v01")
    a.add_argument("--date",choices=base.raw.DAYS,default=base.raw.DAYS[0])
    o=a.parse_args()
    root=OUT/o.run_id
    if o.stage=="review":
        summarize(root,o.date)
        tracking(root,o.date)
        start=perf_counter()
        plots(root,o.date)
        (root/o.date/"figures/runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start)))
        animate(root,o.date)
    elif o.stage=="synthetic":
        synthetic(root)
    else:
        verify(root)


if __name__=="__main__":
    main()
