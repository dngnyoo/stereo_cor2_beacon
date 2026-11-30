"""D21 figures and strictly target-day exports."""
import json
from pathlib import Path
from time import perf_counter
import resource
from zipfile import ZipFile

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from PIL import Image, ImageDraw

from experiments.ret_tracking import run_d21_count as d21
from experiments.ret_tracking import run_d19_loss_selection as d19
from experiments.ret_tracking import render_raw_evidence_projections as raw
from experiments.ret_tracking import region_tracking_figures as R
from experiments.ret_tracking.d20_overlap_figures import screen, panel
from experiments.ret_tracking.pa_time_model import fields


def select(root,day,c,rule,saved,obs):
    table=pd.read_csv(root/day/"archived_replay.csv").query("config==@c and rule==@rule and alpha==@d21.RENDER_ALPHA")
    indexed=table.set_index("segment")
    prediction=np.full_like(obs,np.nan,dtype=float)
    owners=np.zeros((len(obs),64,64),np.int32)
    for row in table.itertuples():
        folder=root/day/"selected"/f"segment_{row.segment:02d}"/c/f"K{row.selected_k}"
        with np.load(folder/"ownership.npz") as a:
            idx=a["frame"]
            assert np.array_equal(idx,np.flatnonzero(saved.segment==row.segment))
            prediction[idx]=a["reconstruction"]
            owners[idx]=a["patch_owners"]
    return prediction,owners,indexed


def frames_export(dest,paths,indices,data,z,saved):
    R.export(paths,dest,"tracking")
    expected=[f"Pair{z['pair_index'][i]:03d}.png" for i in indices]
    assert [p.name for p in paths]==expected
    assert np.all(saved.subset.iloc[indices]=="EVALUATION")
    assert len(indices)==sum(data.subset(i)=="EVALUATION" for i in range(len(z["pair_index"])))
    assert np.all(np.diff(z["timestamp_ns"][indices])>0)
    with Image.open(dest/"tracking.gif") as im,ZipFile(dest/"tracking.zip") as zipf:
        assert im.n_frames==len(indices) and zipf.namelist()==expected and zipf.testzip() is None
    manifest=pd.DataFrame(dict(order=np.arange(len(indices)),filename=expected,pair=z["pair_index"][indices],
                              utc=pd.to_datetime(z["timestamp_ns"][indices],utc=True),qc=z["qc"][indices]))
    manifest.to_csv(dest/"target_manifest.csv",index=False)
    (dest/"export.json").write_text(json.dumps(dict(frames=len(indices),warmup_omitted=len(z["pair_index"])-len(indices),
        first_utc=str(manifest.utc.iloc[0]),last_utc=str(manifest.utc.iloc[-1]),
        includes_unavailable_and_QC=True,background="full-history retrospective"),indent=2)+"\n")


def render(root,day):
    start=perf_counter()
    z,v,t,h,obs,paths,saved=d19.source(day)
    data=d19.d18.Inputs(day)
    inds=d21.target_indices(saved.subset)
    for c,(_,lam) in d21.CONFIG.items():
        loc=root/day/"renders"/c
        dest=loc/"frames"
        dest.mkdir(parents=True)
        a,b=[select(root,day,c,rule,saved,obs["sum"]) for rule in d21.RULES]
        scale=raw.norm(np.r_[obs["sum"].ravel(),a[0].ravel(),b[0].ravel()])
        contexts=[screen(t,z["pa_deg"],mat,scale,name) for mat,name in
                  ((a[0],"A1 full-history PA-Time reconstruction"),(b[0],"A2 full-history PA-Time reconstruction"))]
        files=[]
        for i in inds:
            pair=z["pair_index"][i]
            s=saved.segment.iloc[i]
            rd=R.rd_image(data,i)
            detect=data.states[i]==1
            panels=[R.panel(Image.fromarray(rd),"Original RD"),R.panel(R.patch_overlay(rd,detect),"Detected P04")]
            for (im,x,y),(fit,own,table),rule in zip(contexts,(a,b),d21.RULES):
                tile=im.copy()
                ImageDraw.Draw(tile).line((x[i],y[0],x[i],y[1]),fill="cyan",width=2)
                panels.append(tile)
                title=rule+" | unavailable / QC excluded" if s<0 else (
                    f"{rule} | K {table.loc[s,'selected_k']} | active {table.loc[s,'active']}")
                panels.append(d19.d18.view_patch(rd,detect,own[i],3,title))
            destpath=dest/f"Pair{pair:03d}.png"
            R.canvas(panels,data.header(i)+f" | {c} λ={lam:g}, α={d21.RENDER_ALPHA:g} | target frames only | retrospective",3).save(destpath,compress_level=2)
            files.append(destpath)
        frames_export(loc,files,inds,data,z,saved)
    (root/day/"render_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def figures(root):
    out=root/"diagnostics"
    out.mkdir()
    date="20101212"
    z,v,t,h,obs,_,saved=d19.source(date)
    focus=int(saved.loc[saved.pair==36,"segment"].iloc[0])
    ix=np.flatnonzero(saved.segment==focus)
    data=d19.d18.Inputs(date)
    g,axes=plt.subplots(1,3,figsize=(15,4.8),layout="constrained")
    replay=pd.read_csv(root/date/"archived_replay.csv")
    for ax,c in zip(axes,d21.CONFIG):
        a=pd.read_csv(d21.folder(date,focus,c)/"objective.csv")
        alpha=d21.RENDER_ALPHA
        total=a.j+alpha*a.k
        for label,values in (("Total J",total),("R",a.r),("λP",a.j-a.r),("αK",alpha*a.k)):
            ax.plot(a.k,values,"o-",label=label)
        for rule,mark in (("A1","v"),("A2","^")):
            q=replay.query("segment==@focus and config==@c and alpha==@alpha and rule==@rule").iloc[0]
            ax.scatter(q.selected_k,q.total,marker=mark,s=85,label=rule+" selected")
            ax.axvline(q.last_k,ls=":",color="black" if rule=="A1" else "tab:purple",alpha=.45)
        ax.set(title=f"{c} | α {alpha:g}",xlabel="Requested K",ylabel="Objective",xticks=range(9))
    axes[0].legend(fontsize=8)
    g.savefig(out/"automatic_count_curves.png",dpi=135)
    plt.close(g)
    total=pd.concat([pd.read_csv(root/d/"archived_replay.csv",dtype={"date":str}) for d in raw.DAYS],ignore_index=True)
    g,axes=plt.subplots(2,6,figsize=(20,10),layout="constrained",sharey=True)
    for col,(c,rule) in enumerate((c,r) for c in d21.CONFIG for r in d21.RULES):
        x=total.query("config==@c and rule==@rule").assign(label=lambda f:f.date+"/"+f.segment.astype(str))
        for row,val in enumerate(("selected_k","active")):
            a=x.pivot(index="label",columns="alpha",values=val)
            mat=axes[row,col].imshow(a,aspect="auto",vmin=0,vmax=8,cmap="viridis")
            axes[row,col].set(xticks=range(len(a.columns)),xticklabels=[f"{q:g}" for q in a.columns],
                yticks=range(len(a)),yticklabels=a.index,title=f"{c} {rule} {val}")
            axes[row,col].tick_params(axis="x",labelrotation=55,labelsize=8)
    g.colorbar(mat,ax=list(axes.flat),label="Count")
    g.savefig(out/"count_penalty_sensitivity.png",dpi=125)
    plt.close(g)
    original=obs["sum"][ix]
    for c in d21.CONFIG:
        for rule in d21.RULES:
            row=replay.query("segment==@focus and config==@c and rule==@rule and alpha==@d21.RENDER_ALPHA").iloc[0]
            loc=root/date/"selected"/f"segment_{focus:02d}"/c/f"K{row.selected_k}"
            with np.load(loc/"ownership.npz") as a:
                models=fields(a["parameters"],h[ix]-h[ix[0]],z["pa_deg"],"M1")[0]
                pred=a["reconstruction"]
                resid=original-pred
            seq=[(original,"Original"),(pred,"Sum"),(resid,"Signed residual"),(np.maximum(resid,0),"Positive residual")]
            seq.extend((m,f"Gaussian {k+1}") for k,m in enumerate(models))
            f,ax=plt.subplots(int(np.ceil(len(seq)/4)),4,figsize=(16,3.1*np.ceil(len(seq)/4)),layout="constrained",squeeze=False)
            norm=raw.norm(np.r_[pred.ravel(),original.ravel()])
            limit=np.nanmax(np.abs(resid)) or 1
            for j,(a,(mat,name)) in enumerate(zip(ax.flat,seq)):
                mesh=panel(a,t[ix],z["pa_deg"],mat,TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit) if j==2 else norm,
                           name,signed=j==2)
                f.colorbar(mesh,ax=a,label="Absolute RET")
            for a in list(ax.flat)[len(seq):]:
                a.set_visible(False)
            f.suptitle(f"{c} {rule} | α={d21.RENDER_ALPHA:g}, K={row.selected_k}, active={row.active} | retrospective")
            f.savefig(out/f"{c}_{rule}_selected_components.png",dpi=120)
            plt.close(f)
    i=int(np.flatnonzero(z["pair_index"]==36)[0])
    rd=R.rd_image(data,i)
    det=data.states[i]==1
    tiles=[R.panel(Image.fromarray(rd),"Original RD"),R.panel(R.patch_overlay(rd,det),"Detected P04")]
    base=[("D18 M1 O2",d19.D18/date/"M1/sum_O2_ownership.npz",None),
          ("D19 SSE K3",d21.d20.D19/date/"sum/M1/L0/fit_and_ownership.npz",3)]
    for c in d21.CONFIG:
        base.append((f"D20 {c} K5",d21.folder(date,focus,c)/"fit.npz",5))
    for title,path,k in base:
        with np.load(path) as a:
            owner=a["patch_owners"]
            if "frame" in a:
                j=int(np.flatnonzero(a["frame"]==i)[0])
            elif owner.shape[-3]==len(ix):
                j=int(np.flatnonzero(ix==i)[0])
            else:
                j=i
            owner=owner[j] if k is None else owner[k,j]
        tiles.append(d19.d18.view_patch(rd,det,owner,0,title))
    for c in d21.CONFIG:
        for rule in d21.RULES:
            _,owner,tab=select(root,date,c,rule,saved,obs["sum"])
            tiles.append(d19.d18.view_patch(rd,det,owner[i],3,f"D21 {c} {rule} | K {tab.loc[focus,'selected_k']}"))
    R.canvas(tiles,"Pair036 | independent IDs across methods | D21 archived replay α=.01",4).save(out/"Pair036_comparison.png")
    synthetic=pd.read_csv(root/"synthetic/count_selection.csv")
    g,axes=plt.subplots(1,3,figsize=(14,6.8),layout="constrained",sharey=True)
    for ax,c in zip(axes,d21.CONFIG):
        x=synthetic.query("config==@c and rule=='A2'").pivot(index="case",columns="alpha",values="selected_k")
        truth=synthetic.set_index("case").truth
        mat=ax.imshow(x,aspect="auto",cmap="viridis",vmin=0,vmax=8)
        ax.set(xticks=range(len(x.columns)),xticklabels=[f"{q:g}" for q in x.columns],
               yticks=range(len(x)),yticklabels=[f"{a} (true {truth.loc[a].iloc[0]})" for a in x.index],
               title=f"{c} A2 | requested K",xlabel="α")
        ax.tick_params(axis="x",labelrotation=55)
    g.colorbar(mat,ax=list(axes),label="Selected K")
    g.savefig(out/"synthetic_counts.png",dpi=135)
    plt.close(g)


def verify(root):
    exports=[]
    for day in raw.DAYS:
        loc=root/day
        saved=pd.read_csv(loc/"observations.csv")
        indices=d21.target_indices(saved.subset)
        cfg=json.loads((loc/"configuration.json").read_text())
        assert len(saved)==cfg["numeric_history_frames"] and len(indices)==cfg["target_frames"]
        for p,digest in cfg["sha256"].items():
            assert raw.sha(Path(p))==digest,p
        expected=saved.iloc[indices]
        for c in d21.CONFIG:
            dest=loc/"renders"/c
            meta=json.loads((dest/"export.json").read_text())
            listed=pd.read_csv(dest/"target_manifest.csv")
            np.testing.assert_array_equal(listed.pair,expected.pair)
            np.testing.assert_array_equal(pd.to_datetime(listed.utc,utc=True).to_numpy(),pd.to_datetime(expected.utc,utc=True).to_numpy())
            np.testing.assert_array_equal(listed.qc,expected.qc)
            with Image.open(dest/"tracking.gif") as f,ZipFile(dest/"tracking.zip") as z:
                assert f.n_frames==len(indices) and z.namelist()==listed.filename.tolist() and z.testzip() is None
            assert meta["warmup_omitted"]==len(saved)-len(indices)
            assert meta["first_utc"]==listed.utc.iloc[0] and meta["last_utc"]==listed.utc.iloc[-1]
            exports.append(dict(date=day,config=c,qc_or_unavailable=int((expected.segment<0).sum()),**meta))
    pd.DataFrame(exports).to_csv(root/"verified_exports.csv",index=False)
    files=[Path(__file__),Path(__file__).parents[2]/"tests/test_ret_pa_time_count.py"]
    (root/"diagnostic_source_hashes.json").write_text(json.dumps({str(p):raw.sha(p) for p in files},indent=2)+"\n")
