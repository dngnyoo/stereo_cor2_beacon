"""Verify numerical bundles, export diagnostics and audit exact embedding retention."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.run_d20_overlap import OUT, raw, d19, PAIRS


def verify(root):
    paths=[]
    references=[]
    source_hashes={}
    display_input_hashes={}
    for cfg_path in sorted(root.rglob("configuration.json")):
        folder=cfg_path.parent
        settings=json.loads(cfg_path.read_text())
        for src,digest in settings["sha256"].items():
            assert raw.sha(Path(src))==digest,src
        day=settings["day"]
        z,valid,_,_,_,_,_=d19.source(day)
        data=d19.d18.Inputs(day)
        wcs=data.pre/"target_wcs_header.txt"
        display_input_hashes[str(wcs)]=raw.sha(wcs)
        for path in sorted(folder.rglob("objective.csv")):
            case=path.parent
            segment,kind,lam=case.relative_to(folder).parts
            a=pd.read_csv(path)
            assert a.k.tolist()==list(range(9))
            assert np.all(np.diff(a.j)<=1e-13)
            np.testing.assert_allclose(a.r+float(lam)*a.p,a.j,rtol=1e-12,atol=1e-13)
            pars=[np.array(json.loads(row)) for row in pd.read_csv(case/"parameters.csv").params]
            fallback=[]
            for k in range(1,len(pars)):
                unchanged=np.array_equal(pars[k][:-1],pars[k-1].reshape(-1,pars[k].shape[1]))
                fallback.append(bool(unchanged and pars[k][-1,2]==0))
            with np.load(case/"fit.npz") as f:
                w,r,own=(f[key] for key in ("weights","residual_fraction","patch_owners"))
                assert (w>=0).all() and (r>=0).all()
                np.testing.assert_allclose(w.sum(1)+r,1,rtol=0,atol=1e-12)
                ids=np.searchsorted(z["pair_index"],f["pair"])
                assert not own[0].any() and not np.any((own>0)&~(data.states[ids]==1)[None])
                assert np.array_equal(f["utc_ns"],z["timestamp_ns"][ids])
                if day=="20101212" and 36 in f["pair"]:
                    frame=np.flatnonzero(f["pair"]==36)[0]
                    r0=pd.read_csv(case/"reference.csv").query("pair==36")
                    for k,block in r0.groupby("k"):
                        refs={row.reference:{int(key):count for key,count in json.loads(row.owners).items()}
                              for row in block.itertuples()}
                        main=max([key for key in refs["outer"] if key>0],
                            key=lambda key:(refs["outer"][key],-key),default=0)
                        references.append(dict(folder=str(folder.relative_to(root)),penalty=kind,lam=lam,k=k,
                            main_id=main,outer=refs["outer"].get(main,0) if main else 0,
                            trailing=refs["trailing"].get(main,0) if main else 0,
                            lower_absorbed=refs["lower"].get(main,0) if main else 0,
                            lower_positive_owners=sum(x>0 for x in refs["lower"]),
                            unassigned=int((data.states[ids[frame]]==1).sum()-(own[k,frame]>0).sum()),
                            isolated_owned=sum(n for key,n in refs["isolated"].items() if key>0)))
            for k,row in enumerate(a.itertuples()):
                exact_fallback=fallback[k-1] if k else False
                paths.append(dict(folder=str(folder.relative_to(root)),segment=segment,penalty=kind,lam=lam,k=k,
                    active=row.active,solver_success=bool(row.converged) and not exact_fallback,
                    exact_embedding_retained=exact_fallback,d19_r=row.d19_r,r=row.r,p=row.p,j=row.j))
    from matplotlib import pyplot as plt
    synthetic=pd.read_csv(root/"synthetic/control_sweep.csv")
    synth=synthetic[(synthetic.k==2)&synthetic.case.str.startswith("separation_")]
    g,axs=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for j,kind in enumerate(("min","cos")):
        for lam,a in synth[synth.penalty==kind].groupby("lam"):
            a=a.sort_values("truth_cosine")
            for ax,key,title in zip(axs[j],("active","capture","cross"),
                ("Active slots","Secondary evidence owned","Primary crossover")):
                ax.plot(a.truth_cosine,a[key],"o-",label=f"λ={lam:g}")
                ax.set(xlabel="True shape cosine",title=f"{kind} | {title}")
        axs[j,0].legend()
    g.savefig(root/"synthetic"/"overlap_separation.png",dpi=135)
    plt.close(g)
    frames=0
    exports=[]
    for p in sorted(root.rglob("tracking.gif")):
        with Image.open(p) as im, ZipFile(p.with_suffix(".zip")) as zf:
            files={f.name for f in (p.parent/"frames").glob("*.png")}
            assert im.n_frames==len(files)
            assert zf.testzip() is None and set(zf.namelist())==files
            frames+=im.n_frames
            exports.append(dict(path=str(p.relative_to(root)),frames=im.n_frames))
    assert len(exports)==6 and frames==678
    pd.DataFrame(exports).to_csv(root/"verified_exports.csv",index=False)
    pd.DataFrame(paths).to_csv(root/"verification_summary.csv",index=False)
    pd.DataFrame(references).to_csv(root/"Pair036_summary.csv",index=False)
    for fn in (Path(__file__),Path(__file__).with_name("d20_overlap_figures.py"),
               Path(__file__).parents[2]/"tests/test_ret_pa_time_overlap.py"):
        source_hashes[str(fn)]=raw.sha(fn)
    for key in ("visualization.py","tracking_comparison.py"):
        path=Path("/home/aababc/stereo_cor2_clean/cme_pipeline") / ("stages/segmentation" if key=="visualization.py" else "") / key
        display_input_hashes[str(path)]=raw.sha(path)
    (root/"display_input_hashes.json").write_text(json.dumps(display_input_hashes,indent=2)+"\n")
    (root/"verification_source_hashes.json").write_text(json.dumps(source_hashes,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",default="v01")
    args=parser.parse_args()
    verify(OUT/args.run_id)
