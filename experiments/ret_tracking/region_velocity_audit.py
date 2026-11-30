"""D13 Pair 036 replay and ownership visualization."""
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from experiments.ret_tracking import run_d9_spatiotemporal_ridges as d9
from experiments.ret_tracking.region_connectivity import extend_extent, scatter
from experiments.ret_tracking.region_fuzzy_policy import D12, PRIMARY, archived_graph, baseline, labels_at, load, seeded, stats, write
from experiments.ret_tracking.region_figures import polar, save
from experiments.ret_tracking.render_d2i_visualization_v2 import base, detection
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy

OUT=d9.OUT.parent/"ret_d15_velocity_aware_association"
D13=d9.OUT.parent/"ret_d13_fuzzy_connectedness"/"v02"
D14=d9.OUT.parent/"ret_d14_direct_fuzzy_evidence"/"v02"
LEVELS=(0.,.2,.3,.5,.6,.7,.8,.9)


def colors(ids):
    # The golden-angle map is deterministic per actual ID, independent of reference overlaps.
    hues=(np.asarray(ids,dtype=float)*.61803398875)%1
    from matplotlib.colors import hsv_to_rgb
    return hsv_to_rgb(np.column_stack((hues,np.full_like(hues,.82),np.full_like(hues,.93))))


def rd(ax,data,i,title,y=None, annotate=False, focus=False):
    base(ax,data.frame(i))
    detection(ax,data.states[i],data.meta,guides=False)
    if y is not None:
        pa,b=np.nonzero(y)
        x,z=pa_r_to_xy(pa,data.radius[b],data.geometry.sx,data.geometry.sy)
        ax.scatter(x,z,c=colors(y[pa,b]),s=5,alpha=.7)
        if annotate:
            for k in np.unique(y[y>0]):
                hit=y[pa,b]==k
                if hit.sum()>=2:
                    ax.text(np.median(x[hit]),np.median(z[hit]),str(k),color="black",fontsize=7,
                            bbox=dict(facecolor="white",alpha=.65,pad=.4,edgecolor="none"))
    if focus:
        ax.set(xlim=(40,143),ylim=(61,180))
    ax.set_title(title)


def polar_ids(ax,p,r,vmax,title,y=None,annotate=False,focus=False):
    polar(ax,p,r,vmax,title)
    if y is not None:
        a,b=np.nonzero(y)
        ax.scatter(a,r[b],c=colors(y[a,b]),s=7)
        if annotate:
            for k in np.unique(y[y>0]):
                hit=y[a,b]==k
                if hit.sum()>=2:
                    ax.text(np.median(a[hit]),np.median(r[b[hit]]),str(k),color="white",fontsize=7)
    if focus:
        ax.set(xlim=(20,156),ylim=(22,101))


def basin_status(core,ambiguity,basin,broader):
    conflicts=np.zeros_like(basin,bool)
    unresolved=np.zeros_like(basin,bool)
    for pa in np.flatnonzero(basin.any(axis=1)):
        bins=np.flatnonzero(basin[pa])
        for run in np.split(bins,np.flatnonzero(np.diff(bins)>1)+1):
            ids=np.unique(core[pa,run])
            if (ids>0).sum()>1:
                conflicts[pa,run]=broader[pa,run]==0
            if ambiguity[pa,run].any():
                unresolved[pa,run]=broader[pa,run]==0
    return conflicts,unresolved


def run_audit(root):
    start=perf_counter()
    folder=root/"audit"
    folder.mkdir()
    day="20101212"
    z,m,current,audit,paths=load(day)
    p,v,r,pairs=[z[k] for k in ("evidence","spatial_valid","radius_px","pair_index")]
    i=int(np.flatnonzero(pairs==36)[0])
    mu=np.where(v[i],p[i],np.nan)
    peak=p[v].max()
    data=d9.Inputs(day)
    data.radius=r
    gp,maps,extra,local,radial,cos=archived_graph(day,z,m[0,1],audit,paths,"retrospective")
    write(folder,"baseline_equivalence",baseline(day,z,gp,local,radial,m[0,4]))
    weights=maps[PRIMARY]
    with np.load(D13/day/"edge_affinities.npz") as q, np.load(D13/day/"maximum_spanning_forests.npz") as f:
        np.testing.assert_array_equal(q["coordinates"],gp.coords)
        np.testing.assert_array_equal(q[PRIMARY],weights)
        forest=f[PRIMARY]
    seed_dir=folder/"replay_seeds"
    seed_dir.mkdir()
    fields,membership=seeded(gp,forest,weights,p,m[0,4],seed_dir)
    seeds=pd.read_csv(seed_dir/"seed_extraction.csv")
    hierarchy={}
    rows=[]
    patch_rows=[]
    sy,sx=d9.polar_patch_addresses(r,data.geometry.sx,data.geometry.sy)
    patch_id=64*sy+sx
    b2=data.owners[1][i,sy,sx]
    fit=m[0,1,i]
    basin=m[0,4,i]
    actual=pd.read_csv(D13/day/f"merge_levels_{PRIMARY}.csv").level.iloc[:3].tolist()
    with np.load(D13/day/"membership.npz") as previous:
        for level in (*LEVELS,*actual):
            ids=labels_at(gp,forest,weights,level)
            if level in (0.,.2,.5,.8):
                np.testing.assert_array_equal(ids,previous[f"hierarchy_{level:g}"])
            full=scatter(gp,ids)
            broader,_=extend_extent(full,m[0,4])
            hierarchy[level]=(full,broader)
            for k in np.unique(full[i][fit]):
                at=full[i]==k
                for setting in fields:
                    seed_config=seeds[(seeds.setting==setting)&seeds.selected]
                    seed_level=float(setting.split("_")[0][1:])
                    seed_ids=labels_at(gp,forest,weights,seed_level)
                    seed_in=np.unique(seed_ids[ids==k])
                    count=int(seed_config.component.isin(seed_in).sum())
                    rows.append(dict(level=level,component=k,global_voxels=int((ids==k).sum()),pair=36,
                        pair_voxels=int(at.sum()),seed_setting=setting,seeds_in_component=count,
                        core_mass=p[i][at].sum(dtype=float),hybrid_mass=p[i][broader[i]==k].sum(dtype=float)))
            for typ,y in (("core",full),("hybrid",broader)):
                coverage(patch_rows,p[i],b2,patch_id,y[i],f"level_{level:g}_{typ}")
        details=[]
        baseline_labels=hierarchy[.5][0][i]
        for setting,(core,broad,top,second,winner,tie,amb,weight) in fields.items():
            loc=tuple(gp.coords.T)
            for suffix,x in (("top",top),("second",second),("winner",winner),("tie",tie),("ambiguous",amb),("owner",core[loc])):
                old="candidate" if suffix=="winner" else suffix
                np.testing.assert_array_equal(x,previous[f"{setting}_{old}"])
            ids=np.flatnonzero(broad.ravel()>0)
            for suffix,x in (("basin_flat",ids),("basin_owner",broad.ravel()[ids]),
                             ("basin_membership",weight.ravel()[ids])):
                np.testing.assert_array_equal(x,previous[f"{setting}_{suffix}"])
            core_amb=scatter(gp,amb)[i]
            ties=scatter(gp,tie)[i]
            a,b=basin_status(core[i],core_amb,basin,broad[i])
            top_grid=scatter(gp,top)[i]
            second_grid=scatter(gp,second)[i]
            ambiguity=dict(setting=setting,pair=36,core_voxels=int(fit.sum()),tied=int(ties.sum()),
                ambiguous=int(core_amb.sum()),unassigned=int((fit&(core[i]==0)).sum()),
                exact_tie_fraction=ties.sum()/fit.sum(),conflicting_basin_additions=int((a&~fit).sum()),
                ambiguous_core_basin_additions=int((b&~fit).sum()),
                all_withheld_basin=int((basin&~fit&(broad[i]==0)).sum()),
                core_mass=p[i][core[i]>0].sum(dtype=float),hybrid_mass=p[i][broad[i]>0].sum(dtype=float),
                median_top=np.median(top_grid[fit]),median_second=np.median(second_grid[fit]))
            details.append(ambiguity)
            for typ,y in (("core",core),("hybrid",broad)):
                coverage(patch_rows,p[i],b2,patch_id,y[i],f"{setting}_{typ}")
            np.savez_compressed(folder/f"Pair036_{setting}.npz",core=core[i],hybrid=broad[i],top=top_grid,second=second_grid,
                                margin=top_grid-second_grid,ties=ties,ambiguous=core_amb,
                                conflicts=a&~fit,withheld=b&~fit,unassigned=fit&(core[i]==0),component=baseline_labels)
    write(folder,"Pair036_hierarchy",rows)
    write(folder,"Pair036_seed_audit",details)
    write(folder,"Pair036_reference_coverage",patch_rows)
    fig,axes=plt.subplots(3,4,figsize=(15,11),layout="constrained")
    axes=axes.ravel()
    rd(axes[0],data,i,"Original RD and P04")
    for ax,(level,(x,_)) in zip(axes[1:],hierarchy.items()):
        rd(ax,data,i,f"Affinity level {level:.4g}",x[i],True)
    fig.suptitle(data.header(i)+" | Actual seed-independent component colors")
    save(fig,folder/"Pair036_hierarchy_comparison.png")
    for level in actual:
        assert level in hierarchy
    fig,axes=plt.subplots(3,7,figsize=(20,10),layout="constrained")
    for row,(setting,field) in zip(axes,fields.items()):
        core,broad,top,second,winner,tie,amb,weight=field
        with np.load(folder/f"Pair036_{setting}.npz") as a:
            item={k:a[k] for k in a.files}
        slevel=float(setting.split("_")[0][1:])
        seedlabels=labels_at(gp,forest,weights,slevel)
        selected=seeds[(seeds.setting==setting)&seeds.selected]
        seed_id=np.zeros(len(seedlabels),int)
        for item_seed in selected.itertuples():
            seed_id[seedlabels==item_seed.component]=item_seed.seed
        seed_map=scatter(gp,seed_id)[i]
        polar_ids(row[0],mu,r,peak,setting,seed_map,True,True)
        for ax,key,title in zip(row[1:],
               ("top","second","margin","ties","ambiguous","withheld"),
               ("Winning","Runner-up","Margin","Exact ties","Ambiguous","Basin withheld")):
            val=item[key]
            if key=="withheld":
                val=val.astype(float)+2*item["conflicts"]
                out=np.where(basin,val,np.nan)
            else:
                out=np.where(fit,val,np.nan)
            polar_ids(ax,out,r,3 if key=="withheld" else 1,title,focus=True)
    save(fig,folder/"Pair036_seed_ambiguity.png")
    for focus in (False,True):
        fig,axes=plt.subplots(2,4,figsize=(16,8),layout="constrained")
        ax=axes.ravel()
        rd(ax[0],data,i,"Original RD and P04",focus=focus)
        polar_ids(ax[1],mu,r,peak,"Absolute RET",focus=focus)
        x,y=hierarchy[.5]
        polar_ids(ax[2],mu,r,peak,"V0 core IDs at 0.5",x[i],True,focus)
        rd(ax[3],data,i,"V0 hybrid extent",y[i],True,focus)
        with np.load(folder/"Pair036_s0.8_n12.npz") as a:
            polar_ids(ax[4],np.where(fit,a["top"],np.nan),r,1,"V1 top membership (before abstention)",focus=focus)
            rd(ax[5],data,i,"V1 assigned hybrid extent",a["hybrid"],True,focus)
            polar_ids(ax[6],np.where(fit,a["ambiguous"],np.nan),r,1,"Ambiguous core (after comparison)",focus=focus)
        seedlabels=labels_at(gp,forest,weights,.8)
        chosen=seeds[(seeds.setting=="s0.8_n12")&seeds.selected]
        seed_id=np.zeros(len(seedlabels),int)
        for item in chosen.itertuples():
            seed_id[seedlabels==item.component]=item.seed
        polar_ids(ax[7],mu,r,peak,"Seed components",scatter(gp,seed_id)[i],True,focus)
        fig.suptitle(data.header(i))
        save(fig,folder/("Pair036_method_comparison_focus.png" if focus else "Pair036_method_comparison.png"))
    stats(folder,start)


def coverage(rows,p,owner,patch_id,y,method):
    for label,ids in (("outer",(7,8)),("trailing",(9,)),("T10",(10,))):
        ref=np.isin(owner,ids)&(p>0)
        keep=ref&(y>0)
        dominant=np.bincount(y[ref],weights=p[ref])
        val=1+int(dominant[1:].argmax()) if len(dominant)>1 else 0
        rows.append(dict(method=method,pair=36,reference=label,mass=p[ref].sum(dtype=float),
            kept_mass=p[keep].sum(dtype=float),patches=len(np.unique(patch_id[ref])),
            kept_patches=len(np.unique(patch_id[keep])),dominant=val))
