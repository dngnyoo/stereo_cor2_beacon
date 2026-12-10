"""Visualize saved global scores and aligned angular geometry; no new matching."""
import itertools
import numpy as np
import pandas as pd
from cme_pipeline.stages.validation.standard_time_pa_validation import NAMES,gottingen_display
from cme_pipeline.diagnostics.external_validation_visualization import gif,choose,load_geometry
from cme_pipeline.stages.validation.inter_catalog_global_frames import cactus_anchor_rows
from cme_pipeline.stages.validation.inter_catalog_spatial_agreement import seeds_frames

def render_global(config,seg_root,observations,raw,paths,global_result,profile_result,time_result,destination,mode, *, period_geometry=None, period_tables=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    destination.mkdir(parents=True,exist_ok=False)
    outputs={}
    def save(fig,name):
        p=destination/(name+".png");fig.tight_layout();fig.savefig(p,dpi=110);plt.close(fig);outputs[name]=p;return p
    if time_result is not None:
        table=time_result[0]
        fig,ax=plt.subplots(figsize=(10,5))
        data=table[table.pa_policy.isin(["single_pa","strict_single_pa"])]
        labels=[f"{r.catalog_a} / {r.catalog_b}" for r in data.itertuples()]
        values=pd.to_numeric(data.get("agreement_dice",pd.Series(np.nan,index=data.index)),errors="coerce")
        ax.barh(labels,values.fillna(0))
        for i,val in enumerate(values):
            if pd.isna(val):ax.text(.02,i,"N/A",va="center")
        ax.set(xlim=(0,1),xlabel="Event agreement Dice (strict PA)",title="Time/PA agreement; not spatial IoU")
        save(fig,"time_pa_agreement")
    if global_result is None:return outputs
    table,report=global_result
    if table.empty:return outputs
    for col,title in (("angular_iou","Angular IoU"),("region_iou","Sector area IoU")):
        fig,ax=plt.subplots(figsize=(11,4))
        if col in table:
            for (l,r),g in table.groupby(["catalog_a","catalog_b"]):
                if g[col].notna().any():
                    ax.plot(g.pair_index,g[col],marker=".",label=f"{l} / {r}")
        ax.set(xlabel="RD pair",ylabel=title,ylim=(0,1),title=title+" | missing scores omitted")
        if ax.lines:ax.legend(fontsize=8,ncol=2)
        save(fig,"global_"+col)
    if profile_result is not None and not profile_result[0].empty:
        fig,ax=plt.subplots(figsize=(11,4))
        x=profile_result[0]
        if "profile_region_iou" in x:
            for step,g in x.groupby("bin_deg"):
                ax.plot(g.pair_index,g.profile_region_iou,marker=".",label=f"{step} deg")
        ax.set(xlabel="RD pair",ylabel="Profile region IoU",ylim=(0,1),title="Ours / MVCC profile bin sensitivity")
        if ax.lines:ax.legend()
        save(fig,"global_profile_iou")
    manifest,rd,valid,center,_,_=load_geometry(seg_root,observations)
    yy,xx=np.indices(rd.shape[1:])
    pa=np.degrees(np.arctan2(center[0]-xx,yy-center[1]))%360
    if period_geometry is None:
        radii = dict.fromkeys(manifest.pair_index, float(config.data["catalog"]["rsun_px"]))
    else:
        if period_geometry.pair_index.duplicated().any() or set(period_geometry.pair_index) != set(manifest.pair_index):
            raise ValueError("Visualization geometry pair identity mismatch")
        radii = period_geometry.set_index("pair_index").rsun_px.to_dict()
    if not np.isfinite(list(radii.values())).all() or any(r <= 0 for r in radii.values()):
        raise ValueError("Invalid visualization solar radius")
    rad_px=np.hypot(xx-center[0],yy-center[1])
    settings=report["settings"]
    own=raw.assign(stamp=pd.to_datetime(raw.timestamp,utc=True))
    anchors=sorted(pd.to_datetime(table.anchor_stamp,utc=True).unique())
    got=gottingen_display(time_result[4].get("Gottingen",[]),anchors,time_result[3]["settings"]["gottingen_display_tolerance_sec"]) if time_result else {}
    refs={}
    if period_tables is not None:
        refs = {n: t for n, t in period_tables.items() if n in ("SEEDS", "MVCC")}
    elif "SEEDS" in paths:refs["SEEDS"]=seeds_frames(paths["SEEDS"]["seeds_frames_csv"])
    if "MVCC" in paths:
        x=pd.read_csv(paths["MVCC"]["mvcc_frames_csv"])
        refs["MVCC"]=x.assign(stamp=pd.to_datetime(x.timestamp_utc,utc=True),cpa=x.cpa_deg,width=x.angular_width_deg)
    if period_tables is not None:
        ca=cactus_anchor_rows(period_tables["CACTus"],anchors,settings["frame_tolerance_sec"]) if "CACTus" in period_tables else {}
    else:
        ca=cactus_anchor_rows(pd.read_csv(paths["CACTus"]["cactus_events_csv"]),anchors,settings["frame_tolerance_sec"]) if "CACTus" in paths else {}
    positions=dict(zip(manifest.pair_index,range(len(manifest))))
    def mask(rows):
        z=np.zeros(pa.shape,bool)
        for c,w in rows:z|=np.abs((pa-c+180)%360-180)<=w/2
        return z
    frames=[]
    for t in choose(anchors,mode):
        g=table[pd.to_datetime(table.anchor_stamp,utc=True).eq(t)]
        pair=int(g.pair_index.iloc[0]);i=positions[pair]
        rsun=float(radii[pair]);rad=rad_px/rsun
        domain=valid[i].astype(bool)&np.isfinite(rd[i])&(rad>=settings["rmin"])&(rad<=settings["rmax"])
        a=mask(own[own.stamp.eq(t)][["cpa_deg","angular_width_deg"]].to_numpy())&domain
        fig,axes=plt.subplots(1,5,figsize=(18,4))
        for ax,name in zip(axes,NAMES):
            ax.imshow(np.ma.masked_where(~domain,rd[i]),origin="lower",cmap="gray",vmin=-600,vmax=600)
            ax.axis("off")
            if name=="Gottingen":
                near=got.get(t,[])
                for e in near:
                    for angle in e["pa_values"]:
                        q=np.deg2rad(angle);r=np.array([settings["rmin"],settings["rmax"]])*rsun
                        ax.plot(center[0]-r*np.sin(q),center[1]+r*np.cos(q),color="cyan",ls="--")
                title="Gottingen onset PA" if time_result and "Gottingen" in time_result[4] else "Gottingen unavailable"
                if near:title+="\n"+"; ".join(f"{e['start']:%H:%M:%S} (dt={abs((e['start']-t).total_seconds())/60:.1f}m)" for e in near)
                ax.set_title(title);continue
            if name=="Ours":z=a;title=name
            else:
                rows=g[(g.catalog_a=="Ours")&(g.catalog_b==name)]
                if rows.empty:ax.set_title(name+" unavailable");continue
                r=rows.iloc[0]
                if r.policy_b=="UNKNOWN":ax.set_title(name+" unknown");continue
                if name=="CACTus":q=np.asarray(ca[t]).reshape(-1,3)[:,:2]
                else:q=refs[name][refs[name].stamp.eq(pd.Timestamp(r.stamp_b))][["cpa","width"]].to_numpy() if pd.notna(r.stamp_b) else []
                z=mask(q)&domain
                value=r.get("angular_iou",np.nan)
                title=f"{name} | {value:.3f}" if pd.notna(value) else name+" | N/A"
                if name=="CACTus":title+="\nliftoff proxy"
            rgba=np.zeros((*a.shape,4))
            rgba[a&~z]=[0,1,.4,.5];rgba[z&~a]=[1,.2,.6,.5];rgba[a&z]=[1,1,0,.6]
            if name=="Ours":rgba[a]=[0,1,.4,.5]
            ax.imshow(rgba,origin="lower");ax.set_title(title)
        fig.suptitle(f"{t} UTC | angular extent only; green Ours, magenta reference, yellow overlap")
        frames.append(save(fig,f"global_angular_pair_{pair:03d}"))
    if frames and mode=="all":
        p=destination/"all_catalog_angular.gif";gif(frames,p);outputs["all_catalog_angular_gif"]=p
    return outputs
