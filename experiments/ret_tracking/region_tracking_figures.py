"""Native-resolution RD panels using the canonical north-up color transform."""
import json
import resource
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageFont
from matplotlib import pyplot as plt, colors
from matplotlib import dates as mdates

from experiments.ret_tracking import run_d9_spatiotemporal_ridges as d9
from experiments.ret_tracking.region_tracking_output import LEVELS,MODES
from experiments.ret_tracking.region_fuzzy_policy import stats
from experiments.ret_tracking.region_figures import save
from experiments.ret_tracking.render_d2i_visualization_v2 import get_rd_cmap,prepare_rd,VMIN_RD,VMAX_RD
from experiments.ret_tracking.render_d6_angular_tracking import export
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy

PANEL=(360,256)
BG=(15,18,23)
FMT=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",13)
SMALL=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",10)
RD_CMAP=get_rd_cmap()
RET_CMAP=plt.cm.inferno.copy()
RET_CMAP.set_bad("#11151a")


def rgb(ids,scope):
    ids=np.asarray(ids)
    v=(ids*.61803398875 + scope*.14359)%1
    return (colors.hsv_to_rgb(np.stack((v,np.full(v.shape,.72),np.full(v.shape,1.)),axis=-1))*255).astype(np.uint8)


def marked(a,p,scope,blend=.57):
    s=p>0
    b=a.copy()
    b[s]=(a[s]*(1-blend)+rgb(p[s],scope)*blend).astype(np.uint8)
    return b


def rd_image(data,i):
    v=prepare_rd(data.rd[i],data.valid[i])
    return RD_CMAP((v-VMIN_RD)/(VMAX_RD-VMIN_RD),bytes=True)[::-1,:,:3].copy()


def patch_overlay(image,states,owners=None,ambiguity=None,scope=0,fill=False):
    background=image
    if fill and owners is not None:
        background=marked(image,np.repeat(np.repeat(owners,4,axis=0),4,axis=1)[::-1],scope,.40)
    frame=Image.fromarray(background)
    draw=ImageDraw.Draw(frame)
    for y,x in zip(*np.nonzero(states)):
        k=owners[y,x] if owners is not None else 0
        if k:
            col=tuple(rgb(k,scope).tolist())
        elif ambiguity is not None and ambiguity[y,x]:
            col=(255,226,25)
        else:
            col=(242,0,218) if owners is None else (157,159,166)
        draw.rectangle((int(x*4),int(252-y*4),int(x*4+3),int(255-y*4)),outline=col)
    return frame


def annotation(image,rows,geom,scope):
    out=image.copy()
    draw=ImageDraw.Draw(out)
    cx,cy=geom.sx,255-geom.sy
    for row in rows:
        col=tuple(rgb(row.track,scope).tolist())
        rad=row.max_radius_px
        for pa in (row.left_pa,row.right_pa,row.cpa):
            if not np.isfinite(pa):
                continue
            x,y=pa_r_to_xy(pa,rad,geom.sx,geom.sy)
            for j in np.arange(.26,.96,.12):
                k=min(j+.055,1)
                draw.line((cx+(x-cx)*j,cy+(255-y-cy)*j,cx+(x-cx)*k,cy+(255-y-cy)*k),fill=col)
        x,y=pa_r_to_xy(row.front_pa,rad,geom.sx,geom.sy)
        x,y=float(x),float(255-y)
        draw.line((x-3,y,x+3,y),fill=col,width=2)
        draw.line((x,y-3,x,y+3),fill=col,width=2)
        label=f"T{row.track} {row.front_radius_rsun:.1f} Rs"
        draw.text((min(198,x+3),max(0,y-11)),label,font=SMALL,fill=col,stroke_width=1,stroke_fill="black")
    return out


def polar_frame(p,valid,scale,ids=None,conflict=None,scope=0):
    image=RET_CMAP(np.where(valid,p/scale,np.nan),bytes=True)[...,:3]
    if ids is not None:
        image=marked(image,ids,scope,.82)
    if conflict is not None:
        image[conflict]=(255,218,42)
    return Image.fromarray(image.transpose(1,0,2)[::-1].copy()).resize(PANEL,Image.Resampling.NEAREST)


def panel(image,title):
    tile=Image.new("RGB",(360,278),BG)
    tile.paste(image,((360-image.width)//2,22))
    ImageDraw.Draw(tile).text((5,3),title,font=FMT,fill="white")
    return tile


def canvas(tiles,title,ncol):
    nrow=(len(tiles)+ncol-1)//ncol
    im=Image.new("RGB",(ncol*360,nrow*278+28),BG)
    ImageDraw.Draw(im).text((8,5),title,font=FMT,fill="white")
    for i,tile in enumerate(tiles):
        im.paste(tile,((i%ncol)*360,(i//ncol)*278+28))
    return im


def frames_out(dest,frames):
    export(frames,dest,"tracking")


def load_context(day,root):
    data=d9.Inputs(day)
    with np.load(d9.BASE/day/"evidence_volume.npz") as x:
        z=dict(x)
    audit=pd.read_csv(root/day/"input_audit.csv")
    return data,z,audit


def frame_title(data,audit,i):
    row=audit.iloc[i]
    return data.header(i)+(" | observation gap" if row.gap else "")+(" | unavailable" if not row.observation_available else "")


def render_variant(root,day,key,timing):
    started=perf_counter()
    folder=root/day/key/timing
    dest=folder/"frames"
    dest.mkdir()
    data,z,audit=load_context(day,root)
    with np.load(folder/"ownership.npz") as inputs:
        a=dict(inputs)
    measurements=pd.read_csv(folder/"track_measurements.csv")
    scan={i:list(g.itertuples(index=False)) for i,g in measurements.groupby("frame")}
    merges=pd.read_csv(folder/"merge_events.csv").groupby("frame")
    catalog=pd.read_csv(folder/"track_catalog.csv")
    p=z["evidence"]; v=z["spatial_valid"]; peak=float(p[v].max())
    scope=list(LEVELS).index(key)+3*list(MODES).index(timing)
    images=[]
    for i,pair in enumerate(z["pair_index"]):
        rd=rd_image(data,i)
        state=a["detected_p04"][i]
        owners=a["patch_owners"][i]
        ambiguous=a["patch_ambiguity"][i]
        detected=patch_overlay(rd,state)
        assigned=patch_overlay(rd,state,owners,ambiguous,scope,True)
        annotated=annotation(assigned,scan.get(i,[]),data.geometry,scope)
        status=f"{key} {timing} | {frame_title(data,audit,i)} | births {int((catalog.first_support_pair==pair).sum())}"
        if i in merges.groups:
            rows=merges.get_group(i)
            links=", ".join(f"T{x.absorbed}→T{x.survivor}" for x in rows.itertuples())
            status+=f" | merges {links}"
        panels=[panel(Image.fromarray(rd),"Canonical RD | DN/s ±600"),
                panel(detected,"Original detected P04"),
                panel(polar_frame(p[i],v[i],peak),"Absolute RET | same date scale"),
                panel(polar_frame(p[i],v[i],peak,a["core_polar"][i],scope=scope),"D13 core | existing observed cells"),
                panel(polar_frame(p[i],v[i],peak,a["hybrid_polar"][i],a["conflict_polar"][i],scope),
                      "D13 hybrid | yellow: conflict"),
                panel(assigned,f"Tracked detected patches | {int((owners>0).sum())} assigned"),
                panel(annotated,"Dashed PA bounds/CPA | + observed front"),
                panel(Image.fromarray(marked(rd,a["hybrid_cartesian"][i,::-1],scope)),
                      "Cartesian hybrid cells | not new detections")]
        out=dest/f"Pair{pair:03d}.png"
        canvas(panels,status,4).save(out,compress_level=2)
        images.append(out)
    frames_out(folder,images)
    overview(folder,a,measurements,catalog,z,scope)
    (folder/"render_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-started,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def overview(folder,a,measurements,catalog,z,scope):
    ns=z["timestamp_ns"]
    t=mdates.date2num(ns.astype("datetime64[ns]"))
    hours=(ns-ns[0])/3.6e12
    core=a["core_polar"]
    maximum=np.argmax(z["evidence"]*(core>0),axis=2)
    ca=np.take_along_axis(core,maximum[...,None],axis=2)[...,0]
    f,pa,b=np.nonzero(core)
    fig=plt.figure(figsize=(15,10),layout="constrained")
    g=fig.add_gridspec(2,3)
    ax=fig.add_subplot(g[0,0])
    x,y=np.nonzero(ca)
    ax.scatter(t[x],y,c=rgb(ca[x,y],scope)/255,s=4)
    ax.set(title="PA–Time dominant supported cell",ylabel="PA (deg)",ylim=(0,359))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    ax=fig.add_subplot(g[0,1])
    ax.scatter(t[f],z["radius_px"][b],c=rgb(core[f,pa,b],scope)/255,s=2)
    ax.set(title="Radius–Time core",ylabel="Radius px")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    ax=fig.add_subplot(g[0,2],projection="3d")
    ax.scatter(hours[f],pa,z["radius_px"][b],c=rgb(core[f,pa,b],scope)/255,s=3)
    ax.set(title="Core 3D",xlabel="UTC elapsed h",ylabel="PA deg",zlabel="Radius px",ylim=(0,359))
    ax=fig.add_subplot(g[1,0])
    for i,track in enumerate(catalog.itertuples()):
        x=np.flatnonzero(np.isin(a["pair"],[track.first_support_pair,track.last_support_pair]))
        ax.plot(t[x],np.full(len(x),i),".-",color=rgb(track.track,scope)/255)
    ax.set(title="First–last support by catalog row",ylabel="Track catalog row")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    for j,k,title in ((1,"width_deg","Observed angular width"),(2,"front_radius_rsun","Leading observed support")):
        ax=fig.add_subplot(g[1,j])
        for track,rows in measurements.groupby("track"):
            for chunk in np.split(np.arange(len(rows)),np.flatnonzero(np.diff(rows.frame)>1)+1):
                indices=rows.frame.to_numpy()[chunk]
                ax.plot(t[indices],rows[k].to_numpy()[chunk],".-",color=rgb(track,scope)/255,lw=.75,ms=2)
        ax.set(title=title,ylabel="Degrees" if j==1 else "Solar radii")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    save(fig,folder/"whole_sequence_overview.png")


def render_comparison(root,day,kind):
    start=perf_counter()
    folder=root/day
    dest=folder/"comparisons"/kind
    frames=dest/"frames"
    frames.mkdir(parents=True)
    data,z,audit=load_context(day,root)
    if kind in MODES:
        seq=[(key,kind) for key in LEVELS]
    elif kind=="causal_retrospective":
        seq=[("D13-M",k) for k in MODES]
    else:
        seq=[("D13-M","causal")]
    a5b_info=json.loads((folder/"a5b_reference.json").read_text())
    a5b=None
    if kind=="a5b":
        if not a5b_info or not a5b_info.get("matching_inputs"):
            (dest/"unavailable.txt").write_text(str(a5b_info)+"\n")
            return
        a5b=np.load(a5b_info["source"],mmap_mode="r")
    tracks=[]
    for key,timing in seq:
        p=folder/key/timing
        with np.load(p/"ownership.npz") as n:
            a={k:n[k] for k in ("patch_owners","patch_ambiguity","detected_p04")}
        scope=list(LEVELS).index(key)+3*list(MODES).index(timing)
        info=pd.read_csv(p/"frame_summary.csv")
        history={i:list(g.itertuples(index=False)) for i,g in pd.read_csv(p/"track_measurements.csv").groupby("frame")}
        events=pd.read_csv(p/"merge_events.csv")
        catalog=pd.read_csv(p/"track_catalog.csv")
        tracks.append((key,timing,scope,a,info,history,events,catalog))
    exported=[]
    for i,pair in enumerate(z["pair_index"]):
        rd=rd_image(data,i)
        tiles=[]
        for key,timing,scope,a,info,history,events,catalog in tracks:
            img=patch_overlay(rd,a["detected_p04"][i],a["patch_owners"][i],a["patch_ambiguity"][i],scope,True)
            img=annotation(img,history.get(i,[]),data.geometry,scope)
            row=info.iloc[i]
            label=f"{key} {timing} | IDs {row.active} | P04 {row.assigned_patches}/{row.detected_patches}"
            tiles.append(panel(img,label))
            # Timeline metadata belongs to this method only.
            pen=ImageDraw.Draw(tiles[-1])
            e=events[events.frame==i]
            b=catalog[catalog.first_support_pair==pair].track.tolist()
            ended=catalog[catalog.last_support_pair==pair].track.tolist()
            note=f"new {b[:6]} | last {ended[:6]} | withheld {row.ambiguous_patches}"
            if len(e):
                note+=" | merges "+", ".join(f"{x.absorbed}→{x.survivor}" for x in e.itertuples())[:38]
            pen.text((5,267),note,font=SMALL,fill="white")
        if a5b is not None:
            tiles.append(panel(patch_overlay(rd,data.states[i]==1,a5b[i],scope=9,fill=True),"A5b E1 B0 | archived before recovery"))
        path=frames/f"Pair{pair:03d}.png"
        canvas(tiles,frame_title(data,audit,i)+" | Independent IDs per panel",len(tiles)).save(path,compress_level=2)
        exported.append(path)
    export(exported,dest,"comparison")
    stats(dest,start)
