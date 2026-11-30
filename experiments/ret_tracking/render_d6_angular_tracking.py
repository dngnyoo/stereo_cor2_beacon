"""Main-compatible native-pixel RD review and angular/height time diagnostics."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize, to_rgb

from experiments.ret_tracking.render_d2i_visualization_v2 import (
    Inputs, VMIN_RD, VMAX_RD, prepare_rd, get_rd_cmap, track_color, GIF_DURATION_MS)
from experiments.ret_tracking.run_d6_angular_gaussian_tracking import DAYS,METHODS,OUT,D2I
from experiments.ret_tracking.run_d5_angular_profile_fitting import PA,components

KEYS={"20101212":(33,36,42),"20240503":(17,103,137),"20240510":(132,134,137)}


def color(tid):
    return tuple(round(v*255) for v in to_rgb(track_color(int(tid))))


def edges(mask):
    return mask&~binary_erosion(mask)


def canvas(data,frame,grids,rows):
    rgb=get_rd_cmap()(Normalize(VMIN_RD,VMAX_RD)(prepare_rd(frame["rd"],frame["val"])),bytes=True)[...,:3]
    sheet=Image.new("RGB",(768,552),(25,25,25))
    header=ImageDraw.Draw(sheet)
    header.text((5,4),f"Pair {frame['pair_idx']}   {frame['timestamp']:%Y-%m-%d %H:%M:%S UTC}   {frame['observation_status']}",fill="white")
    names=["Canonical RD","Detected patches","B2 H2","D6-A Max | O1 FWHM","D6-B Sum | O1 FWHM","D6-B angular sectors / observed fronts"]
    for j,name in enumerate(names):
        a=rgb.copy()
        if j==1:
            for y,x in np.argwhere(grids[0]):
                a[4*y:4*y+4,[4*x,4*x+3]]=[255,0,255]
                a[[4*y,4*y+3],4*x:4*x+4]=[255,0,255]
        if 2<=j<=4:
            own=grids[j-1]
            for tid in np.unique(own[own>0]):
                a[edges(np.repeat(np.repeat(own==tid,4,axis=0),4,axis=1))]=color(tid)
        im=Image.fromarray(a[::-1].copy())
        draw=ImageDraw.Draw(im)
        if 2<=j<=4:
            for tid in np.unique(own[own>0]):
                y,x=np.argwhere(own==tid).mean(axis=0)
                draw.text((4*x,255-4*y),f"T{tid}",fill=color(tid),stroke_width=1,stroke_fill="black")
        if j==5:
            sx,sy=data.geometry.sx,data.geometry.sy
            for row in rows.itertuples():
                c=color(row.track_id)
                for theta in (row.center,row.center-row.fwhm/2,row.center+row.fwhm/2):
                    angle=np.deg2rad(theta)
                    draw.line((sx,255-sy,sx-115*np.sin(angle),255-sy-115*np.cos(angle)),fill=c)
                y,x=np.argwhere(grids[-1]==row.track_id).T if (grids[-1]==row.track_id).any() else ([],[])
                if len(y):
                    loc=np.argmax((4*x+1.5-sx)**2+(4*y+1.5-sy)**2)
                    px,py=4*x[loc]+1.5,255-(4*y[loc]+1.5)
                    draw.ellipse((px-3,py-3,px+3,py+3),fill=c)
                    draw.text((px,py),f"T{row.track_id}",fill=c,stroke_width=1,stroke_fill="black")
        left,top=j%3*256,18+j//3*267
        header.text((left+3,top),name,fill="white")
        sheet.paste(im,(left,top+11))
    return sheet


def export(paths,dest,label):
    with ZipFile(dest/f"{label}.zip","w",ZIP_DEFLATED) as z:
        for path in paths:
            z.write(path,path.name)
    ims=[]
    for i in range(0,len(paths),24):
        group=paths[i:i+24]
        sheet=Image.new("RGB",(1000,190*((len(group)+3)//4)), "white")
        draw=ImageDraw.Draw(sheet)
        for j,p in enumerate(group):
            with Image.open(p) as frame:
                thumb=frame.copy()
                thumb.thumbnail((250,170))
                sheet.paste(thumb,(j%4*250,j//4*190))
            draw.text((j%4*250+4,j//4*190+173),p.stem,fill="black")
        sheet.save(dest/f"{label}_contact_{i//24+1:02}.png")
    for p in paths:
        with Image.open(p) as im:
            ims.append(im.quantize(colors=160))
    ims[0].save(dest/f"{label}.gif",save_all=True,append_images=ims[1:],duration=GIF_DURATION_MS,loop=0,optimize=False)


def temporal(dest,profiles,history):
    fig,axes=plt.subplots(2,1,figsize=(13,8),sharex=True,layout="constrained")
    for j,(m,ax) in enumerate(zip(METHODS,axes)):
        ax.pcolormesh(np.arange(len(profiles)),PA,profiles[:,j].T,shading="nearest",cmap="gray_r")
        for tid,g in history[history.method.eq(m)].groupby("track_id"):
            c=track_color(int(tid))
            for observed,grp in g.groupby("observed"):
                ax.scatter(grp.frame,grp.center,s=7,color=c,marker="." if observed else "x")
                for sign in (-1,1):
                    ax.scatter(grp.frame,(grp.center+sign*grp.fwhm/2)%360,s=2,color=c,alpha=.5)
            ax.annotate(f"+{tid}",(g.frame.iloc[0],g.center.iloc[0]),fontsize=6,color=c)
            if g.state.iloc[-1]=="TERMINATED":
                ax.annotate(f"-{tid}",(g.frame.iloc[-1],g.center.iloc[-1]),fontsize=6,color=c)
        ax.set(title=f"{m} | observed dot, predicted x, + birth / - termination",ylabel="PA (deg)",ylim=(0,360))
    axes[-1].set_xlabel("Archive observation order (including warm-up)")
    fig.savefig(dest/"temporal_angular_tracks.png",dpi=125)
    plt.close(fig)


def evidence(dest,data,i,p,valid,radius,profiles,candidates):
    fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True,layout="constrained")
    axes[0].pcolormesh(PA,radius,np.where(valid,p,np.nan).T,shading="nearest",cmap="inferno")
    axes[0].set_ylabel("Radius (px)")
    for j,(m,ax) in enumerate(zip(METHODS,axes[1:])):
        ax.plot(PA,profiles[j],color="black",label="Observed")
        for t in candidates[candidates.method.eq(m)].itertuples():
            c=track_color(t.track_id)
            ax.plot(PA,components(PA,[[t.amplitude,t.center,t.sigma]])[0],color=c,label=f"T{t.track_id}")
            for x,style in ((t.center,"-"),((t.center-t.fwhm/2)%360,":"),((t.center+t.fwhm/2)%360,":")):
                ax.axvline(x,color=c,ls=style,lw=.65)
        ax.legend(ncol=8,fontsize=7)
        ax.set_ylabel(f"{m} evidence")
    fig.suptitle(data.header(i))
    axes[-1].set_xlabel("PA (deg)")
    fig.savefig(dest/f"Pair{data.frame(i)['pair_idx']:03}_angular_evidence.png",dpi=110)
    plt.close(fig)


def radial(dest,rows,leads):
    fig,axs=plt.subplots(3,1,figsize=(12,8),sharex=True,layout="constrained")
    q=rows[rows.rule.isin(["baseline","O1_fwhm"])]
    for (m,tid),g in q.groupby(["method","track_id"]):
        c=track_color(int(tid))
        d=leads[(leads.method==m)&(leads.track_id==tid)&leads.rule.isin(["baseline","O1_fwhm"])]
        d=d[d.pair.isin(g.pair)]
        label=f"{m} T{tid}"
        axs[0].plot(g.pair,g.outer_retained,".-",label=label,color=c)
        axs[1].plot(g.pair,g.trailing_retained,".-",color=c)
        axs[2].plot(d.pair,d.leading_rsun,".-",color=c)
    axs[0].legend(ncol=4,fontsize=7)
    for ax,label in zip(axs,["Outer overlapping patches","Trailing overlapping patches","Owned leading radius (Rsun)"]):
        ax.set_ylabel(label)
    axs[-1].set_xlabel("Pair")
    fig.savefig(dest/"Pair33-44_height_and_coverage.png",dpi=125)
    plt.close(fig)


def render(day,root):
    data=Inputs(day)
    directory=root/day
    dest=directory/"visualizations"
    png_dir=dest/"frames"
    png_dir.mkdir(parents=True,exist_ok=False)
    grids=[np.load(directory/f"{m}_O1_fwhm_owners.npy",mmap_mode="r") for m in METHODS]
    candidates=pd.read_csv(directory/"angular_candidate_parameters.csv")
    profile=np.load(directory/"angular_profiles.npy")
    with np.load(D2I/"arrays"/f"{day}_diagnostic_evidence.npz") as z:
        polar=z["maps"][:,0]
        valid=z["valid"]
        radius=z["radius"]
    paths,case=[],[]
    for i in range(len(data.times)):
        frame=data.frame(i)
        pid=frame["pair_idx"]
        table=candidates[candidates.frame.eq(i)]
        if pid in KEYS[day] or (day=="20101212" and 33<=pid<=44):
            evidence(dest,data,i,polar[i],valid[i],radius,profile[i],table)
        output=canvas(data,frame,[data.states[i]==1,data.owners[1][i],grids[0][i],grids[1][i]],table[table.method.eq("D6-B")])
        ImageDraw.Draw(output).text((530,4),data.subset(i),fill="white")
        path=png_dir/f"{i:03}_Pair{pid:03}_{frame['timestamp']:%Y%m%dT%H%M%S}Z.png"
        output.save(path)
        paths.append(path)
        if day=="20101212" and 33<=pid<=44:
            case.append(path)
    if case:
        export(case,dest,"Pairs33-44")
        radial(dest,pd.read_csv(directory/"reference_fragmentation_diagnostics.csv"),
              pd.read_csv(directory/"leading_front_measurements.csv"))
    export(paths,dest,"all_frames")
    temporal(dest,profile,pd.read_csv(directory/"angular_tracking_history.csv"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",required=True)
    p.add_argument("--day",choices=DAYS,required=True)
    args=p.parse_args()
    render(args.day,OUT/args.run_id)
