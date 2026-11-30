"""Render immutable D8 v02 evidence without constructing tracking inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, dates as mdates
from matplotlib.colors import FuncNorm, Normalize
from matplotlib.widgets import Slider
from PIL import Image

from experiments.ret_tracking.render_d2i_visualization_v2 import ROOT, DETECTION, base, detection
from experiments.ret_tracking.render_d6_angular_tracking import export
from experiments.ret_tracking.run_d8_evidence_volume import centers_edges, time_cells

RESULTS = ROOT / "experiments/ret_tracking/results"
D8 = RESULTS / "ret_d8_spatiotemporal_evidence_volume/v02"
OUT = RESULTS / "ret_raw_evidence_projections"
DAYS = ("20101212", "20240503", "20240510")
ANGLES = {"20101212": (40,70,87,96,100,110,120,135),
          "20240503": (25,110,210,250), "20240510": (12,24,41,90)}
INTERVAL = {"20101212": (33,49), "20240503": (100,124), "20240510": (120,137)}
FOCUS = (33,34,35,36,37,38,39,40,42,44,49)
CMAP = plt.cm.inferno.with_extremes(bad="#8b96a2")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def project(p, valid, axis):
    support = valid.sum(axis=axis)
    evidence = np.where(valid, p, 0)
    return (np.where(support, evidence.sum(axis=axis, dtype=np.float64), np.nan),
            np.where(support, evidence.max(axis=axis, initial=0), np.nan), support)


def load(day):
    source = D8/day/"evidence_volume.npz"
    with np.load(source) as archive:
        z = dict(archive)
    det = ROOT / DETECTION[day]
    meta = json.loads((det/"detection_metadata.json").read_text())
    pre = Path(meta["input_dir"])
    paths = [source,det/"detection_metadata.json",det/"patch_state_p04.npy",
             det/"frame_detection_summary.csv",pre/"01_rd_manifest.csv",
             pre/"north_up_RD_DNs_per_second.npy",pre/"north_up_pair_valid_masks.npy"]
    _, _, p04, qc, manifest, rd, rd_valid = paths
    dates = pd.read_csv(manifest)
    status = pd.read_csv(qc)
    np.testing.assert_array_equal(z["pair_index"], dates.pair_index)
    np.testing.assert_array_equal(z["qc"], status.status)
    times = pd.to_datetime(dates.end_time, utc=True).to_numpy(dtype="datetime64[ns]")
    np.testing.assert_array_equal(z["timestamp_ns"], times.astype(np.int64))
    accepted = z["observation_available"] & ~z["qc_excluded"]
    valid = z["spatial_valid"] & accepted[:,None,None]
    obs = z["evidence"]
    assert np.isfinite(obs[valid]).all() and (obs[valid]>=0).all()
    t = mdates.date2num(times)
    return z, valid, accepted, t, meta, tuple(np.load(p, mmap_mode="r") for p in (rd,rd_valid,p04)), paths, status


def norm(values, logarithmic=False):
    hi = float(np.nanmax(values, initial=0)) or 1.
    return FuncNorm((lambda x: np.log1p(x/(hi/100)), lambda y: (hi/100)*np.expm1(y)), vmin=0, vmax=hi) if logarithmic else Normalize(0,hi)


def time_plot(ax, times, y, values, scale, title, ylabel, xlabel=True):
    edges, cells = time_cells(times, values)
    im = ax.pcolormesh(edges, centers_edges(y), cells.T, cmap=CMAP, norm=scale, shading="flat")
    ax.set(title=title,ylabel=ylabel,xlabel="UTC" if xlabel else "")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    return im


def polar(ax, pa, radius, values, scale, title):
    im = ax.pcolormesh(centers_edges(pa), centers_edges(radius), values.T,
                       cmap=CMAP,norm=scale,shading="flat")
    ax.set(title=title,xlabel="PA [deg, circular]",ylabel="Radius [solar radii]",xticks=[0,90,180,270,359])
    return im


def six(folder, day, t, pa, r, plots, scales, count, name, interval=""):
    fig, ax = plt.subplots(3,2, figsize=(14,10),layout="constrained")
    for j,(y,label,kind) in enumerate(((pa,"PA [deg]","PA–Time"),(r,"Radius [solar radii]","Radius–Time"))):
        for k,op in enumerate(("sum","max")):
            im = time_plot(ax[j,k], t, y, plots[2*j+k], scales[2*j+k], f"{kind} {op}", label)
            fig.colorbar(im,ax=ax[j,k],label="RET score" + (" sum" if not k else ""))
    for k,op in enumerate(("sum","max")):
        im = polar(ax[2,k],pa,r,plots[4+k],scales[4+k],f"PA–Radius time-{op} | {count} accepted observations")
        fig.colorbar(im,ax=ax[2,k],label="RET score" + (" sum" if not k else ""))
    fig.suptitle(f"{day} {interval} | Gray: unavailable or gaps | Time projections summarize multiple observations")
    fig.savefig(folder/name,dpi=145)
    plt.close(fig)


def slices(path, times, radius, p, angles, scale, marker=None):
    cols = 6 if len(angles)>12 else 4
    rows = int(np.ceil(len(angles)/cols))
    fig, ax = plt.subplots(rows,cols,figsize=(3.55*cols,2.55*rows),layout="constrained",squeeze=False)
    for panel,a in zip(ax.flat,angles):
        im = time_plot(panel,times,radius,p[:,a,:],scale,f"PA {a}°","Radius [solar radii]")
        panel.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=4))
        panel.tick_params(axis="x", labelsize=8)
        if marker is not None:
            panel.axvline(marker,color="cyan",linewidth=1.1)
    for panel in ax.flat[len(angles):]:
        panel.set_visible(False)
    fig.colorbar(im,ax=ax.ravel().tolist(),label="Absolute RET score",shrink=.78)
    fig.suptitle("Radius–Time raw slices | Gray: unavailable or gaps")
    fig.savefig(path,dpi=125)
    plt.close(fig)


def volume(path,t,pa,r,p,pair,scale,selected):
    fig = plt.figure(figsize=(15,10),layout="constrained")
    i = selected[len(selected)//2]
    ax = fig.add_subplot(221)
    im = polar(ax,pa,r,p[i],scale,f"PA–Radius | Pair {pair[i]:03d}")
    fig.colorbar(im,ax=ax,label="Absolute RET score")
    ax = fig.add_subplot(222)
    time_plot(ax,t,r,p[:,110,:],scale,"Radius–Time | PA 110°","Radius [solar radii]")
    ax = fig.add_subplot(223,projection="3d")
    a,b = np.meshgrid(pa[::4],r[::3],indexing="ij")
    for j in selected:
        values = p[j,::4,::3]
        ax.plot_surface(a,b,np.full_like(a,t[j]-t[0],dtype=float),facecolors=CMAP(scale(values)),
                        rstride=1,cstride=1,shade=False,alpha=.73,linewidth=0)
    ax.set(xlabel="PA [deg]",ylabel="Radius [solar radii]",zlabel="Days since first UTC",title="Stacked observation planes")
    ax = fig.add_subplot(224,projection="3d")
    sampled = p[::2,::6,::4]
    j,a,b = np.nonzero(np.isfinite(sampled))
    color = CMAP(scale(sampled[j,a,b]))
    color[:,3] = .04+.76*np.sqrt(scale(sampled[j,a,b]))
    ax.scatter(pa[6*a],r[4*b],t[2*j]-t[0],c=color,s=2,depthshade=False,rasterized=True)
    ax.set(xlabel="PA [deg]",ylabel="Radius [solar radii]",zlabel="Days since first UTC",
           title="3D evidence | regular display subsampling, valid zeros included")
    fig.suptitle(f"Raw absolute RET | elapsed time from {mdates.num2date(t[0]):%Y-%m-%d %H:%M UTC}")
    fig.savefig(path,dpi=150)
    plt.close(fig)


def animate(folder, data, z, times, meta, p, plots, scales, indices, angles, label, focus=False):
    rd, rd_valid, p04 = data
    pa, r = z["pa_deg"], z["radius_rsun"]
    fig, ax = plt.subplots(2,3,figsize=(12,7))
    fig.subplots_adjust(left=.07,right=.98,bottom=.09,top=.85,wspace=.28,hspace=.39)
    grid = ax[1,2].get_subplotspec().subgridspec(len(angles),1,hspace=.4)
    ax[1,2].remove()
    slice_axes = [fig.add_subplot(grid[j]) for j in range(len(angles))]
    a, b = ax[1,:2]
    for panel,values,scale,op in zip((a,b),plots,scales,("sum","max")):
        time_plot(panel,times,pa,values,scale,f"PA–Time {op} | retrospective","PA [deg]")
    for j,(panel,angle) in enumerate(zip(slice_axes,angles)):
        time_plot(panel,times,r,p[:,angle,:],scales[2],f"PA {angle}°", "R☉",xlabel=j==len(angles)-1)
        if j<len(angles)-1:
            panel.tick_params(labelbottom=False)
    markers = [panel.axvline(times[indices[0]],color="cyan",linewidth=1)
               for panel in (a,b,*slice_axes)]
    for panel in (a,b,*slice_axes):
        if focus:
            panel.set_xlim(times[indices[0]]-.012,times[indices[-1]]+.012)
    raw = polar(ax[0,2],pa,r,p[indices[0]],scales[2],"Current PA–Radius | absolute RET")
    fig.colorbar(raw,ax=ax[0,2],label="RET score")
    plt_ax = ax[0,:2]
    frames = folder / f"{label}_frames"
    frames.mkdir()
    files = []
    for i in indices:
        stamp = mdates.num2date(times[i])
        frame = dict(rd=rd[i],val=rd_valid[i],observation_status=z["qc"][i],timestamp=stamp,pair_idx=int(z["pair_index"][i]))
        for axis,title in zip(plt_ax,("Canonical running difference | DN/s","Detected P04")):
            axis.clear()
            base(axis,frame)
            axis.set(title=title,xlabel="",ylabel="",xticks=[],yticks=[])
        detection(plt_ax[1],p04[i],meta,guides=False)
        raw.set_array(p[i].T)
        for line in markers:
            line.set_xdata([times[i],times[i]])
        suffix = " | RET unavailable" if not np.isfinite(p[i]).any() else ""
        fig.suptitle(f"Pair {z['pair_index'][i]:03d} | {stamp:%Y-%m-%d %H:%M:%S UTC} | {z['qc'][i]} | {z['subset'][i]}{suffix}\n"
                     "Top row: current observation    Bottom row: retrospective context including future observations")
        outfile = frames / f"Pair{z['pair_index'][i]:03d}.png"
        fig.savefig(outfile,dpi=78)
        files.append(outfile)
    plt.close(fig)
    export(files,folder,label)
    with Image.open(folder/f"{label}.gif") as gif, ZipFile(folder/f"{label}.zip") as archive:
        assert gif.n_frames==len(indices)==len(archive.namelist())
        assert set(archive.namelist())=={f.name for f in files} and archive.testzip() is None


def interactive(z, valid, times):
    p = np.where(valid,z["evidence"],np.nan)
    r, pa = z["radius_rsun"], z["pa_deg"]
    scale = norm(p)
    fig = plt.figure(figsize=(12,8))
    fig.subplots_adjust(bottom=.20,hspace=.42)
    ax, rt = fig.add_subplot(221), fig.add_subplot(222)
    cloud = fig.add_subplot(212,projection="3d")
    top = polar(ax,pa,r,p[0],scale,"")
    time_plot(rt,times,r,p[:,110,:],scale,"Radius–Time","Radius [solar radii]")
    from matplotlib.collections import QuadMesh
    right = next(c for c in rt.collections if isinstance(c,QuadMesh))
    line = rt.axvline(times[0],color="cyan")
    sampled = p[::3,::8,::5]
    t,a,b = np.nonzero(np.isfinite(sampled))
    cloud.scatter(pa[8*a],r[5*b],times[3*t]-times[0],c=CMAP(scale(sampled[t,a,b])),
                  alpha=.45,s=2,depthshade=False)
    cloud.set(xlabel="PA [deg]",ylabel="Radius [solar radii]",zlabel="Days since first UTC",
              title="Drag to rotate / zoom | regular display sampling")
    observation = Slider(fig.add_axes([.18,.09,.68,.03]),"Observation",0,len(p)-1,valinit=0,valstep=1)
    angle = Slider(fig.add_axes([.18,.045,.68,.03]),"PA [deg]",0,359,valinit=110,valstep=1)

    def update(_):
        i, a = int(observation.val), int(angle.val)
        top.set_array(p[i].T)
        ax.set_title(f"Pair {z['pair_index'][i]:03d} | {mdates.num2date(times[i]):%m-%d %H:%M UTC} | {z['qc'][i]}")
        right.set_array(time_cells(times,p[:,a,:])[1].T)
        line.set_xdata([times[i],times[i]])
        rt.set_title(f"Radius–Time | PA {a}°")
        fig.canvas.draw_idle()
    observation.on_changed(update)
    angle.on_changed(update)
    update(None)
    plt.show()


def render(day,root):
    started = perf_counter()
    folder = root/day
    folder.mkdir()
    z, valid, accepted, times, meta, data, paths, qc = load(day)
    z["subset"] = np.where(qc.in_requested_date,"EVALUATION","WARMUP")
    p = np.where(valid,z["evidence"],np.nan)
    pa, r, pairs = (z[k] for k in ("pa_deg","radius_rsun","pair_index"))
    lo,hi = INTERVAL[day]
    select = (pairs>=lo)&(pairs<=hi)
    angular = project(p,valid,2)
    radial = project(p,valid,1)
    full = project(p,valid,0)
    event = project(p[select],valid[select],0)
    pts = (*angular[:2],*radial[:2],*full[:2])
    scales = [norm(x) for x in pts]
    archive_fields = {}
    for prefix, arrays in (("pa_time",angular),("radius_time",radial),("pa_radius",full),("event_pa_radius",event)):
        archive_fields.update({f"{prefix}_{k}": x for k,x in zip(("sum","max","support"),arrays)})
    np.savez_compressed(folder/"projections.npz", **archive_fields, radius_rsun=r,radius_px=z["radius_px"],
                        timestamp_ns=z["timestamp_ns"],pair_index=pairs,pa_deg=pa,qc=z["qc"],subset=z["subset"],
                        accepted=accepted,observation_available=z["observation_available"],qc_excluded=z["qc_excluded"],
                        event_selection=select,spatial_valid=z["spatial_valid"])
    pd.DataFrame(dict(pair=pairs,utc=pd.to_datetime(z["timestamp_ns"],utc=True),qc=z["qc"],subset=z["subset"],
                      accepted=accepted, valid_cells=valid.sum((1,2)),interval=select)).to_csv(folder/"observations.csv",index=False)
    for logarithmic,kind in ((False,"linear"),(True,"log")):
        six(folder,day,times,pa,r,pts,[norm(x,logarithmic) for x in pts],accepted.sum(),f"orthogonal_projections_{kind}.png")
    scale = norm(p)
    fig, axs = plt.subplots(1,3,figsize=(15,4.2),layout="constrained")
    for ax,y,x,title,label in ((axs[0],pa,angular[2],"PA–Time valid sample count","PA [deg]"),
                              (axs[1],r,radial[2],"Radius–Time valid sample count","Radius [solar radii]")):
        im = time_plot(ax,times,y,np.where(x>0,x,np.nan),norm(x),title,label)
        fig.colorbar(im,ax=ax,label="Valid cells")
    im = polar(axs[2],pa,r,np.where(full[2]>0,full[2],np.nan),norm(full[2]),"PA–Radius temporal support")
    fig.colorbar(im,ax=axs[2],label="Valid observations")
    fig.savefig(folder/"valid_support.png",dpi=135)
    plt.close(fig)
    ix = np.flatnonzero(select)
    title = f"Pairs {lo:03d}–{hi:03d}"
    name = "Pairs033_049_projections.png" if day==DAYS[0] else "interval_projections.png"
    six(folder,day,times[select],pa,r,(*[x[select] for x in pts[:4]],*event[:2]),scales,
        np.count_nonzero(accepted & select),name,title)
    slices(folder/"radius_time_PA_slices.png",times,r,p,ANGLES[day],scale)
    planes = ix[np.linspace(0,len(ix)-1,5,dtype=int)]
    volume(folder/"evidence_volume_3d.png",times,pa,r,p,pairs,scale,planes)
    angles = (40,110) if day==DAYS[0] else ANGLES[day][:2]
    if day==DAYS[0]:
        i = np.flatnonzero(pairs==36)[0]
        slices(folder/"Pair036_PA_radius_time_slices.png",times[select],r,p[select],ANGLES[day],scale,times[i])
        slices(folder/"radius_time_PA_10deg_contact_sheet.png",times,r,p,tuple(range(0,360,10)),scale)
        fig, axs = plt.subplots(3,4,figsize=(15,9),layout="constrained")
        for ax,pair in zip(axs.flat,FOCUS):
            j = np.flatnonzero(pairs==pair)[0]
            img = polar(ax,pa,r,p[j],scale,f"Pair {pair:03d} | {mdates.num2date(times[j]):%H:%M UTC}")
            if pair==36:
                single, panel = plt.subplots(figsize=(10,5),layout="constrained")
                ci = polar(panel,pa,r,p[j],scale,"Pair 036 | 06:54 UTC | current absolute RET")
                for a in ANGLES[day]:
                    panel.axvline(a,color="cyan",alpha=.47,linewidth=.7)
                single.colorbar(ci,ax=panel,label="Absolute RET score")
                single.savefig(folder/"Pair036_raw_evidence.png",dpi=150)
                plt.close(single)
        axs.flat[-1].set_visible(False)
        fig.colorbar(img,ax=axs.ravel().tolist(),label="Absolute RET score, shared full-date scale")
        fig.savefig(folder/"Pairs033_049_observations.png",dpi=145)
        plt.close(fig)
        animate(folder,data,z,times,meta,p,pts[:2],(*scales[:2],scale),ix,angles,"Pairs033_049_animation",focus=True)
    animate(folder,data,z,times,meta,p,pts[:2],(*scales[:2],scale),np.arange(len(p)),angles,"representative")
    src = Path(__file__)
    hashes = paths + [src,src.with_name("render_d2i_visualization_v2.py"),
                      src.with_name("run_d8_evidence_volume.py"),src.with_name("render_d6_angular_tracking.py")]
    (folder/"configuration.json").write_text(json.dumps(dict(
        source_revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        day=day,event_pairs=[lo,hi],accepted=int(accepted.sum()),accepted_event=int(np.count_nonzero(accepted&select)),
        frame_scales=[x.vmax for x in scales]+[scale.vmax],hashes={str(f):sha(f) for f in hashes},
        seconds=perf_counter()-started,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("setup",*DAYS,"assemble"))
    parser.add_argument("--run-id",default="v01")
    parser.add_argument("--interactive",action="store_true")
    args = parser.parse_args()
    root = OUT/args.run_id
    if args.interactive:
        z,valid,_,times,*_ = load(args.stage)
        interactive(z,valid,times)
    elif args.stage=="setup":
        root.mkdir(parents=True)
    elif args.stage=="assemble":
        files=sorted(f for f in root.rglob("*") if f.is_file())
        for day in DAYS:
            assert (root/day/"configuration.json").is_file()
        with (root/"artifacts.sha256").open("x") as out:
            for f in files:
                out.write(f"{sha(f)}  {f.relative_to(root)}\n")
    else:
        render(args.stage,root)


if __name__ == "__main__":
    main()
