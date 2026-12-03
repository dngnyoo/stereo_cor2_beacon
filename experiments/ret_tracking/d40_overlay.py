"""Deterministic chronological rendering of actual Gaussian evidence on RD."""
from collections import defaultdict
from functools import lru_cache
import colorsys

import numpy as np
from PIL import Image,ImageDraw

from experiments.ret_tracking.d39_accumulate import events


@lru_cache(maxsize=None)
def track_color(tid):
    return np.asarray(colorsys.hsv_to_rgb((tid*.6180339887498949)%1,.78,1.))*255


def age_factor(seconds,minutes=60,frame_age=None):
    if seconds<0:
        raise ValueError("future evidence cannot be rendered")
    if frame_age is not None:
        weights=(1.,.75,.55,.40,.28,.18)
        return weights[frame_age] if frame_age<len(weights) else 0.
    return np.exp(-seconds/(60*minutes))


class Overlay:
    def __init__(self,trace,utc):
        self.trace=trace
        self.utc=utc
        self.events=events(trace)
        self.expired={}
        for i,a in enumerate(trace):
            self.expired.update({tid:i for tid in a["expired"]})

    def rows(self,i,history="H0",mode="O1",active=True,focus=None):
        out=defaultdict(list)
        for r in self.events:
            tid=r["track"]
            if focus is not None and tid!=focus or r["frame"]>i:
                continue
            if active and self.expired.get(tid,10**9)<=i:
                continue
            if mode!="O2" and r["published"]>i or mode=="O0" and r["historical"]:
                continue
            out[tid].append((r["frame"],r["slot"]))
        return {t:sorted(z)[-6:] if history=="H1" else sorted(z) for t,z in out.items()}


def magnitude(v,scale):
    return np.where(np.isfinite(v),np.clip(v/max(scale,1e-15),0.,1.),0.)


def composite(background,index,clock,rows,maps,channel,scale,tau=60,composition="L0",use_frame_age=False):
    """Historical support stays at its recorded spatial location."""
    output=np.asarray(background,dtype=np.float64).copy()
    old_layers=[]
    now=[]
    for tid,witnesses in rows.items():
        stack=[]
        for j,k in witnesses:
            field=magnitude(maps(j,k)[channel],scale(tid) if callable(scale) else scale)[::-1]
            age=(int(clock[index])-int(clock[j]))/1e9
            if j==index:
                now.append((tid,.82*field))
            else:
                a=age_factor(age,tau,index-j if use_frame_age else None)
                stack.append((j,.50*a*field))
        cap=next((v for label,v in now if label==tid),None)
        if cap is not None:
            stack=[(j,np.where(cap>0,np.minimum(a,cap*.5),a)) for j,a in stack]
        if not stack:
            continue
        if composition=="L0":
            old_layers.append((stack[-1][0],tid,np.maximum.reduce([a for _,a in stack])))
        else:
            budget=np.full(stack[0][1].shape,.50)
            adjusted=[]
            for j,a in reversed(stack):
                used=np.minimum(budget,a)
                budget-=used
                adjusted.append((j,tid,used))
            old_layers.extend(adjusted)
    for _,tid,a in sorted(old_layers,key=lambda x:(x[0],x[1])):
        output=output*(1-a[...,None])+track_color(tid)*a[...,None]
    for tid,a in sorted(now,key=lambda x:x[0]):
        output=output*(1-a[...,None])+track_color(tid)*a[...,None]
    return np.clip(output,0,255).astype(np.uint8)


def labels(rgb,tids):
    im=Image.fromarray(rgb)
    d=ImageDraw.Draw(im)
    for j,(tid,text) in enumerate(tids[:11]):
        col=tuple(track_color(tid).astype(int))
        y=5+j*12
        d.rectangle((3,y,79,y+11),fill=(23,23,23))
        d.rectangle((4,y+2,10,y+9),fill=col)
        d.text((13,y),f"T{tid} {text}",fill=(255,255,255))
    return im
