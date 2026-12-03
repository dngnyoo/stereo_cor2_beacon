"""Patch-free measurement and valid-support accumulation primitives."""
from dataclasses import dataclass, field

import numpy as np

CHANNELS=("q","positive","negative","absolute","signed")


def owned(q,signed,weight):
    d=weight*signed
    return np.stack((q,np.maximum(d,0),np.maximum(-d,0),abs(d),d))


@dataclass
class Summary:
    total: np.ndarray
    highest: np.ndarray
    lowest: np.ndarray
    count: np.ndarray
    strongest: np.ndarray
    strongest_utc: np.ndarray
    weighted: np.ndarray
    exposure: np.ndarray
    observations: int = 0

    @classmethod
    def create(cls,shape):
        return cls(np.zeros(shape),np.full(shape,-np.inf),np.full(shape,np.inf),
            np.zeros(shape,np.uint16),np.zeros(shape[1:]),np.full(shape[1:],-1,np.int64),
            np.zeros((4,*shape[1:])),np.zeros(shape[1:]))

    def add(self,values,utc,seconds):
        valid=np.isfinite(values)
        self.total+=np.where(valid,values,0)
        self.highest=np.maximum(self.highest,np.where(valid,values,-np.inf))
        self.lowest=np.minimum(self.lowest,np.where(valid,values,np.inf))
        self.count+=valid
        better=valid[-1]&((abs(values[-1])>abs(self.strongest))|(self.strongest_utc<0))
        self.strongest[better]=values[-1][better]
        self.strongest_utc[better]=utc
        self.weighted+=np.where(valid[1:],values[1:]*seconds,0)
        self.exposure+=valid[-1]*seconds
        self.observations+=1

    def arrays(self):
        n=self.count
        ok=n>0
        return dict(sum=np.where(ok,self.total,np.nan),max=np.where(ok,self.highest,np.nan),
            min=np.where(ok,self.lowest,np.nan),count=n,
            mean=np.divide(self.total,n,out=np.full_like(self.total,np.nan),where=ok),
            observation_count_mean=np.where(ok,self.total/max(self.observations,1),np.nan),
            signed_strongest=np.where(self.strongest_utc>=0,self.strongest,np.nan),
            signed_strongest_utc=self.strongest_utc,
            delta_dn_sum=np.where(ok[1:],self.weighted,np.nan),
            rate_weighted_mean=np.divide(self.weighted,self.exposure,out=np.full_like(self.weighted,np.nan),
                                        where=self.exposure>0),interval_seconds=self.exposure)


def circular(profile,pa):
    w=np.where(np.isfinite(profile),profile,0.)
    mass=float(w.sum())
    if not mass:
        return dict(cpa=None,concentration=None,w50=None,w80=None,w90=None)
    angle=w@np.exp(1j*np.deg2rad(pa))/mass
    step=360/len(pa)
    cum=np.r_[0,np.cumsum(np.tile(w,2))]
    widths={}
    for pct in (50,80,90):
        target=cum[:len(pa)]+pct/100*mass
        end=np.searchsorted(cum,target,side="left")
        widths[f"w{pct}"]=float(np.min(end-np.arange(len(pa)))*step)
    return dict(cpa=float(np.rad2deg(np.angle(angle))%360),concentration=float(abs(angle)),**widths)


def radial(profile,radius):
    w=np.where(np.isfinite(profile),profile,0.)
    total=float(w.sum())
    if not total:
        return dict(peak=None,centroid=None,r10=None,r50=None,r90=None,r95=None)
    return dict(peak=float(radius[w.argmax()]),centroid=float(w@radius/total),
        **{f"r{p}":float(radius[min(np.searchsorted(np.cumsum(w),p/100*total),len(radius)-1)])
           for p in (10,50,90,95)})


def events(records):
    """Discover each final witness only at its actual online confirmation."""
    accepted={}
    rows=[]
    for i,a in enumerate(records):
        for o in a["objects"]:
            tid=o["track"]
            if not tid:
                continue
            k=o["component"]
            witness=[tuple(p) for p in o["fit"]["members"]] if o["state"]=="confirm" else [(i,k)]
            assert (i,k) in witness and all(j<=i for j,_ in witness)
            for f,s in witness:
                assert (f,s) not in accepted and tid not in [t for (j,_),t in accepted.items() if j==f]
                accepted[f,s]=tid
                rows.append(dict(track=tid,frame=f,slot=s,published=i,birth=o["state"]=="confirm",
                                 historical=f<i))
    return rows
