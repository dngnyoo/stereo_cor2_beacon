"""Ridge-first native grid discovery and exclusive whole-object identities."""
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from numba.typed import Dict

from experiments.ret_tracking.d30_ridge import RESET, WINDOW, kms_to_px_per_sec


@njit(cache=True)
def scan(profile, valid, starts, shift, thresholds, minimum, width, save, weakest=False):
    """Enumerate all current-supported native hypotheses, streaming by PA and radius."""
    objects, angles, radii = profile.shape
    frames, nv = shift.shape
    outward = (nv - 1) // 2
    best = Dict()
    maps = np.zeros((4, angles, radii), np.float32)
    volume = np.zeros((outward if save else 0, angles, radii), np.float32)
    scores = np.zeros(nv)
    counts = np.zeros(nv, np.int32)
    masks = np.zeros((nv, (objects+63)//64), np.uint64)
    max_width = 2*width+1
    for a in range(angles):
        for r in range(radii):
            current = -1
            top = 0.
            for j in range(starts[-2], starts[-1]):
                tc = 0.
                for offset in range(-width, width+1):
                    rr = r+offset
                    if 0 <= rr < radii and valid[j,a,rr]:
                        tc += profile[j,a,rr]
                tc /= max_width
                if tc >= thresholds[j,a] and tc > top:
                    current, top = j, tc
            if current < 0:
                continue
            counts[:] = 0
            scores[:] = 0
            masks[:] = 0
            for v in range(nv):
                n = 1
                score = top
                weak = top
                masks[v,current//64] |= np.uint64(1) << np.uint64(current%64)
                first = frames-1
                for f in range(frames-1):
                    u = r + shift[f,v]
                    if u < -width or u > radii-1+width:
                        continue
                    peak = 0.
                    winner = -1
                    lo = int(np.floor(u))
                    mix = u-lo
                    for j in range(starts[f], starts[f+1]):
                        mass = 0.
                        for off in range(-width, width+1):
                            ll = lo+off
                            hh = ll + int(mix>1e-10)
                            if 0 <= ll and hh < radii and valid[j,a,ll] and valid[j,a,hh]:
                                mass += (1-mix)*profile[j,a,ll]+mix*profile[j,a,hh]
                        mass /= max_width
                        if mass >= thresholds[j,a] and mass > peak:
                            peak, winner = mass, j
                    if winner >= 0:
                        first = min(first,f)
                        n += 1
                        score += peak
                        weak = min(weak,peak)
                        masks[v,winner//64] |= np.uint64(1) << np.uint64(winner%64)
                if v < outward and abs(shift[first,v]) < 1.:
                    continue
                scores[v] = weak if weakest else score/frames
                counts[v] = n
                if v < outward:
                    if save:
                        volume[v,a,r] = scores[v]
                    if n > maps[1,a,r] or (n == maps[1,a,r] and scores[v]>maps[0,a,r]):
                        maps[0,a,r], maps[1,a,r], maps[2,a,r] = scores[v], n, v+1
            null_n, null_score = 0, 0.
            for v in range(outward,nv):
                if counts[v] > null_n or (counts[v]==null_n and scores[v]>null_score):
                    null_n, null_score = counts[v], scores[v]
            for v in range(outward):
                n, score = counts[v], scores[v]
                if n < minimum or n < null_n or (n==null_n and score<=null_score):
                    continue
                maps[3,a,r] += 1
                # Native sequence windows here contain fewer than 128 objects.
                m0 = masks[v,0]
                m1 = masks[v,1] if masks.shape[1]>1 else np.uint64(0)
                key = (m0,m1)
                row = (score,a,r,v,1)
                if key in best:
                    old = best[key]
                    row = (score,a,r,v,old[4]+1) if score>old[0] else (old[0],old[1],old[2],old[3],old[4]+1)
                best[key] = row
    return best, maps, volume


def prepared(fields, masks, pa, score, angular_width=18.):
    mass = fields.sum((1,2))
    # A common circular angular kernel for the group-independent global score.
    delta = (pa[:,None]-pa[None,:]+180)%360-180
    kernel = np.exp(-.5*(delta/angular_width)**2)
    numerator = kernel @ fields
    good = (kernel @ masks.astype(float)) > 0
    conditioned = numerator.sum(2)
    absolute = np.divide(numerator,mass[:,None,None],out=np.zeros_like(numerator),
                         where=mass[:,None,None]>0)
    if score in ("S2","S3"):
        profile = np.divide(numerator,conditioned[:,:,None],out=np.zeros_like(numerator),
                            where=conditioned[:,:,None]>0)
        eligible = conditioned >= .10*mass[:,None]
        thresholds = np.where(eligible,.025,np.inf)
    else:
        profile = absolute
        thresholds = np.full(conditioned.shape,.025)
    return profile, good, thresholds, absolute


def discovery(history, pa, radius, speeds, rsun, *, width, score, minimum=2, save=False,
              implementation=scan, angular_width=18.):
    keys = [(f.idx,j) for f in history for j in range(len(f.params))]
    if len(history)<2 or not len(history[-1].params):
        return [], None, None
    if len(keys)>128:
        raise ValueError("Global reference supports at most 128 objects per causal window")
    fields = np.concatenate([f.q for f in history])
    masks = np.concatenate([np.broadcast_to(f.valid,f.q.shape) for f in history])
    starts = np.r_[0,np.cumsum([len(f.params) for f in history])]
    profile, valid, thresholds, absolute = prepared(fields,masks,pa,score,angular_width)
    utc = np.array([f.utc for f in history])
    velocity = np.r_[speeds,0.,-speeds]
    dr = np.diff(radius)
    np.testing.assert_allclose(dr,dr.mean(),rtol=1e-5)
    shift = (utc-utc[-1])[:,None]/1e9*kms_to_px_per_sec(velocity,rsun)[None]/dr.mean()
    if score=="S1":
        thresholds=thresholds/(2*width+1)
    found,maps,volume = implementation(profile,valid,starts,shift,thresholds,minimum,width,save,score=="S3")
    output = []
    for (m0,m1),(strength,a,r,v,total) in found.items():
        bits = int(m0) | (int(m1)<<64)
        members = [j for j in range(len(keys)) if bits & (1<<j)]
        support = []
        for j in members:
            f = np.searchsorted(starts,j,side="right")-1
            x = r+shift[f,v]+np.arange(-width,width+1)
            lo = np.floor(x).astype(int).clip(0,len(radius)-1)
            hi = np.ceil(x).astype(int).clip(0,len(radius)-1)
            good = (x>=0)&(x<=len(radius)-1)&valid[j,a,lo]&valid[j,a,hi]
            frac = np.where(good,np.interp(x,np.arange(len(radius)),absolute[j,a]),0.).sum()
            support.append(dict(frame=keys[j][0],component=keys[j][1],utc=int(utc[f]),
                                full_fraction=float(frac),raw=float(frac*fields[j].sum()),
                                valid_samples=int(good.sum()),
                                outside_samples=int(((x<0)|(x>len(radius)-1)).sum())))
        output.append(dict(members=[keys[j] for j in members],n=len(members),score=strength,
                           angle=float(pa[a]),radius=float(radius[r]),velocity=float(speeds[v]),
                           alternatives=total-1,support=support))
    output.sort(key=lambda h:(-h["n"],-h["score"],h["members"],h["angle"],h["radius"],h["velocity"]))
    return output,maps,volume


@dataclass
class GlobalTracker:
    pa: np.ndarray
    radius: np.ndarray
    speeds: np.ndarray
    rsun: float
    score: str = "S0"
    width: int = 1
    confirmation: int = 3
    history: list = field(default_factory=list)
    last: int | None = None
    live: dict = field(default_factory=dict)
    confirmed: dict = field(default_factory=dict)
    delayed: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    next_id: int = 1
    next_pending: int = 1

    def __getstate__(self):
        return {k:v for k,v in vars(self).items() if k!="discovered"}

    def update(self, f, available, save=False, discovered=None):
        expired = []
        reset = not available or self.last is not None and f.utc-self.last>RESET
        for tid,t in list(self.live.items()):
            if reset or f.utc-t>RESET:
                expired.append(tid)
                del self.live[tid]
        if reset:
            self.history.clear()
        self.last=f.utc
        self.history=[x for x in self.history if f.utc-x.utc<=WINDOW]
        ids=np.zeros(len(f.params),np.int32)
        if not available:
            return ids,[],[],None,None,expired
        self.history.append(f)
        if discovered is None:
            discovered=discovery(self.history,self.pa,self.radius,self.speeds,self.rsun,
                                 width=self.width,score=self.score,save=save)
        hypotheses,maps,volume=discovered
        decisions=[]
        used=set()
        used_ids=set()
        withheld=set()
        for h in hypotheses:
            keys=h["members"]
            current=keys[-1]
            prior={self.confirmed[k] for k in keys if k in self.confirmed}
            active=prior & self.live.keys()
            reason="not_enough_support"
            if len(prior)>1 or prior-active:
                reason="competing_or_ended_ID"
                withheld.add(current)
            elif any(k in used for k in keys) or active & used_ids:
                reason="exclusive_conflict"
            elif active or h["n"]>=self.confirmation:
                tid=next(iter(active)) if active else self.next_id
                if not active:
                    self.next_id+=1
                self.live[tid]=f.utc
                for k in keys:
                    self.confirmed[k]=tid
                    self.delayed[k]=tid
                used.update(keys)
                used_ids.add(tid)
                reason="continue" if active else "confirm"
                ids[current[1]]=tid
            decisions.append(dict(**h,decision=reason,track=int(ids[current[1]]) if reason in {"confirm","continue"} else 0))
        rows=[]
        for j,tid in enumerate(ids):
            key=f.idx,j
            best=next((h for h in decisions if h["members"][-1]==key and (not tid or h["track"]==tid)),None)
            witnesses=best["members"] if best else [key]
            old=next((self.pending[k] for k in witnesses if k in self.pending),None)
            if old is None:
                old=self.next_pending
                self.next_pending+=1
            self.pending[key]=old
            rows.append(dict(component=j,track=int(tid),group=old,
                state=best["decision"] if tid else ("ambiguous" if key in withheld else "pending"),
                support=best["n"] if best else 1,fit=best))
        self.discovered=discovered
        return ids,rows,decisions,maps,volume,expired
