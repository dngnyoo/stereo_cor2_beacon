"""Track summaries from actual D40 memberships, with factorized current maps."""
import argparse
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

from experiments.ret_tracking.d38_bridge import bridge
from experiments.ret_tracking.d39_accumulate import radial
from experiments.ret_tracking.run_d40 import Inputs,OUT

MODES=("B0","B5-A","B5-B","B5-best","B6-A","B6-B")


class Accumulator:
    def __init__(self,shape):
        self.total=np.zeros((3,*shape))
        self.max=np.full(shape,-np.inf)
        self.count=np.zeros(shape,dtype=np.uint16)
        self.rd_count=np.zeros(shape,dtype=np.uint16)

    def add(self,values):
        q=values[0]
        valid=np.isfinite(q)
        p=values[3]
        self.count+=valid
        self.rd_count+=np.isfinite(p)
        self.total+=np.nan_to_num(values[[0,3,4]],nan=0.)
        self.max=np.maximum(self.max,np.where(valid,q,-np.inf))

    def arrays(self):
        return dict(q_sum=np.where(self.count>0,self.total[0],np.nan),
            q_max=np.where(self.count>0,self.max,np.nan),
            q_mean=np.divide(self.total[0],self.count,out=np.full_like(self.max,np.nan),where=self.count>0),
            q_count=self.count,absolute_rd_sum=np.where(self.rd_count>0,self.total[1],np.nan),
            signed_rd_sum=np.where(self.rd_count>0,self.total[2],np.nan),rd_count=self.rd_count)


def run(root,day):
    d=Inputs(day)
    loc=root/day/"G0"
    target=pd.read_csv(loc/"track_membership.csv")
    focus=(target.target if "target" in target else target.frame.map(lambda i:d.target[i]))
    results=[]; shapes=[]

    @lru_cache(maxsize=40)
    def map_at(frame,slot):
        return d.maps(frame,slot)

    for (mode,tid),rows in target.groupby(["mode","track"]):
        dest=loc/"representations"/mode/f"T{tid:04d}"
        dest.mkdir(parents=True)
        ordered=rows.sort_values(["published","frame"])
        store={}; online={}
        q_current=Accumulator(d.ev.shape[1:])
        backfilled=Accumulator(d.ev.shape[1:])
        pictures=[]; now=[]
        raw_bridge=[]; born={}
        for stamp,batch in ordered.groupby("published"):
            for r in batch.itertuples():
                i,j=r.frame,r.slot
                polar,cart,w=map_at(i,j)
                backfilled.add(polar)
                if not r.historical:
                    q_current.add(polar)
                for space,data in (("polar",polar),("cart",cart)):
                    for scope in ("L0","L1") if d.target[i] else ("L0",):
                        label=f"{space}_{scope}"
                        if label not in store:
                            store[label]=Accumulator(data.shape[1:])
                        store[label].add(data)
                born[i]=j
                q=radial(np.nansum(polar[0],axis=0),d.rad)
                pos=radial(np.nansum(polar[1],axis=0),d.rad)
                shapes.append(dict(mode=mode,track=tid,pair=d.pair[i],target=d.target[i],
                    slot=j,published=d.pair[stamp],historical=r.historical,q_mass=float(np.nansum(polar[0])),
                    q_peak=q["peak"],positive_peak=pos["peak"],positive_mass=float(np.nansum(cart[1]))))
            pictures.append(backfilled.arrays()["q_sum"])
            now.append(q_current.arrays()["q_sum"])
        for i,j in sorted(born.items()):
            if i-1 not in born or d.meta.status.iloc[i]!="available":
                continue
            w=d.weights[i-1][born[i-1],:,None]
            raw_bridge.append((i,np.stack(bridge(d.signed[i-1],d.signed[i],w))))
        payload={f"{k}_{name}":val for k,v in store.items() for name,val in v.arrays().items()}
        np.savez_compressed(dest/"final_accumulation.npz",**payload)
        np.savez_compressed(dest/"online_and_backfill.npz",published=sorted(ordered.published.unique()),
                            strict_q_sum=now,backfill_q_sum=pictures)
        if raw_bridge:
            np.savez_compressed(dest/"bridge_maps.npz",frame=[i for i,_ in raw_bridge],
                                polar=[v for _,v in raw_bridge],unit="DN/s")
        ordered.to_csv(dest/"frame_slot_index.csv",index=False)
        p=store["polar_L0"].arrays()
        results.append(dict(mode=mode,track=tid,observations=len(rows),target_observations=int(d.target[rows.frame].sum()),
            final_q_sum=float(np.nansum(p["q_sum"])),absolute_rd_sum=float(np.nansum(p["absolute_rd_sum"])),
            lifetime_bridge_pairs=len(raw_bridge)))
    pd.DataFrame(results).to_csv(loc/"representation_summary.csv",index=False)
    pd.DataFrame(shapes).to_csv(loc/"continuity_measurements.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--date",required=True)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    run(OUT/a.run_id,a.date)
