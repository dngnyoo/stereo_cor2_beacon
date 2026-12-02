"""Replay immutable D29 models through D30 temporal association."""
import argparse
from collections import defaultdict
from dataclasses import replace
import csv
import gzip
import json
import pickle
import resource
from time import perf_counter

import numpy as np

from experiments.ret_tracking import run_d29_gaussian as d29
from experiments.ret_tracking.d27_volume import Frame, HOUR, connections, decision
from experiments.ret_tracking.d29_review import records
from experiments.ret_tracking.d30_ridge import RidgeTracker

OUT = d29.OUT.parent / "ret_d30_motion_ridge_tracking"
SOURCE = d29.OUT / "v01"
INPUTS = dict(G0="F1-100", G1="F3-100", G2="F3-200")
METHODS = ("T0", "T1", "T2", "T2-n2", "T2-n4", "T3", "T4", "T4-n2", "T4-n4")


class Confirmation:
    def __init__(self, minimum):
        self.minimum = minimum
        self.members = defaultdict(list)
        self.delayed = {}
        self.first_confirmed = {}

    def update(self, i, utc, ids):
        result = ids.copy()
        for j, tid in enumerate(ids):
            if not tid:
                continue
            track = self.members[int(tid)]
            track.append((i, j, utc))
            count = len({t for _, _, t in track})
            if count < self.minimum:
                result[j] = 0
                continue
            if tid not in self.first_confirmed:
                self.first_confirmed[int(tid)] = utc
                for f, k, _ in track:
                    self.delayed[f, k] = int(tid)
            self.delayed[i, j] = int(tid)
        return result


class Replay:
    def __init__(self, pa, radius, rsun):
        self.pa, self.radius, self.rsun = pa, radius, rsun
        self.previous = None
        self.history = []
        self.counter = dict(T0=1, T1=1)
        self.conf = {m: Confirmation(n) for m, n in zip(METHODS[2:5], (3, 2, 4))}
        self.ridges = {
            m: RidgeTracker(pa, radius, d29.prior.V, rsun, n, representative=m == "T3")
            for m, n in zip(METHODS[5:], (3, 3, 2, 4))
        }

    def pairwise(self, frame, available, full, keep):
        if not available or self.previous is not None and frame.utc-self.previous>1.25*HOUR:
            self.history = []
        self.previous = frame.utc
        self.history = [f for f in self.history if frame.utc - f.utc <= 6*HOUR]
        if not available:
            return {m:np.zeros(len(frame.params), np.int32) for m in ("T0","T1")}, {}
        lookup = {int(old):new for new,old in enumerate(np.flatnonzero(keep))}
        all_edges = []
        for old in self.history:
            if len(old.params) and len(full.params) and len(frame.params):
                edges = connections(old, full, self.pa, self.radius, d29.prior.V, self.rsun)
                all_edges.extend({**e, "new":lookup[e["new"]]} for e in edges if e["new"] in lookup)
        logs = {}
        ids = {}
        for method, mode in (("T0","T2"), ("T1","T3")):
            ids[method], self.counter[method], logs[method] = decision(
                all_edges, mode, .25, self.history, frame, self.counter[method])
            full.ids[mode] = np.zeros(len(keep), np.int32)
            full.ids[mode][keep] = ids[method]
        self.history.append(full)
        return ids, logs

    def update(self, f, available, full, keep):
        ids, logs = self.pairwise(f, available, full, keep)
        for m, state in self.conf.items():
            ids[m] = state.update(f.idx, f.utc, ids["T0"])
        ridges = {}
        for m, state in self.ridges.items():
            ids[m], steps, expired, calls = state.update(f, available)
            ridges[m] = dict(objects=steps, expired=expired, hypotheses=calls)
        return ids, logs, ridges


def write(path, rows):
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)


def frame_at(data, i, row):
    x = d29.model(row["parameters"], row["background"], data.projection[i], data.pa)
    keep = np.asarray(row["keep"], bool)
    q = x["w"][:, :, None] * data.evidence[i]
    utc = int(data.times[i])
    full = Frame(i, utc, x["p"], q, data.valid[i])
    return x,keep,full,Frame(i,utc,x["p"][keep],q[keep],data.valid[i])


def patch(data,i,x,keep,ids):
    full = np.zeros(len(keep), np.int32)
    full[keep] = ids
    return d29.patch(data,i,x,full)


def run(root, day):
    begun = perf_counter()
    data,_,radius,rsun,_,source,legacy,load_seconds = d29.prior.load(day)
    rows = records(SOURCE/day/"models.jsonl.gz")
    grouped = {m:[row for row in rows if row["method"]==m] for m in (*INPUTS.values(),"F0")}
    archive = np.load(SOURCE/day/"online.npz")
    index = {m:i for i,m in enumerate(archive["methods"])}
    with np.load(d29.D28/day/"online.npz") as preceding:
        np.testing.assert_array_equal(archive["owners"][index["F0"]], preceding["E1-V0"])
    dest = root/day
    dest.mkdir(parents=True)
    summaries, timing, tracks, causal = [], [], [], []
    for label, mode in INPUTS.items():
        replay = Replay(data.pa,radius,rsun)
        models = grouped[mode]
        shape = (len(METHODS), *data.states.shape)
        online, delayed = np.zeros(shape,np.int32),np.zeros(shape,np.int32)
        saved = []
        cut = min(15,len(models)-4)
        path = dest/f"{label}_checkpoint.pkl"
        with gzip.open(dest/f"{label}_decisions.jsonl.gz","wt") as traces, gzip.open(
                dest/f"{label}_patches.jsonl.gz","wt") as patches:
            for i, row in enumerate(models):
                start = perf_counter()
                x,keep,full,f = frame_at(data,i,row)
                t_input = perf_counter()
                available = bool(data.accepted[i] and np.isfinite(data.projection[i]).any())
                ids,log,ridges = replay.update(f,available,full,keep)
                t_assoc = perf_counter()
                published = {m:a.tolist() for m,a in ids.items()}
                saved.append((published,log,ridges))
                np.testing.assert_array_equal(ids["T0"], np.asarray(row["ids"])[keep])
                traces.write(d29.base.fmt(dict(frame=i,pair=int(data.pairs[i]),utc=f.utc,available=available,
                                               ids=published,baseline=log,ridge=ridges))+"\n")
                for k,m in enumerate(METHODS):
                    own, ps, rem = patch(data,i,x,keep,ids[m])
                    online[k,i] = own
                    if m == "T0":
                        np.testing.assert_array_equal(own,archive["owners"][index[mode],i])
                    if data.target[i] and ps:
                        for p in ps:
                            patches.write(d29.base.fmt(dict(p,mode=m))+"\n")
                    rr = ridges.get(m,{})
                    summaries.append(dict(input=label,method=m,frame=i,pair=int(data.pairs[i]),utc=f.utc,
                        target=bool(data.target[i]),available=available,objects=int(keep.sum()),
                        owned_objects=int(np.count_nonzero(ids[m])),assigned=int(np.count_nonzero(own)),
                        detected=int((data.states[i]==1).sum()), residual=rem,
                        ambiguous=sum(o["state"]=="ambiguous" for o in rr.get("objects",[])),
                        pending=int(((ids[m]==0)).sum()) if m in replay.conf else
                        sum(o["state"]=="pending" for o in rr.get("objects",[])),
                        expired=len(rr.get("expired",[]))))
                elapsed = perf_counter()
                if i == cut:
                    path.write_bytes(pickle.dumps(replay))
                timing.append(dict(input=label,frame=i,input_s=t_input-start,association_s=t_assoc-t_input,
                                   output_s=elapsed-t_assoc,serialize_s=perf_counter()-elapsed,
                                   total_s=perf_counter()-start))
            for i,row in enumerate(models):
                x,keep,_,f = frame_at(data,i,row)
                for k,m in enumerate(METHODS):
                    state = replay.ridges.get(m) or replay.conf.get(m)
                    if state is None:
                        delayed[k,i] = online[k,i]
                    else:
                        ids = np.array([state.delayed.get((i,j),0) for j in range(len(f.params))],np.int32)
                        delayed[k,i] = patch(data,i,x,keep,ids)[0]
                    summaries[i*len(METHODS)+k+(len(summaries)-len(models)*len(METHODS))]["delayed_assigned"] = int(
                        np.count_nonzero(delayed[k,i]))
        for m in METHODS:
            state = replay.ridges.get(m) or replay.conf.get(m)
            observed = defaultdict(list)
            for i,(ids,_,_) in enumerate(saved):
                for tid in ids[m]:
                    if tid:
                        observed[tid].append(i)
            for tid,frames in observed.items():
                confirmation = int(data.times[frames[0]])
                earlier = [(i,j) for (i,j),identity in state.delayed.items() if identity==tid] if state else []
                first = min([frames[0],*[i for i,_ in earlier]])
                last = frames[-1]
                tracks.append(dict(input=label,method=m,id=tid,first_pair=int(data.pairs[first]),
                    first_observed_utc=int(data.times[first]),confirmation_pair=int(data.pairs[frames[0]]),
                    confirmation_utc=confirmation,last_observed_utc=int(data.times[last]),
                    last_pair=int(data.pairs[last]),latency_minutes=(confirmation-int(data.times[first]))/6e10,
                    duration_minutes=(int(data.times[last])-int(data.times[first]))/6e10,
                    online_frames=len(set(frames)),delayed_frames=len({i for i,_ in earlier}) if state else len(set(frames)),
                    target_birth=bool(data.target[frames[0]])))
        np.savez_compressed(dest/f"{label}_ownership.npz",online=online, delayed=delayed,methods=METHODS,
                            pair=data.pairs,utc=data.times,target=data.target)
        # Recompute current-frame inputs independently and compare decisions and publication.
        for check in ("prefix","future_mutation","resume"):
            state = pickle.loads(path.read_bytes()) if check=="resume" else Replay(data.pa,radius,rsun)
            start,end = (cut+1,len(models)) if check=="resume" else (0,cut+1)
            replay_data = data
            if check == "prefix":
                replay_data = data.slice(end)
            elif check == "future_mutation":
                evidence, profile, utc = data.evidence.copy(), data.projection.copy(), data.times.copy()
                evidence[end:] *= 7
                profile[end:] *= 7
                utc[end:] += HOUR
                replay_data = replace(data, evidence=evidence, projection=profile, times=utc)
            for i in range(start,end):
                x,keep,full,f = frame_at(replay_data,i,models[i])
                available = bool(data.accepted[i] and np.isfinite(data.projection[i]).any())
                arrays,logs,ridges = state.update(f,available,full,keep)
                assert (dict((m,a.tolist()) for m,a in arrays.items()),logs,ridges)==saved[i]
                for k,m in enumerate(METHODS):
                    np.testing.assert_array_equal(patch(data,i,x,keep,arrays[m])[0], online[k,i])
            if check=="resume":
                for m in (*state.conf,*state.ridges):
                    a,b = state.ridges.get(m) or state.conf[m],replay.ridges.get(m) or replay.conf[m]
                    assert a.delayed==b.delayed
            causal.append(dict(input=label, check=check, examined=end-start, exact=True))
        print(day,label,"completed",flush=True)
    write(dest/"frames.csv",summaries)
    write(dest/"tracks.csv",tracks)
    write(dest/"causality.csv",causal)
    write(dest/"runtime_frames.csv",timing)
    (dest/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-begun,load_seconds=load_seconds,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
    (dest/"inputs.json").write_text(json.dumps({str(p):d29.raw.sha(p) for p in
        (source,legacy,SOURCE/day/"models.jsonl.gz",SOURCE/day/"online.npz")},indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--date",choices=d29.DAYS,required=True)
    cli.add_argument("--run-id",default="v01")
    args = cli.parse_args()
    run(OUT/args.run_id,args.date)


if __name__=="__main__":
    main()
