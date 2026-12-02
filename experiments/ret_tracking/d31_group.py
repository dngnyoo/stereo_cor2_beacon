"""Group-first controls and numerical audit of the preserved D30 search."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from experiments.ret_tracking.d27_volume import Frame, shape_matrix
from experiments.ret_tracking.d30_ridge import ANGULAR, RESET, WINDOW, RidgeTracker, Sequence, Witness, search
from experiments.ret_tracking.d31_global import discovery


def as_frame(o):
    return Frame(o.frame,o.utc,o.params[None],o.field[None],o.valid)


@dataclass
class Expanded(RidgeTracker):
    score: str = "S0"

    def update(self,f,available):
        expired=[]
        reset=not available or self.previous is not None and f.utc-self.previous>RESET
        self.previous=f.utc
        for group,seq in list(self.live.items()):
            if reset or f.utc-seq.members[-1].utc>RESET:
                expired.append(group)
                del self.live[group]
            else:
                seq.members=[o for o in seq.members if f.utc-o.utc<=WINDOW]
        ids=np.zeros(len(f.params),np.int32)
        if not available:
            return ids,[],[],expired
        objects=[Witness(f.idx,f.utc,j,p,f.q[j],f.valid) for j,p in enumerate(f.params)]
        claims=[]
        audits=[]
        for o in objects:
            proposals={}
            for g,seq in self.live.items():
                matched=shape_matrix(np.array([x.params for x in seq.members]),o.params[None],self.pa)[:,0]
                if matched[-1]<ANGULAR:
                    continue
                earlier=[as_frame(x) for x,m in zip(seq.members,matched) if m>=ANGULAR]
                fits,_,_=discovery([*earlier,as_frame(o)],self.pa,self.radius,self.speeds,self.rsun,
                                   score=self.score,width=self.width,angular_width=o.params[1])
                if not fits:
                    continue
                fit=fits[0]
                audits.append(dict(group=g,component=o.component,**fit))
                if seq.published and fit["n"]<min(len(seq.members)+1,self.minimum):
                    continue
                frame_to_component={x.frame:x.component for x in seq.members}
                frame_to_component[o.frame]=o.component
                fit["members"]=[(k,frame_to_component[k]) for k,_ in fit["members"]]
                proposals[g]=fit
            claims.append(proposals)
        counts=Counter(g for proposal in claims for g in proposal)
        rows=[]
        for o,proposal in zip(objects,claims):
            if not proposal:
                g=self.next_group
                self.next_group+=1
                self.live[g]=Sequence([o],first=o.utc)
                rows.append(dict(component=o.component,group=g,state="pending",track=0,support=1,fit=None))
                continue
            g=next(iter(proposal))
            if len(proposal)>1 or counts[g]>1:
                rows.append(dict(component=o.component,group=0,state="ambiguous",track=0,support=0,fit=None))
                continue
            seq=self.live[g]
            fit=proposal[g]
            seq.members.append(o)
            state="continue" if seq.published else "pending"
            if not seq.published and fit["n"]>=self.minimum:
                seq.published=self.next_id
                self.next_id+=1
                seq.confirmation=o.utc
                state="confirm"
                for key in fit["members"]:
                    self.delayed[key]=seq.published
            ids[o.component]=seq.published
            if seq.published:
                self.delayed[o.key]=seq.published
            rows.append(dict(component=o.component,group=g,state=state,track=seq.published,
                             support=fit["n"],fit=fit))
        return ids,rows,audits,expired


def audit(old,f):
    rows=[]
    for j,p in enumerate(f.params):
        obj=Witness(f.idx,f.utc,j,p,f.q[j],f.valid)
        for g,seq in old.live.items():
            overlap=shape_matrix(seq.members[-1].params[None],p[None],old.pa)[0,0]
            if f.utc-seq.members[-1].utc>RESET:
                why,fit="expired_75min",None
            elif overlap<ANGULAR:
                why,fit="angular_overlap_below_.25",None
            else:
                fit=search(seq.members,obj,old.pa,old.radius,old.speeds,old.rsun,
                           representative=False,width=1,support=.025)
                required=min(len(seq.members)+1,3) if seq.published else 2
                if fit is None:
                    why="no_outward_line_with_two_witnesses_and_one_bin_displacement"
                elif not fit["outward_preferred"]:
                    why="stationary_or_inward_dominates"
                elif fit["n"]<required:
                    why="insufficient_distinct_witnesses"
                else:
                    why="passes_pair_proposal_before_conflict"
            rows.append(dict(frame=f.idx,component=j,group=g,previous_track=seq.published,
                             angular=float(overlap),reason=why,fit=fit))
    return rows
