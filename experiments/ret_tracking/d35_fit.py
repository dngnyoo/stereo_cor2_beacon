"""Joint circular PA Gaussian fit with explicitly differentiated overlap terms."""
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from experiments.ret_tracking.d26_angular import (angular,angular_objective,profiles,WIDTH,OPTIMIZER_OPTIONS,
                                                    residual_peak,ALPHA,TOL)
from experiments.ret_tracking.d29_gaussian import candidates,model_residual,audit,BUDGET
from experiments.ret_tracking.pa_time_overlap import overlap

METHODS=("O1","O2","O3")
LAMBDAS=(.003,.01,.03,.1)


def overlap_terms(g,y,kind,derivative=True):
    if len(g)<2 or not y.sum():
        return [],np.zeros_like(g)
    terms=[]
    grad=np.zeros_like(g)
    mass=g.sum(1)
    if kind=="O1":
        value,grad=overlap(g,float(y.sum()),"min",derivative=derivative)
        terms=[float(np.minimum(g[i],g[j]).sum()/y.sum()) for i,j in combinations(range(len(g)),2)]
        return terms,grad
    if kind=="O2":
        value,grad=overlap(g,1.,"cos",derivative=derivative)
        peak=g.max(1)
        u=np.divide(g,peak[:,None],out=np.zeros_like(g),where=peak[:,None]>0)
        norm=np.linalg.norm(u,axis=1)
        unit=np.divide(u,norm[:,None],out=np.zeros_like(g),where=norm[:,None]>0)
        return [float(unit[i]@unit[j]) for i,j in combinations(range(len(g)),2)],grad
    for i,j in combinations(range(len(g)),2):
        a,b=g[i],g[j]
        den=min(mass[i],mass[j])
        p=float(np.minimum(a,b).sum()/den) if den>0 else 0.
        terms.append(p)
        if derivative and den>0:
            ties=.5*(a==b)
            ma=.5 if mass[i]==mass[j] else float(mass[i]<mass[j])
            grad[i]+=((a<b)+ties-p*ma)/den
            grad[j]+=((b<a)+ties-p*(1.-ma))/den
    return terms,grad


def objective(flat,y,pa,energy,kind,lam):
    value,grad=angular_objective(flat,y,pa,energy,True)
    if not lam or len(flat)<6:
        return value,grad
    p=flat.reshape(-1,3)
    s,dp,dw=angular(p[:,0],p[:,1],pa)
    if kind=="O2":
        # Cosine is shape-only inside each positive-amplitude active set.
        enabled=p[:,2]>0
        terms,d=overlap_terms(s*enabled[:,None],y,kind)
        penalty_grad=np.column_stack(((dp*d).sum(1),(dw*d).sum(1),np.zeros(len(p))))
    else:
        terms,d=overlap_terms(s*p[:,2,None],y,kind)
        penalty_grad=np.column_stack(((dp*d).sum(1)*p[:,2],(dw*d).sum(1)*p[:,2],(s*d).sum(1)))
    return value+lam*sum(terms),grad+lam*penalty_grad.ravel()


def fit(obs,pa,kind,lam,cut=100.,full=False):
    valid=np.isfinite(obs)
    y=obs[valid].astype(float)
    angles=pa[valid]
    scale=y.max(initial=0) or 1.
    y/=scale
    energy=y@y
    if not lam:
        from experiments.ret_tracking.d29_gaussian import choose
        path=list(candidates(obs,pa,True))
        a,seq,reason=choose(path,cut)
        return a,path,seq,reason
    path=[]; choices=[]; previous=np.empty((0,3))
    best=None; misses=0
    reason="budget_limit"
    a2_best=None
    def terms(p):
        return overlap_terms(profiles(p,angles),y,kind,False)[0]
    def metric(p):
        z,b=model_residual(p,y,angles,True)
        r=float(z@z/energy) if energy else 0.
        p0=terms(p)
        return r+lam*sum(p0),r,b,p0
    for k in range(BUDGET+1):
        starts=[]
        p=previous
        if k:
            p=np.vstack((previous,[pa[0],22.,0.]))
            starts.append(("embedded",p))
            resid=np.full(len(pa),-np.inf)
            resid[valid]=model_residual(previous,y,angles,True)[0]
            j=residual_peak(resid[None])
            if j is not None:
                p1=np.vstack((previous,[pa[j[1]],22.,resid[j[1]]]))
                starts.append(("residual",p1))
        result=metric(p)
        solver=[]
        for name,seed in starts:
            if not energy:
                break
            q0=metric(seed)
            if q0[0]<result[0]:
                p,result=seed,q0
            enabled=np.ones(k,bool)
            if kind=="O2":
                enabled=seed[:,2]>0
            if not enabled.any():
                continue
            start=perf_counter()
            res=minimize(objective,seed[enabled].ravel(),args=(y,angles,energy,kind,lam),
                         method="L-BFGS-B",jac=True,bounds=[(None,None),WIDTH,(0.,None)]*int(enabled.sum()),
                         options=OPTIMIZER_OPTIONS)
            out=seed.copy()
            out[enabled]=res.x.reshape(-1,3)
            out[:,0]%=360.
            score=metric(out)
            solver.append(dict(start=name,params=(seed*[1,1,scale]).tolist(),iterations=int(res.nit),
                nfev=int(res.nfev),success=bool(res.success),status=int(res.status),seconds=perf_counter()-start))
            if np.isfinite(score[0]) and score[0]<result[0]:
                p,result=out,score
        previous=p
        score,r,b,pairs=result
        qty=p*[1,1,scale]
        _,_,_,mass,bgm,un=audit(qty,b*scale,obs,pa)
        active=int((qty[:,2]>0).sum())
        feasible=active==k and all(m>=cut for m in mass)
        row=dict(k=k,p=qty.tolist(),b=b*scale,r=r,j=score+ALPHA*k,active=active,mass=mass.tolist(),
                 bg_mass=bgm,unexplained=un,pair_terms=pairs,penalty=sum(pairs),weighted=lam*sum(pairs),
                 count_penalty=ALPHA*k,feasible=feasible,optimizer=solver,
                 delta_j=(score+ALPHA*k)-path[-1]["j"] if path else None)
        path.append(row)
        if feasible and (best is None or row["j"]<best["j"]-TOL):
            best=row
            misses=0
        else:
            misses+=1
        if a2_best is None:
            choices.append(dict(k=k,feasible=feasible,j=row["j"]))
            if misses>=2:
                a2_best=best
                reason="two_non_improvements"
                if not full:
                    break
    if a2_best is None:
        a2_best=best
    return a2_best,path,choices,reason
