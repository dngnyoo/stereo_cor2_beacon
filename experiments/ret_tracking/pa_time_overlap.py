"""D19-style nested feasible search with valid-support overlap regularization."""
from itertools import combinations

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize

from experiments.ret_tracking.pa_time_model import fields

LAMBDAS = (0., .0001, .0003, .001, .003, .01, .03, .1, .3, 1.)
BUDGET = 110


def overlap(g, mass, kind, smooth=0., derivative=True):
    """Value and derivative on (component, valid sample) arrays."""
    gradient = np.zeros_like(g) if derivative else None
    if kind=="min":
        value = 0.
        for i,j in combinations(range(len(g)),2):
            a,b=g[i],g[j]
            if smooth:
                u,v=a+b,a-b
                hu,hv=np.hypot(u,smooth),np.hypot(v,smooth)
                value += (.5*(hu-hv)).sum()
                if derivative:
                    gradient[i] += .5*(u/hu-v/hv)
                    gradient[j] += .5*(u/hu+v/hv)
            else:
                value += np.minimum(a,b).sum()
                if derivative:
                    less,more=a<b,a>b
                    tie=.5*(a==b)
                    gradient[i] += less+tie
                    gradient[j] += more+tie
        return value/mass, gradient/mass if derivative else None
    if not len(g):
        return 0.,gradient
    peak = g.max(axis=1,initial=0)
    # Scale first so positive subnormal amplitudes do not lose shape norm.
    shape = np.divide(g,peak[:,None],out=np.zeros_like(g),where=peak[:,None]>0)
    norm = np.linalg.norm(shape,axis=1)
    unit = np.divide(shape,norm[:,None],out=np.zeros_like(g),where=norm[:,None]>0)
    cosine = unit@unit.T
    np.fill_diagonal(cosine,0.)
    value = np.triu(cosine,1).sum()
    if derivative:
        change = unit.sum(axis=0)-unit-cosine.sum(axis=1)[:,None]*unit
        usable = norm>0
        gradient[usable] = change[usable]/norm[usable,None]/peak[usable,None]
    return value,gradient


def measures(g, y, kind, lam):
    err=y-g.sum(0)
    energy=np.dot(y,y)
    r=float(np.dot(err,err)/energy) if energy else 0.
    p=overlap(g,max(y.sum(),1e-30),kind,derivative=False)[0]
    return r,p,r+lam*p


def objective(q, y, mask, h, pa, model, kind, lam, scale, smooth):
    params=q.reshape(-1,5 if model=="M1" else 6)
    maps,d=fields(params,h,pa,model)
    target=y[mask]
    active_maps=maps[:,mask]
    e=active_maps.sum(0)-target
    energy=max(np.dot(target,target),1e-30)
    value=np.dot(e,e)/energy
    gradients=np.zeros_like(maps)
    delta=2*e/energy
    if lam:
        if kind=="cos":
            # Shape derivative from unit-amplitude maps. Amplitude derivative is zero
            # throughout each active set; exact-zero activations are discrete trials.
            shapes=params.copy()
            shapes[:,2]=(params[:,2]>0)
            unit=fields(shapes,h,pa,model)[0][:,mask]
            penalty,g=overlap(unit,1.,"cos")
            gradients[:,mask]=delta
            shape_grad=np.zeros_like(maps)
            shape_grad[:,mask]=g
        else:
            penalty,g=overlap(active_maps,max(target.sum(),1e-30),"min",smooth)
            gradients[:,mask]=delta+lam*g
            shape_grad=None
        value+=lam*penalty
    else:
        gradients[:,mask]=delta
        shape_grad=None
    profile,dm,dw,amp,u,rise,tau,envelope=d

    def backprop(g, amplitude):
        ga=np.einsum("kta,ka->kt",g,profile,optimize=False)
        center=np.einsum("kta,ka->kt",g,dm,optimize=False)
        width=np.einsum("kta,ka->kt",g,dw,optimize=False)
        spread=ga*amplitude*u*u/tau**3
        cols=[np.sum(center*amplitude,axis=1),np.sum(width*amplitude,axis=1),
              np.sum(ga*envelope,axis=1),np.sum(ga*amplitude*u/tau**2,axis=1),
              np.sum(spread*(rise if model=="M2" else 1),axis=1)]
        if model=="M2":
            cols.append(np.sum(spread*~rise,axis=1))
        return np.column_stack(cols)

    ans=backprop(gradients,amp)
    if shape_grad is not None:
        penalty_grad=backprop(shape_grad,envelope)
        penalty_grad[:,2]=0.
        ans+=lam*penalty_grad
    return value,ans.ravel()


def parameter_bounds(h, model="M1"):
    duration=max(float(h[-1]-h[0]),.5)
    cadence=np.median(np.diff(h)) if len(h)>1 else .5
    width=(max(cadence/4,.025),max(duration*2,1.))
    return [(None,None),(1.,180.),(0.,None),(h[0],h[-1]),width]+([width] if model=="M2" else [])


def optimize(p,y,mask,h,pa,model,kind,lam,budget=BUDGET,smooth=0.):
    scale=max(y[mask].max(initial=0),1e-12)
    scaled=y/scale
    bounds=parameter_bounds(h,model)
    enabled=(p[:,2]>0) if kind=="cos" and lam else np.ones(len(p),bool)
    if not enabled.any():
        return p.copy(),None
    q=p[enabled].copy()
    q[:,2]/=scale
    res=minimize(objective,q.ravel(),args=(scaled,mask,h,pa,model,kind,lam,scale,smooth),
        jac=True,bounds=bounds*len(q),method="L-BFGS-B",
        options={"maxiter":budget,"ftol":2e-8,"gtol":1e-6})
    out=p.copy()
    trial=res.x.reshape(q.shape).copy()
    trial[:,2]*=scale
    trial[:,0]%=360
    out[enabled]=trial
    return out,res


def search(y,mask,h,pa,model,kind,lam,prior=None,neighbor=None,kmax=8,budget=BUDGET):
    n=5 if model=="M1" else 6
    y=np.where(mask,y,0).astype(float)
    previous=np.empty((0,n))
    zero=measures(np.empty((0,int(mask.sum()))),y[mask],kind,lam)
    rows=[dict(k=0,r=zero[0],p=zero[1],j=zero[2],method="zero",converged=False,active=0)]
    params=[previous]
    history=[]
    sigma=max((h[-1]-h[0])/8,.5)
    for k in range(1,kmax+1):
        current=fields(previous,h,pa,model)[0].sum(0)
        r=np.where(mask,y-current,-np.inf)
        peak=(r>0)&(r==maximum_filter(r,size=(3,5),mode=("nearest","wrap")))
        warm=np.array([pa[0],22.,0.,h[0],sigma]+([sigma] if model=="M2" else []),float)
        embedded=np.vstack((previous,warm))
        candidates=[("embedded",embedded,None)]
        if peak.any():
            q,a=np.unravel_index(np.argmax(np.where(peak,r,-np.inf)),r.shape)
            row=warm.copy()
            row[[0,2,3]]=(pa[a],r[q,a],h[q])
            candidates.append(("residual",np.vstack((previous,row)),(int(q),int(a))))
        if prior is not None:
            candidates.append(("D19",prior[k],None))
        if neighbor is not None:
            candidates.append(("neighbor",neighbor[k],None))
        best=embedded
        value=measures(fields(best,h,pa,model)[0][:,mask],y[mask],kind,lam)
        category,success="embedded",False
        visited=set()
        for name,p,pick in candidates:
            key=p.tobytes()
            if key in visited:
                continue
            visited.add(key)
            initial=measures(fields(p,h,pa,model)[0][:,mask],y[mask],kind,lam)
            if not np.any(p[:,2]) and (kind=="cos" or not np.any(y[mask])):
                continue
            q,res=optimize(p,y,mask,h,pa,model,kind,lam,budget)
            for method,out,ok in ((name+"_initial",p,False),(name,q,bool(res is not None and res.success))):
                mapped=fields(out,h,pa,model)[0][:,mask]
                trial=measures(mapped,y[mask],kind,lam)
                if np.isfinite(trial[2]) and trial[2]<value[2]:
                    best,value,category,success=out,trial,method,ok
            history.append(dict(k=k,start=name,initial_j=initial[2],final_j=trial[2],
                convergence=bool(res is not None and res.success),nit=int(res.nit) if res is not None else 0,
                nfev=int(res.nfev) if res is not None else 0,
                gradient_inf=float(np.max(abs(res.jac))) if res is not None else None,
                message=str(res.message) if res is not None else "empty active set",peak=pick))
        if lam and kind=="cos":
            # Explicit exact-zero removal, evaluated under the discontinuous objective.
            for c in np.flatnonzero(best[:,2]>0):
                candidate=best.copy()
                candidate[c,2]=0.
                trial=measures(fields(candidate,h,pa,model)[0][:,mask],y[mask],kind,lam)
                if trial[2]<value[2]:
                    best,value,category,success=candidate,trial,f"remove_{c+1}",False
        assert value[2] <= rows[-1]["j"]+1e-13
        previous=best
        params.append(best)
        rows.append(dict(k=k,r=value[0],p=value[1],j=value[2],method=category,converged=success,
                         active=int((best[:,2]>0).sum())))
    return params,rows,history
