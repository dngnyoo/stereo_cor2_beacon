"""Nested loss sweeps on original absolute PA–Time evidence."""
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment, minimize

from experiments.ret_tracking.pa_time_model import fields, match_stability

LOSSES = ("L0","L1","L2","L3")


def transform(x, loss):
    return np.sqrt(x) if loss=="L2" else np.log1p(x) if loss=="L3" else x


def objective(y,f,loss):
    delta = transform(f,loss)-transform(y,loss)
    return np.abs(delta).sum() if loss=="L1" else np.dot(delta.ravel(),delta.ravel())


def value_gradient(y, f, loss):
    r = transform(f,loss)-transform(y,loss)
    if loss=="L1":
        return np.abs(r).sum(), np.sign(r)
    if loss=="L2":
        # At floating-point underflow only, regularize the singular derivative.
        grad = r / np.sqrt(np.maximum(f,np.finfo(np.float64).tiny))
    elif loss=="L3":
        grad = 2*r/(1+f)
    else:
        grad=2*r
    return np.dot(r,r),grad


def problem(flat, y, mask, hours, pa, model, loss, scale, energy):
    params=flat.reshape(-1,5 if model=="M1" else 6).copy()
    params[:,2]*=scale
    maps,d=fields(params,hours,pa,model)
    f=maps.sum(0)
    value, gradient=value_gradient(y[mask],f[mask],loss)
    g=np.zeros_like(y)
    g[mask]=gradient
    profile,dm,dw,amp,u,rise,tau,envelope=d
    ga=(g@profile.T).T
    grad=np.column_stack((np.sum((g@dm.T).T*amp,axis=1),
        np.sum((g@dw.T).T*amp,axis=1),scale*np.sum(ga*envelope,axis=1),
        np.sum(ga*amp*u/tau**2,axis=1),np.sum(ga*amp*u*u/tau**3*(rise if model=="M2" else 1),axis=1)))
    if model=="M2":
        grad=np.column_stack((grad,np.sum(ga*amp*u*u/tau**3*~rise,axis=1)))
    return value/energy,grad.ravel()/energy


def optimize(p,y,mask,h,pa,model,loss,iterations):
    scale=max(y[mask].max(initial=0),1e-12)
    energy=max(objective(y[mask],np.zeros(mask.sum()),loss),1e-30)
    duration=max(float(h[-1]-h[0]),.5)
    cadence=np.median(np.diff(h)) if len(h)>1 else .5
    width=(max(cadence/4,.025),max(duration*2,1.))
    bounds=[(None,None),(1.,180.),(0,None),(h[0],h[-1]),width]+([width] if model=="M2" else [])
    q=p.copy()
    q[:,2]/=scale
    res=minimize(problem,q.ravel(),args=(y,mask,h,pa,model,loss,scale,energy),jac=True,
                 bounds=bounds*len(p),method="L-BFGS-B",options={"maxiter":iterations,"ftol":2e-8,"gtol":1e-6})
    out=res.x.reshape(p.shape).copy()
    out[:,0]%=360
    out[:,2]*=scale
    return out,res


def penalty_path(values):
    """Exact lower envelope of normalized loss + lambda * requested K."""
    path=[]
    for k,v in enumerate(values):
        lo=max([0.,*((v-values[j])/(j-k) for j in range(k+1,len(values)))])
        hi=min([(values[j]-v)/(k-j) for j in range(k)] or [np.inf])
        if hi>=lo:
            path.append((k,lo,hi))
    return path


def sweep(obs, support, h, pa, model, loss, kmax=8, archived=None, iterations=145, alternatives=True):
    n=5 if model=="M1" else 6
    y=np.where(support,obs,0).astype(float)
    h=np.asarray(h)
    keep=[np.empty((0,n))]
    current=np.zeros_like(y)
    losses=[objective(y[support],current[support],loss)]
    history=[]
    additions=[]
    for k in range(1,kmax+1):
        old=keep[-1]
        raw=y-current
        trans=transform(y,loss)-transform(current,loss)
        warm=np.r_[float(pa[0]),22.,0.,h[0],.5] if model=="M1" else np.r_[float(pa[0]),22.,0.,h[0],.5,.5]
        best=np.vstack((old,warm))
        best_value=losses[-1]
        best_name="embedded"
        best_peak=None
        best_trial=None
        candidates=[]
        if np.any(support & (raw>0)):
            for name,residual in (("raw",raw),("transformed",trans),("alternative",trans)):
                if name=="alternative" and not alternatives:
                    continue
                r=np.where(support,residual,-np.inf)
                peak=(r>0)&(r==maximum_filter(r,size=(3,5),mode=("nearest","wrap")))
                cells=np.flatnonzero(peak)
                if not len(cells):
                    continue
                if name=="alternative":
                    w=r.flat[cells]
                    pick=np.random.default_rng(173+k).choice(cells,p=w/w.sum())
                else:
                    pick=cells[np.argmax(r.flat[cells])]
                t,a=np.unravel_index(pick,r.shape)
                sigma=max((h[-1]-h[0])/8,.5)
                row=[pa[a],22.,max(raw[t,a],0),h[t],sigma]+([sigma] if model=="M2" else [])
                candidates.append((name,np.vstack((old,row)),(t,a,float(raw[t,a]),float(trans[t,a]))))
        if archived is not None and k in archived:
            candidates.extend((f"D18_{i}",p,None) for i,p in enumerate(archived[k]))
        cached={}
        for name,start,peak in candidates:
            key=start.tobytes()
            if key not in cached:
                cached[key]=optimize(start,y,support,h,pa,model,loss,iterations)
            p,res=cached[key]
            initial=objective(y[support],fields(start,h,pa,model)[0].sum(0)[support],loss)
            final=objective(y[support],fields(p,h,pa,model)[0].sum(0)[support],loss)
            history.append(dict(k=k,initialization=name,initial=initial,final=final,converged=bool(res.success),
                iterations=int(res.nit),evaluations=int(res.nfev),gradient_inf=float(np.max(np.abs(res.jac))),
                message=str(res.message),peak=peak))
            if final<best_value:
                best,best_value,best_name,best_peak,best_trial=p,final,name,peak,res
        maps=fields(best,h,pa,model)[0]
        current=maps.sum(0)
        changes=[]
        if len(old):
            start_maps=fields(old,h,pa,model)[0][:,support]
            new_maps=maps[:,support]
            norm=np.linalg.norm(start_maps,axis=1)[:,None]*np.linalg.norm(new_maps,axis=1)
            sim=np.divide(start_maps@new_maps.T,norm,out=np.zeros_like(norm),where=norm>0)
            i,j=linear_sum_assignment(-sim)
            for a,b in zip(i,j):
                diff=best[b]-old[a]
                diff[0]=(diff[0]+180)%360-180
                changes.append((int(a+1),int(b+1),float(sim[a,b]),diff.tolist()))
            new_index=next(iter(set(range(k))-set(j)))
        else:
            new_index=0
        additions.append(dict(k=k,initialization=best_name,peak=best_peak,fit_new=best[new_index].tolist(),
            previous_changes=changes,best_feasible=best_value,fallback=best_name=="embedded",
            converged=bool(best_trial.success) if best_trial is not None else False))
        assert best_value<=losses[-1]
        keep.append(best)
        losses.append(best_value)
    return keep,np.array(losses),history,additions
