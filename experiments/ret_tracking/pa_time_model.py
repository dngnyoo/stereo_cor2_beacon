"""Nonnegative retrospective models of an absolute PA–Time projection."""
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

MODELS = ("M1", "M2", "M3")
COUNTS = (1, 2, 3, 4)


def angular(center, width, pa):
    x = (pa[None,:]-center[:,None]+180)%360-180
    g = np.exp(-.5*(x/width[:,None])**2)
    return g, g*x/width[:,None]**2, g*x*x/width[:,None]**3


def fields(params, hours, pa, model):
    profile, dm, dw = angular(params[:,0],params[:,1],pa)
    if model=="M3":
        amplitude = params[:,2:]
        return amplitude[:,:,None]*profile[:,None,:], (profile,dm,dw,amplitude)
    u = hours[None,:]-params[:,3,None]
    rise = u < 0
    tau = np.where(rise,params[:,4,None],params[:,-1,None])
    envelope = np.exp(-.5*(u/tau)**2)
    amplitude = params[:,2,None]*envelope
    return amplitude[:,:,None]*profile[:,None,:], (profile,dm,dw,amplitude,u,rise,tau,envelope)


def evaluate(flat, hours, pa, model, obs, valid, k):
    params = flat.reshape(k,-1)
    maps, derivatives = fields(params,hours,pa,model)
    residual = np.where(valid,maps.sum(axis=0)-obs,0)
    profile,dm,dw,amplitude,*extras = derivatives
    a_gradient = 2*residual@profile.T
    gradient = np.empty_like(params)
    gradient[:,0] = 2*np.sum((residual@dm.T).T*amplitude,axis=1)
    gradient[:,1] = 2*np.sum((residual@dw.T).T*amplitude,axis=1)
    if model=="M3":
        gradient[:,2:] = a_gradient.T
    else:
        u,rise,tau,envelope = extras
        grad = a_gradient.T
        gradient[:,2] = np.sum(grad*envelope,axis=1)
        gradient[:,3] = np.sum(grad*amplitude*u/tau**2,axis=1)
        spread = grad*amplitude*u*u/tau**3
        gradient[:,4] = np.sum(spread if model=="M1" else spread*rise,axis=1)
        if model=="M2":
            gradient[:,5] = np.sum(spread*~rise,axis=1)
    return np.sum(residual**2),gradient.ravel()


def fit(obs, valid, hours, pa, model, k, seed, initial=None):
    """Optimize joint SSE; a single global conditioning factor is inverted on output."""
    scale = max(float(obs[valid].max(initial=0)),1e-12)
    target = np.where(valid,obs/scale,0)
    duration = max(float(hours[-1]-hours[0]),.5)
    cadence = np.median(np.diff(hours)) if len(hours)>1 else .5
    tb = (max(cadence/4,.025),max(duration*2,1.))
    bounds = [(None,None),(1.,180.)]
    bounds += [(0.,None)]*len(hours) if model=="M3" else [(0.,None),(hours[0],hours[-1]),tb]
    if model=="M2":
        bounds.append(tb)
    rng = np.random.default_rng(seed)
    if initial is None:
        remaining = target.copy()
        start = []
        for _ in range(k):
            weight = remaining.ravel()**2
            best = int(np.argmax(weight))
            if seed and weight.sum():
                best = rng.choice(len(weight),p=weight/weight.sum())
            t,a = np.unravel_index(best,target.shape)
            width = 20. if not seed else rng.uniform(14,35)
            sigma = np.clip(duration/8,*tb)
            amp = target[t,a]
            row = [float(pa[a]),width,amp,float(hours[t]),sigma]
            remaining = np.maximum(remaining-fields(np.array([row]),hours,pa,"M1")[0][0],0)
            if model=="M2":
                row += [sigma]
            elif model=="M3":
                profile = angular(np.array(row[:1]),np.array(row[1:2]),pa)[0][0]
                amp_t = (target@profile)/np.maximum(valid@profile**2,1e-20)
                row = row[:2]+(amp_t/k).tolist()
            start.append(row)
    else:
        start = np.array(initial,copy=True)
        start[:,2:] /= scale if model=="M3" else 1
        if model!="M3":
            start[:,2] /= scale
    result = minimize(evaluate,np.ravel(start),args=(hours,pa,model,target,valid,k),jac=True,
                      method="L-BFGS-B",bounds=bounds*k,options={"maxiter":320,"ftol":1e-9,"gtol":1e-6})
    parameters = result.x.reshape(k,-1)
    parameters[:,0] %= 360
    if model=="M3":
        parameters[:,2:] *= scale
    else:
        parameters[:,2] *= scale
    return parameters, result


def match_stability(best, other):
    a,b = best.reshape(len(best),-1),other.reshape(len(other),-1)
    denom = np.linalg.norm(a,axis=1)[:,None]*np.linalg.norm(b,axis=1)[None,:]
    sim = np.divide(a@b.T,denom,out=np.zeros_like(denom),where=denom>0)
    i,j = linear_sum_assignment(-sim)
    return float(sim[i,j].mean())


def overlap(maps):
    pairs = [np.minimum(a,b).sum()/max(np.maximum(a,b).sum(),1e-20)
             for a,b in combinations(maps,2)]
    return max(pairs,default=0.)


def fractions(models, projection, valid, method):
    total = models.sum(axis=0)
    supported = valid & (projection>0) & (total>(1e-12 if method=="O1" else 0))
    denominator = total if method=="O1" else np.maximum(total,projection)
    weights = np.divide(models,denominator[None],out=np.zeros_like(models),where=supported[None])
    residual = np.clip(1-weights.sum(axis=0),0,1)
    return weights,residual
