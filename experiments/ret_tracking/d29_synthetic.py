"""Controls for absolute mass, profiled background, and angular non-identifiability."""
import json
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from experiments.ret_tracking.d26_angular import profiles,angular_objective,optimize,OPTIMIZER_OPTIONS
from experiments.ret_tracking.d29_gaussian import candidates,choose,partition,GRID,model_residual
from experiments.ret_tracking.d28_synthetic import estimator_cases
from experiments.ret_tracking.run_d29_gaussian import State,model,METHODS
from experiments.ret_tracking.d27_volume import Frame,HOUR
from experiments.ret_tracking.d28_synthetic import SPEED,RSUN

PA=np.arange(360.,dtype=float)
R=np.arange(18.,146.)


def gaussian(center,width,amp):
    return profiles([[center,width,amp]],PA)[0]


def fixtures():
    rng=np.random.default_rng(29)
    n=gaussian(110,12,8.)
    broad=gaussian(100,65,8.)
    x=gaussian(130,98,4.)
    equal=broad*(n.sum()/broad.sum())
    cases={
      "empty":np.zeros_like(PA), "near_zero":1e-10*gaussian(80,12,10),
      "flat":np.ones_like(PA), "flat_random":1+.08*rng.uniform(-1,1,len(PA)),
      "flat_structured":1+.07*gaussian(100,25,1), "narrow":n,
      "narrow_on_background":n+.5,"weak_on_background":gaussian(110,12,.10)+1,
      "broad_strong":broad, "diffuse_weak":.06+.005*x,
      "strong_plus_weak_peaks":n+gaussian(64,7,.27)+gaussian(165,7,.24),
      "two_strong":n+gaussian(217,19,6), "strong_weak_independent":n+gaussian(222,18,.35),
      "multi_peak_event":n+gaussian(141,10,5), "nearly_all_PA":1.3+x,
      "flat_annulus":np.ones_like(PA), "flat_diffuse":np.ones_like(PA),
      "partial_annulus":.6+broad*.5, "equal_mass_narrow":n,"equal_mass_broad":equal,
      "many_individual_weak":sum(gaussian(a,7,.35) for a in range(22,360,45)),
      "PA_wrap":gaussian(358,9,8), "random_background":rng.uniform(0,.3,len(PA)),
      "isolated_transient":gaussian(82,2,.5),"stationary_inward_leakage":.14+.03*x,
    }
    for name,y in cases.items():
        scales=(1e-8,1e-4,.01,1.,100.,1e4) if name in ("flat","flat_structured","flat_annulus","flat_diffuse") else (
            (.01,.1,1.,10.) if name not in ("empty","near_zero") else (1.,))
        for v in scales:
            yield name,v,y*v


def numerical_checks(root):
    from scipy.optimize._numdiff import approx_derivative
    p=np.array([[87.,18.,1.25],[180.,9.,.45]],float)
    sz=[]
    for name,y in (("positive_B",1+gaussian(93,20,3)),("clipped_B",.01+gaussian(87,12,.02)),
                    ("near_boundary",profiles(p,PA).sum(0)+1e-5),("missing_bins",.5+gaussian(88,14,1))):
        valid=np.ones(len(PA),bool)
        if name=="missing_bins":
            valid[100:300]=False
        y,pa=y[valid],PA[valid]
        energy=y@y
        q=p.copy()
        u,b=model_residual(q,y,pa,True)
        scalar=minimize_scalar(lambda x:np.sum((u+b-x)**2)/energy,bounds=(0,2+y.max()),method="bounded",
                               options={"xatol":1e-14})
        scalar_value=min(scalar.fun,np.sum((u+b)**2)/energy)
        exact=np.sum(u*u)/energy
        fun=lambda x:angular_objective(x,y,pa,energy,True)
        fd=approx_derivative(lambda x:fun(x)[0],q.ravel(),method="3-point")
        grad_error=float(np.max(abs(fd-fun(q.ravel())[1])))
        assert grad_error<2e-7 and abs(scalar_value-exact)<2e-12
        prof,answer=optimize(q,y,pa,energy,background=True,details=True)
        def explicit(a):
            params=a[:-1].reshape(-1,3)
            v,g=angular_objective(params.ravel(),y-a[-1],pa,energy,False)
            derivative=2*np.sum(profiles(params,pa).sum(0)+a[-1]-y)/energy
            return v,np.r_[g,derivative]
        direct=minimize(explicit,np.r_[q.ravel(),b],jac=True,method="L-BFGS-B",
                         bounds=[(None,None),(1,180),(0,None)]*len(q)+[(0,None)],options=OPTIMIZER_OPTIONS)
        sz.append(dict(case=name,conditioned_background=b,scalar_gap=scalar_value-exact,
                       gradient_max_abs=grad_error,profiled_R=answer.fun,explicit_R=direct.fun,
                       profiled_success=answer.success,explicit_success=direct.success))
    pd.DataFrame(sz).to_csv(root/"optimization_checks.csv",index=False)


def sequences(root):
    t=np.arange(9)*.5
    rows=[]
    for case in ("growth_decay","wrap","annulus","near_uniform_annulus","separate_events"):
        st=State()
        last_dom={m:None for m in METHODS}
        for i,h in enumerate(t):
            r=40+8*h
            profile=gaussian(108,13,1.+5*np.exp(-.5*((i-4)/1.7)**2))
            if case=="wrap":
                profile=gaussian((352+3*i)%360,13,5.)
            if case in ("annulus","near_uniform_annulus"):
                profile=np.full(360,4.) if case=="annulus" else 4.+.25*gaussian(100,65,1.)
            if case=="separate_events" and i>=5:
                profile=gaussian(177,14,4.)
                r=39+5*(h-2.5)
            # Exactly equal angular sums by putting each PA value into one radial bin.
            e=np.zeros((len(PA),len(R)))
            e[:,int(r-R[0])]=profile
            curves={f:list(candidates(profile,PA,f==3)) for f in (2,3)}
            stock,_,_=choose(curves[2],0.)
            archive=model(stock["p"],0.,profile,PA)
            cur={}
            for m in METHODS:
                f=int(m[1])
                cut=.1 if m=="F0" else float(m.split("-")[1])
                if f<2:
                    x=archive
                    key="archived"
                else:
                    best,_,_=choose(curves[f],cut)
                    x=model(best["p"],best["b"],profile,PA)
                    key=f"F{f}K{best['k']}"
                p=x["p"]
                cur[m]=key,x["m"]>=cut,Frame(i,int(h*HOUR),p,x["w"][:,:,None]*e[None],np.ones(e.shape,bool))
            ids,decisions,_=st.update(i,int(h*HOUR),cur,True,PA,R,RSUN)
            for m in METHODS:
                _,keep,q=cur[m]
                a=ids[m]
                best=int(a[np.argmax(q.q.sum((1,2)))]) if len(a) else 0
                distinct=bool(case=="separate_events" and i==5)
                rows.append(dict(case=case,frame=i,mode=m,qualified=int(keep.sum()),dominant=best,
                    wrong_continuation=distinct and best>0 and best==last_dom[m],
                    id_change=not distinct and best>0 and last_dom[m] not in (None,0,best),
                    **{r:sum(x["mode"]==m and x["reason"]==r for x in decisions)
                       for r in ("birth","continue","ambiguous_split","ambiguous_merge")}))
                last_dom[m]=best
    pd.DataFrame(rows).to_csv(root/"synthetic_tracks.csv",index=False)


def run(root):
    tick=perf_counter()
    root.mkdir(parents=True)
    results=[]
    def evaluate(case,scale,y,pa,kind,trace=False):
        for f in (2,3):
            all_=list(candidates(y,pa,f==3,trace=trace))
            stock,_,_=choose(all_,0.)
            for cut in GRID:
                selected,versions,reason=choose(all_,cut)
                results.append(dict(case=case,scale=scale,kind=kind,mode=f"F{f}",cut=cut,k=selected["k"],
                    mass=sum(selected["mass"]),background=selected["b"],bg_mass=selected["bg_mass"],
                    bg_frac=selected["bg_mass"]/np.nansum(y) if np.nansum(y) else 0., r=selected["r"],j=selected["j"],
                    sse_energy=np.nansum(y*y),infeasible=sum(not x["feasible"] for x in versions),stop=reason))
                if f==2:
                    keep=[x for x in stock["mass"] if x>=cut and x>0]
                    results.append(dict(case=case,scale=scale,kind=kind,mode="F1",cut=cut,k=len(keep),
                                        mass=sum(keep),background=0.,bg_mass=0.,bg_frac=0.,r=stock["r"],j=stock["j"]))
            if trace:
                (root/f"{case}_F{f}_trace.json").write_text(json.dumps(dict(y=y.tolist(),pa=pa.tolist(),candidates=all_))+"\n")
    for case,scale,y in fixtures():
        evaluate(case,scale,y,PA,"ideal",case=="flat_structured" and scale==1.)
    for case,_,_,valid,e,truth,vel in estimator_cases():
        if case in ("uniform","differential","weak_outward","accidental"):
            f=len(e)-1
            y=np.where(valid[f].any(1),e[f].sum(1),np.nan)
            from experiments.ret_tracking.d28_synthetic import PA as coarse
            evaluate(case,1.,y,coarse,"RET")
    diffuse=np.full((360,len(R)),1/len(R))
    annulus=np.zeros_like(diffuse)
    annulus[:,68]=1
    np.testing.assert_array_equal(diffuse.sum(1),annulus.sum(1))
    np.savez_compressed(root/"radial_ambiguity.npz",diffuse=diffuse,annulus=annulus,pa=PA,radius=R,
                        y=annulus.sum(1))
    numerical_checks(root)
    sequences(root)
    pd.DataFrame(results).to_csv(root/"controls.csv",index=False)
    (root/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tick))+"\n")
