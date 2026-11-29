"""Small controlled reuse of D2-H shapes, with known patch membership."""

import numpy as np
import pandas as pd

from experiments.ret_tracking.d2h_curved_gaussian import loss
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling, patch_scores
from experiments.ret_tracking.d2j_whole_cme_h2 import (
    BASE, aggregate_components, fit_domains, fit_layout, patch_ownership, reference_layout, spectrum,
)
from experiments.ret_tracking.run_d2h_synthetic_validation import _grid, controlled_cases
from experiments.ret_tracking.run_d2j_whole_cme_h2 import METHODS, OUT, VARIANTS


def run():
    folder = OUT / "synthetic"
    folder.mkdir(parents=True, exist_ok=True)
    radius,*_ = _grid()
    sampler = PatchSampling((256,256),127.5,127.5,radius)
    cases = {c["id"]:c for c in controlled_cases()}
    plan = [
        ("curved_outer","H-arc",[0],[],False),
        ("outer_trailing","H-outer_trailing",[0,1],[1],False),
        ("multipeak_one_event","H-multi_peak",[0,1],[],False),
        ("internal_velocity_modes","H-outer_trailing",[0,1],[1],True),
        ("independent_neighbors","H-neighbors",[0],[],False),
        ("weak_independent","H-weak",[0],[],False),
        ("independent_PA_overlap","H-outer_trailing",[0],[],False),
    ]
    rows = []
    y,x = np.indices((64,64))
    for name,key,reference,trailing,multi_velocity in plan:
        case = cases[key]
        truth,valid = case["truth"],case["val"]
        q = truth[::-1].transpose(1,2,0) if multi_velocity else None
        obs = q.max(axis=2) if multi_velocity else case["obs"]
        seeds = list(zip(case["pa"],case["r"]))
        competitors,domains = fit_domains(seeds,reference,valid,radius)
        others = [i for i in range(len(seeds)) if i not in reference]
        assert set(competitors) <= set(others)
        # Synthetic detector footprint only: a patch intersects a truth 1-sigma lobe.
        # Label by dominant mean truth contribution. Real detection is never altered.
        support = sampler.support(valid,np.ones((256,256),bool))
        sigma_lobes = truth >= np.exp(-.5)*truth.max(axis=(1,2))[:,None,None]
        signal,_ = patch_scores(sampler.sample(truth),support,y.ravel(),x.ravel())
        eligible,_ = patch_scores(sampler.sample(sigma_lobes.astype(float)),support,y.ravel(),x.ravel())
        detected = (eligible.max(axis=0)>0).reshape(64,64)
        physical = signal.argmax(axis=0).reshape(64,64)
        event_truth = np.isin(physical,reference) if len(truth)>1 else np.ones_like(detected)
        for variant in VARIANTS:
            groups = reference_layout(reference,trailing,variant)
            fit,maps = fit_layout(obs,domains[BASE],radius,seeds,groups+[[i] for i in others])
            model = maps if variant=="J0" else aggregate_components(maps,len(groups))
            event_count = len(groups) if variant=="J0" else 1
            for method in METHODS:
                ids = np.arange(1,len(model)+1)
                grid,values,residual,_ = patch_ownership(obs,model,valid,sampler,support,detected,ids,method=="normalized")
                event = (grid>0)&(grid<=event_count)
                record = dict(case=name, variant=variant, method=method,
                              **loss(obs,maps.sum(axis=0),domains[BASE]),sigma_r_px=str(fit.params[:len(groups),4].tolist()),
                              event_true_patches=int((detected&event_truth).sum()),event_kept=int((event&event_truth).sum()),
                              trailing_true=int((detected&np.isin(physical,trailing)).sum()),
                              trailing_kept=int((event&np.isin(physical,trailing)).sum()),
                              independent_absorbed=int((event&~event_truth).sum()),
                              explained_mass=float(values.sum()),residual_mass=float(residual.sum()))
                if multi_velocity:
                    v = spectrum(values[:event_count].sum(axis=0),obs,q)
                    record.update(spec_240=v[0],spec_520=v[1])
                rows.append(record)
    pd.DataFrame(rows).to_csv(folder/"controlled_cases.csv",index=False)


if __name__ == "__main__":
    run()
