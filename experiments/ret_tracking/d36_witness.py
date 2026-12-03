"""Archive actual C2 witness choices and reservation states by target sector."""
from pathlib import Path
import sys

from experiments.ret_tracking.d33_inputs import records
from experiments.ret_tracking.run_d31 import write


def run(root):
    loc = root/"20101212"
    fit = {(r["mode"],r["frame"]):r for r in records(loc/"fitting/models.jsonl.gz")}
    trail = records(loc/"tracking/decisions.jsonl.gz")
    frames = {a["frame"]:a["pair"] for a in trail}
    reserve = {}
    out = []
    for a in trail:
        m,i,pair = a["mode"],a["frame"],a["pair"]
        row = fit[m,i]["model"]
        pars = [p for p,k in zip(row["parameters"],row["keep"]) if k]
        if 30 <= pair <= 50:
            for rank,h in enumerate(a["hypotheses"]):
                j = h["members"][-1][1]
                if j>=len(pars) or not 20 <= pars[j][0] <= 80:
                    continue
                before = [reserve.get((m,f,c),0) for f,c in h["members"]]
                out.append(dict(mode=m,pair=pair,rank=rank,cpa=pars[j][0],decision=h["decision"],
                    pairs=[frames[f] for f,_ in h["members"]],reserved=before,
                    unreserved=sum(t==0 for t in before),velocity=h["velocity"],s2=h["score"]))
        for ob in a["objects"]:
            if ob["state"] == "continue":
                reserve[m,i,ob["component"]] = ob["track"]
            elif ob["state"] == "confirm":
                for f,c in ob["fit"]["members"]:
                    reserve[m,f,c] = ob["track"]
    write(loc/"diagnostics"/"actual_target_witnesses.csv",out)


if __name__=="__main__":
    run(Path(sys.argv[1]))
