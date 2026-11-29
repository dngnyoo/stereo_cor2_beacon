"""Assemble a chunked run without changing any fitted scale or RET output."""
import argparse
import json

import numpy as np
import pandas as pd

from experiments.ret_tracking.run_d3_radial_normalization import OUT


def merge(day):
    dest=OUT/day
    dest.mkdir(exist_ok=True)
    if (dest/"run.json").exists():
        raise FileExistsError(dest/"run.json")
    parts=[OUT/f"{day}_{kind}" for kind in ("history","early","late")]
    archives=[np.load(p/"projections.npz") for p in parts]
    index=pd.read_csv(parts[0]/"observations.csv")
    cutoff=int(np.flatnonzero(index.warmup_or_eval.eq("EVALUATION"))[0])
    borders=(0,cutoff,(cutoff+len(index))//2,len(index))
    maps=np.concatenate([a["maps"][lo:hi] for a,lo,hi in zip(archives,borders,borders[1:])])
    for f in ("scales.csv","observations.csv"):
        first=(parts[0]/f).read_bytes()
        assert all((p/f).read_bytes()==first for p in parts)
        (dest/f).write_bytes(first)
    np.savez_compressed(dest/"projections.npz",maps=maps,
                        **{name:archives[0][name] for name in ("radius","input","input_valid")})
    for a in archives: a.close()
    pd.concat([pd.read_csv(p/"metrics.csv") for p in parts],ignore_index=True).to_csv(dest/"metrics.csv",index=False)
    meta=[json.loads((p/"run.json").read_text()) for p in parts]
    result=dict(meta[0], seconds=sum(m["seconds"] for m in meta),
                peak_rss_mib=max(m["peak_rss_mib"] for m in meta),
                r0_exact_pairs=sorted(pair for m in meta for pair in m["r0_exact_pairs"]),
                chunk_seconds=[m["seconds"] for m in meta])
    (dest/"run.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("day")
    merge(cli.parse_args().day)
