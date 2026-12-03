"""Verify exported D36 chronologies and scoped replay artifacts."""
import csv
from datetime import datetime
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image

from experiments.ret_tracking.d36_review import TOPICS
from experiments.ret_tracking.run_d31 import write


def table(path):
    with path.open(encoding="utf-8",newline="") as source:
        return list(csv.DictReader(source))


def run(root):
    exports = []
    for day,n in (("20101212",33),("20240503",43),("20240510",43)):
        loc = root/day
        for topic in TOPICS if day=="20101212" else TOPICS[:6]:
            directory = loc/"animations"/topic
            frames = table(directory/"target_manifest.csv")
            pairs = [int(r["pair"]) for r in frames]
            utc = [datetime.fromisoformat(r["utc"]) for r in frames]
            names = [r["filename"] for r in frames]
            assert len(names)==n and len(set(names))==n
            assert pairs==sorted(pairs) and all(x<y for x,y in zip(utc,utc[1:]))
            assert all(t.strftime("%Y%m%d")==day for t in utc)
            assert names==[f"Pair{i:03d}.png" for i in pairs]
            qc = sum(r["qc"] in ("GLOBAL_ACTIVATION","SPATIAL_QC") for r in frames)
            assert day!="20240510" or qc==12
            with Image.open(directory/"tracking.gif") as im, ZipFile(directory/"tracking.zip") as archive:
                assert im.n_frames==n and archive.namelist()==names and archive.testzip() is None
                assert sorted(f.name for f in (directory/"frames").glob("*.png"))==sorted(names)
                assert all(archive.read(name)==(directory/"frames"/name).read_bytes() for name in names)
            assert (directory/"contact_sheet.png").is_file()
            exports.append(dict(date=day,topic=topic,frames=n,qc_excluded=qc,
                                exact_archive_png=True,chronological=True))
        causal = table(loc/"tracking/causality.csv")
        assert len(causal)==21 and all(x["exact"]=="True" for x in causal)
    for p in (36,37,42,43):
        directory = root/"20101212"/"steps"/f"Pair{p:03d}"
        images = sorted(directory.glob("step_*.png"))
        with Image.open(directory/"steps.gif") as im,ZipFile(directory/"steps.zip") as z:
            assert im.n_frames==len(images) and z.namelist()==[f.name for f in images]
            assert z.testzip() is None and all(z.read(f.name)==f.read_bytes() for f in images)
    assert len(table(root/"fit_causal_refits.csv"))==32
    write(root/"verified_exports.csv",exports)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
