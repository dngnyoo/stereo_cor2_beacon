"""Resolve date-specific external reference files."""
from pathlib import Path

KEYS = {"SEEDS": ("seeds_frames_csv",), "CACTus": ("cactus_events_csv",),
        "MVCC": ("mvcc_frames_csv", "mvcc_events_csv")}


def references(settings, name, date):
    if name=="MVCC" and not "200703"<=date[:6]<="201409":
        return None, "outside published MVCC coverage (200703–201409)"
    paths={}
    for key in KEYS[name]:
        source=settings.get(key)
        if source is None:
            return None, f"missing explicit validation.{key}"
        if not isinstance(source,str) or not source.strip():
            raise ValueError(f"Invalid validation.{key}")
        path=Path(source).expanduser().resolve()
        if not path.is_file():
            return None, f"reference file absent: {path}"
        paths[key]=path
    return paths,None
