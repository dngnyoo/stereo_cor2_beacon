import json
from scripts.monthly_baseline_visualization import completed, save_gif
from PIL import Image

def test_completed_requires_validation(tmp_path):
    assert not completed(tmp_path)
    p=tmp_path/"full_run_summary.json"
    for status,target,expected in [("RUNNING","validation",False),("COMPLETED","catalog",False),("COMPLETED","validation",True)]:
        p.write_text(json.dumps(dict(status=status,target_stage=target)))
        assert completed(tmp_path)==expected

def test_gif(tmp_path):
    paths=[]
    for i,color in enumerate(["red","blue"]):
        p=tmp_path/f"{i}.png"
        Image.new("RGB",(20,20),color).save(p)
        paths.append(p)
    out=tmp_path/"test.gif"
    save_gif(paths,out,500)
    with Image.open(out) as im:
        assert im.n_frames==2
