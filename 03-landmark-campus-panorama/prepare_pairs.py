"""Validate overlapping-image pair annotations for panorama evaluation.

CSV columns: image1,image2,scene_id,split,pair_id. All pairs from one scene stay in one split. Optional homography_json stores a
3x3 ground-truth matrix. Paths are relative to --root.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np

def prepare(csv_path,root,out):
    rows=[];seen=set();scene_splits={};root=Path(root).resolve()
    with Path(csv_path).open(newline="",encoding="utf-8-sig") as f:
        rd=csv.DictReader(f);need={"image1","image2","scene_id","split","pair_id"}
        if need-set(rd.fieldnames or []):raise ValueError(f"Required columns: {sorted(need)}")
        for n,r in enumerate(rd,2):
            if r["split"] not in {"train","val","test"}:raise ValueError(f"Invalid split at row {n}")
            if not r["pair_id"] or r["pair_id"] in seen:raise ValueError(f"Empty/duplicate pair_id at row {n}")
            seen.add(r["pair_id"]);scene=r["scene_id"].strip()\n            if not scene:raise ValueError(f"Empty scene_id at row {n}")\n            if scene in scene_splits and scene_splits[scene]!=r["split"]:raise ValueError(f"Scene leakage across splits: {scene}")\n            scene_splits[scene]=r["split"]\n            record={"pair_id":r["pair_id"],"scene_id":scene,"image1":r["image1"],"image2":r["image2"],"split":r["split"]}
            for field in ("image1","image2"):
                p=(root/r[field]).resolve()
                try:p.relative_to(root)
                except ValueError:raise ValueError(f"{field} escapes dataset root at row {n}")
                if not p.is_file():raise FileNotFoundError(p)
            raw=r.get("homography_json","").strip()
            if raw:
                h=np.asarray(json.loads(raw),dtype=float)
                if h.shape!=(3,3) or not np.isfinite(h).all():raise ValueError(f"Invalid 3x3 homography at row {n}")
                record["homography"]=h.tolist()
            rows.append(record)
    if not rows:raise ValueError("No pairs provided")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for s in ("train","val","test"):
        (out/f"{s}.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows if x["split"]==s),encoding="utf-8")
    card={"source":"User-curated overlapping image pairs","pairs":len(rows),"scenes":len(scene_splits),"split_counts":{s:sum(x["split"]==s for x in rows) for s in ("train","val","test")},"note":"Landmark retrieval datasets are not automatically panorama-pair ground truth. Capture or annotate overlapping pairs and homographies separately."}
    (out/"DATASET_CARD.json").write_text(json.dumps(card,indent=2),encoding="utf-8");return card

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--annotations",required=True);p.add_argument("--root",required=True);p.add_argument("--output",required=True);a=p.parse_args();print(json.dumps(prepare(a.annotations,a.root,a.output),indent=2))
