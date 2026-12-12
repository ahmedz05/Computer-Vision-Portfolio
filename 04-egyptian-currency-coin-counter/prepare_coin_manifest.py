"""Validate coin image annotations and per-image physical calibration.

CSV: image_path,coin_id,denomination,value_egp,diameter_mm,pixels_per_mm,split.
One row per coin; all rows for an image must agree on split and calibration.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path

def prepare(csv_path,root,out):
    rows=[];by_image=defaultdict(list);root=Path(root).resolve()
    with Path(csv_path).open(newline="",encoding="utf-8-sig") as f:
        rd=csv.DictReader(f);need={"image_path","coin_id","denomination","value_egp","diameter_mm","pixels_per_mm","split"}
        if need-set(rd.fieldnames or []):raise ValueError(f"Required columns: {sorted(need)}")
        for n,r in enumerate(rd,2):
            p=(root/r["image_path"]).resolve()
            try:p.relative_to(root)
            except ValueError:raise ValueError(f"Path escapes root at row {n}")
            if not p.is_file():raise FileNotFoundError(p)
            if r["split"] not in {"train","val","test"}:raise ValueError(f"Invalid split at row {n}")
            value,diameter,scale=map(float,(r["value_egp"],r["diameter_mm"],r["pixels_per_mm"]))
            if value<0 or diameter<=0 or scale<=0:raise ValueError(f"Invalid physical measurement at row {n}")
            x={"image_path":r["image_path"],"coin_id":r["coin_id"],"denomination":r["denomination"],"value_egp":value,"diameter_mm":diameter,"pixels_per_mm":scale,"split":r["split"]}
            rows.append(x);by_image[r["image_path"]].append(x)
    if not rows:raise ValueError("No coin annotations")
    for image,items in by_image.items():
        if len({(x["split"],x["pixels_per_mm"]) for x in items})!=1:raise ValueError(f"Inconsistent split/calibration for {image}")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"coins.jsonl").write_text("".join(json.dumps(x)+"\\n" for x in rows),encoding="utf-8")
    card={"source":"User-captured Egyptian coin images","coin_annotations":len(rows),"images":len(by_image),"split_counts":{s:sum(x["split"]==s for x in rows) for s in ("train","val","test")},"calibration":"pixels_per_mm supplied per image; record camera distance and calibration-target procedure separately","warning":"Do not infer denominations or physical diameters; verify against authoritative mint/specification references."}
    (out/"DATASET_CARD.json").write_text(json.dumps(card,indent=2),encoding="utf-8");return card

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--annotations",required=True);p.add_argument("--root",required=True);p.add_argument("--output",required=True);a=p.parse_args();print(json.dumps(prepare(a.annotations,a.root,a.output),indent=2))
