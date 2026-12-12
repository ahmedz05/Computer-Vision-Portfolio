"""Prepare calibrated produce-size annotations.

CSV: image_path,item_id,category,split,pixels_per_mm,reference_length_mm,
measured_axis_px. Measurements are explicit capture annotations; the script
does not assume Fruits-360 provides physical scale.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path

def prepare(csv_path,root,out):
 rows=[];groups=defaultdict(set);root=Path(root).resolve()
 with Path(csv_path).open(newline="",encoding="utf-8-sig") as f:
  rd=csv.DictReader(f);need={"image_path","item_id","category","split","pixels_per_mm","reference_length_mm","measured_axis_px"}
  if need-set(rd.fieldnames or []):raise ValueError(f"Required columns: {sorted(need)}")
  for n,r in enumerate(rd,2):
   p=(root/r["image_path"]).resolve()
   try:p.relative_to(root)
   except ValueError:raise ValueError(f"Image escapes root at row {n}")
   if not p.is_file():raise FileNotFoundError(p)
   if r["split"] not in {"train","val","test"}:raise ValueError(f"Invalid split at row {n}")
   scale,ref,axis=map(float,(r["pixels_per_mm"],r["reference_length_mm"],r["measured_axis_px"]))
   if min(scale,ref,axis)<=0:raise ValueError(f"Calibration and measurements must be positive at row {n}")
   groups[r["item_id"]].add(r["split"])
   rows.append({"image_path":r["image_path"],"item_id":r["item_id"],"category":r["category"],"split":r["split"],"pixels_per_mm":scale,"reference_length_mm":ref,"measured_axis_px":axis,"estimated_length_mm":axis/scale})
 if not rows:raise ValueError("No produce annotations")
 if any(len(v)>1 for v in groups.values()):raise ValueError("Item leakage across splits")
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 (out/"sizes.jsonl").write_text("".join(json.dumps(x)+"\\n" for x in rows),encoding="utf-8")
 card={"source":"Calibrated produce capture annotations","records":len(rows),"items":len(groups),"split_counts":{s:sum(x["split"]==s for x in rows) for s in ("train","val","test")},"note":"Fruits-360 image labels alone do not establish metric dimensions; use a known reference or calibrated camera setup."}
 (out/"DATASET_CARD.json").write_text(json.dumps(card,indent=2),encoding="utf-8");return card

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--annotations",required=True);p.add_argument("--root",required=True);p.add_argument("--output",required=True);a=p.parse_args();print(json.dumps(prepare(a.annotations,a.root,a.output),indent=2))
