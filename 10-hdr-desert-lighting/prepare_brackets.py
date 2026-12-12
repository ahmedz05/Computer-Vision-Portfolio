"""Validate exposure-bracket groups for HDR fusion evaluation.

CSV: image_path,scene_id,exposure_ev,split. Every scene must belong to one split;
each scene must contain at least two distinct exposure values.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path

def prepare(csv_path,root,out):
 scenes=defaultdict(list);root=Path(root).resolve()
 with Path(csv_path).open(newline="",encoding="utf-8-sig") as f:
  rd=csv.DictReader(f);need={"image_path","scene_id","exposure_ev","split"}
  if need-set(rd.fieldnames or []):raise ValueError(f"Required columns: {sorted(need)}")
  for n,r in enumerate(rd,2):
   p=(root/r["image_path"]).resolve()
   try:p.relative_to(root)
   except ValueError:raise ValueError(f"Image escapes root at row {n}")
   if not p.is_file():raise FileNotFoundError(p)
   if r["split"] not in {"train","val","test"}:raise ValueError(f"Invalid split at row {n}")
   ev=float(r["exposure_ev"])
   scenes[r["scene_id"]].append({"image_path":r["image_path"],"exposure_ev":ev,"split":r["split"]})
 if not scenes:raise ValueError("No bracket annotations")
 for scene,items in scenes.items():
  if len({x["split"] for x in items})!=1:raise ValueError(f"Scene {scene} crosses splits")
  if len({x["exposure_ev"] for x in items})<2:raise ValueError(f"Scene {scene} needs at least two distinct exposures")
 rows=[{"scene_id":k,"frames":v,"split":v[0]["split"]} for k,v in sorted(scenes.items())]
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 (out/"brackets.jsonl").write_text("".join(json.dumps(x)+"\\n" for x in rows),encoding="utf-8")
 card={"source":"User-captured or licensed exposure-bracket sequences","scenes":len(rows),"frames":sum(len(x["frames"]) for x in rows),"split_counts":{s:sum(x["split"]==s for x in rows) for s in ("train","val","test")},"note":"Keep all exposures of a scene together. Report alignment failures and fusion metrics against a declared reference or no-reference protocol."}
 (out/"DATASET_CARD.json").write_text(json.dumps(card,indent=2),encoding="utf-8");return card

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--annotations",required=True);p.add_argument("--root",required=True);p.add_argument("--output",required=True);a=p.parse_args();print(json.dumps(prepare(a.annotations,a.root,a.output),indent=2))
