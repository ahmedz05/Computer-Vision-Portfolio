"""Validate court-line/corner annotations for perspective evaluation.

CSV: image_path,frame_id,sequence_id,split,court_points_json.
court_points_json is an array of at least four [x,y] pairs in image pixels.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path

def prepare(csv_path,root,out):
 rows=[];groups=defaultdict(set);root=Path(root).resolve()
 with Path(csv_path).open(newline="",encoding="utf-8-sig") as f:
  rd=csv.DictReader(f);need={"image_path","frame_id","sequence_id","split","court_points_json"}
  if need-set(rd.fieldnames or []):raise ValueError(f"Required columns: {sorted(need)}")
  for n,r in enumerate(rd,2):
   p=(root/r["image_path"]).resolve()
   try:p.relative_to(root)
   except ValueError:raise ValueError(f"Path escapes root at row {n}")
   if not p.is_file():raise FileNotFoundError(p)
   if r["split"] not in {"train","val","test"}:raise ValueError(f"Invalid split at row {n}")
   points=json.loads(r["court_points_json"])
   if not isinstance(points,list) or len(points)<4 or any(not isinstance(q,list) or len(q)!=2 or any(not isinstance(v,(int,float)) for v in q) for q in points):raise ValueError(f"Invalid court points at row {n}")
   groups[r["sequence_id"]].add(r["split"])
   rows.append({"image_path":r["image_path"],"frame_id":r["frame_id"],"sequence_id":r["sequence_id"],"split":r["split"],"court_points":points})
 if not rows:raise ValueError("No court annotations")
 if any(len(v)>1 for v in groups.values()):raise ValueError("Sequence leakage across splits")
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 (out/"court_frames.jsonl").write_text("".join(json.dumps(x)+"\\n" for x in rows),encoding="utf-8")
 card={"source":"Annotated court footage","frames":len(rows),"sequences":len(groups),"split_counts":{s:sum(x["split"]==s for x in rows) for s in ("train","val","test")},"note":"Evaluate projected court geometry against manually verified correspondences or court-line annotations; split by video sequence."}
 (out/"DATASET_CARD.json").write_text(json.dumps(card,indent=2),encoding="utf-8");return card

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--annotations",required=True);p.add_argument("--root",required=True);p.add_argument("--output",required=True);a=p.parse_args();print(json.dumps(prepare(a.annotations,a.root,a.output),indent=2))
