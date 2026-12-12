"""Validate OMR sheet annotations and answer keys.

CSV: image_path,student_id,sheet_id,split,answers_json.
answers_json maps question numbers (strings) to selected option letters; blank
answers use an empty string. Keep student/sheet groups within one split.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path

def prepare(csv_path,root,out):
 rows=[];groups=defaultdict(set);root=Path(root).resolve()
 with Path(csv_path).open(newline="",encoding="utf-8-sig") as f:
  rd=csv.DictReader(f);need={"image_path","student_id","sheet_id","split","answers_json"}
  if need-set(rd.fieldnames or []):raise ValueError(f"Required columns: {sorted(need)}")
  for n,r in enumerate(rd,2):
   p=(root/r["image_path"]).resolve()
   try:p.relative_to(root)
   except ValueError:raise ValueError(f"Path escapes root at row {n}")
   if not p.is_file():raise FileNotFoundError(p)
   if r["split"] not in {"train","val","test"}:raise ValueError(f"Invalid split at row {n}")
   if not r["student_id"] or not r["sheet_id"]:raise ValueError(f"Missing IDs at row {n}")
   answers=json.loads(r["answers_json"])
   if not isinstance(answers,dict) or any(not str(k).isdigit() or not isinstance(v,str) for k,v in answers.items()):raise ValueError(f"Invalid answers_json at row {n}")
   groups[r["student_id"]].add(r["split"])
   rows.append({"image_path":r["image_path"],"student_id":r["student_id"],"sheet_id":r["sheet_id"],"split":r["split"],"answers":answers})
 if not rows:raise ValueError("No OMR annotations")
 if any(len(v)>1 for v in groups.values()):raise ValueError("Student leakage across splits")
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 (out/"sheets.jsonl").write_text("".join(json.dumps(x)+"\\n" for x in rows),encoding="utf-8")
 card={"source":"User-captured OMR sheets","sheets":len(rows),"students":len(groups),"split_counts":{s:sum(x["split"]==s for x in rows) for s in ("train","val","test")},"note":"Keep official answer keys separate from model-development data; report grading accuracy against verified keys."}
 (out/"DATASET_CARD.json").write_text(json.dumps(card,indent=2),encoding="utf-8");return card

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--annotations",required=True);p.add_argument("--root",required=True);p.add_argument("--output",required=True);a=p.parse_args();print(json.dumps(prepare(a.annotations,a.root,a.output),indent=2))
