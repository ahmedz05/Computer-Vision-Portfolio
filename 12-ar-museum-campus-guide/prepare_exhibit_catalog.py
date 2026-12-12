"""Validate an exhibit reference catalog and image paths.

CSV: image_path,exhibit_id,name,description,location,split. Use only images
you own or are authorized to use; split by exhibit_id to avoid reference/query
leakage from the same physical exhibit.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path

def prepare(csv_path,root,out):
 rows=[];groups=defaultdict(set);root=Path(root).resolve()
 with Path(csv_path).open(newline="",encoding="utf-8-sig") as f:
  rd=csv.DictReader(f);need={"image_path","exhibit_id","name","description","location","split"}
  if need-set(rd.fieldnames or []):raise ValueError(f"Required columns: {sorted(need)}")
  for n,r in enumerate(rd,2):
   p=(root/r["image_path"]).resolve()
   try:p.relative_to(root)
   except ValueError:raise ValueError(f"Image escapes root at row {n}")
   if not p.is_file():raise FileNotFoundError(p)
   if r["split"] not in {"train","val","test"}:raise ValueError(f"Invalid split at row {n}")
   for k in ("exhibit_id","name","description","location"):
    if not r[k].strip():raise ValueError(f"Empty {k} at row {n}")
   groups[r["exhibit_id"]].add(r["split"])
   rows.append({"image_path":r["image_path"],"exhibit_id":r["exhibit_id"],"name":r["name"],"description":r["description"],"location":r["location"],"split":r["split"]})
 if not rows:raise ValueError("No exhibit references")
 if any(len(v)>1 for v in groups.values()):raise ValueError("Exhibit leakage across splits")
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 (out/"exhibits.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\\n" for x in rows),encoding="utf-8")
 card={"source":"Authorized museum/campus exhibit reference photographs","images":len(rows),"exhibits":len(groups),"split_counts":{s:sum(x["split"]==s for x in rows) for s in ("train","val","test")},"note":"For retrieval evaluation, use distinct query captures of the same exhibit and report top-k retrieval and geometric-verification success. Do not report synthetic queries as field validation."}
 (out/"DATASET_CARD.json").write_text(json.dumps(card,indent=2,ensure_ascii=False),encoding="utf-8");return card

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--annotations",required=True);p.add_argument("--root",required=True);p.add_argument("--output",required=True);a=p.parse_args();print(json.dumps(prepare(a.annotations,a.root,a.output),indent=2,ensure_ascii=False))
