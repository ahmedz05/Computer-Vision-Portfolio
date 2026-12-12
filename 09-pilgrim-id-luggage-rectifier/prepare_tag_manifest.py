"""Prepare mock pilgrim-document/luggage-tag rectification annotations.

CSV: image_path,record_id,source_id,split,corners_json. Use synthetic or
authorized mock records only; never include real personal IDs or pilgrim data.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path

def prepare(csv_path,root,out):
 rows=[];groups=defaultdict(set);root=Path(root).resolve()
 with Path(csv_path).open(newline="",encoding="utf-8-sig") as f:
  rd=csv.DictReader(f);need={"image_path","record_id","source_id","split","corners_json"}
  if need-set(rd.fieldnames or []):raise ValueError(f"Required columns: {sorted(need)}")
  for n,r in enumerate(rd,2):
   p=(root/r["image_path"]).resolve()
   try:p.relative_to(root)
   except ValueError:raise ValueError(f"Image escapes root at row {n}")
   if not p.is_file():raise FileNotFoundError(p)
   if r["split"] not in {"train","val","test"}:raise ValueError(f"Invalid split at row {n}")
   corners=json.loads(r["corners_json"])
   if not isinstance(corners,list) or len(corners)!=4 or any(not isinstance(q,list) or len(q)!=2 or any(not isinstance(v,(int,float)) for v in q) for q in corners):raise ValueError(f"Invalid corners at row {n}")
   groups[r["source_id"]].add(r["split"])
   rows.append({"image_path":r["image_path"],"record_id":r["record_id"],"source_id":r["source_id"],"split":r["split"],"corners":corners})
 if not rows:raise ValueError("No tag annotations")
 if any(len(v)>1 for v in groups.values()):raise ValueError("Source-record leakage across splits")
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 (out/"tags.jsonl").write_text("".join(json.dumps(x)+"\\n" for x in rows),encoding="utf-8")
 card={"source":"Authorized synthetic/mock ID and luggage-tag images","records":len(rows),"source_groups":len(groups),"split_counts":{s:sum(x["split"]==s for x in rows) for s in ("train","val","test")},"privacy":"Do not use real personal IDs, passport data, or pilgrim records. Keep all examples synthetic or explicitly authorized."}
 (out/"DATASET_CARD.json").write_text(json.dumps(card,indent=2),encoding="utf-8");return card

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--annotations",required=True);p.add_argument("--root",required=True);p.add_argument("--output",required=True);a=p.parse_args();print(json.dumps(prepare(a.annotations,a.root,a.output),indent=2))
