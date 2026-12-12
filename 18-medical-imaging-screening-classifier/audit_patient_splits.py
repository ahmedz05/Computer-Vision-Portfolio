"""Audit an existing medical-image CSV manifest for patient/study leakage.

CSV must contain image_path,patient_id,split. This tool only audits metadata;
it does not load images or establish clinical validity.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path

def audit(path):
 groups=defaultdict(set);counts=defaultdict(int)
 with Path(path).open(newline="",encoding="utf-8-sig") as f:
  rd=csv.DictReader(f);need={"image_path","patient_id","split"}
  if need-set(rd.fieldnames or []):raise ValueError(f"Required columns: {sorted(need)}")
  for n,r in enumerate(rd,2):
   if not r["patient_id"].strip():raise ValueError(f"Missing patient_id at row {n}")
   if r["split"] not in {"train","val","test"}:raise ValueError(f"Invalid split at row {n}")
   groups[r["patient_id"]].add(r["split"]);counts[r["split"]]+=1
 leaked=sorted(k for k,v in groups.items() if len(v)>1)
 return {"records":sum(counts.values()),"patients":len(groups),"split_counts":dict(counts),"leaked_patient_ids":leaked,"leakage_free":not leaked}
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--manifest",required=True);a=p.parse_args();result=audit(a.manifest);print(json.dumps(result,indent=2));raise SystemExit(0 if result["leakage_free"] else 2)
