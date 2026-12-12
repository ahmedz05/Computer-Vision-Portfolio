"""Validate a manifest of RAW/Bayer inputs and capture metadata.

CSV: file_path,scene_id,split,bayer_pattern,black_level,white_level,
exposure_seconds,iso. Paths must reference existing files under --root.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path

PATTERNS={"RG","BG","GR","GB"}

def prepare(csv_path,root,out):
 rows=[];groups=defaultdict(set);root=Path(root).resolve()
 with Path(csv_path).open(newline="",encoding="utf-8-sig") as f:
  rd=csv.DictReader(f);need={"file_path","scene_id","split","bayer_pattern","black_level","white_level","exposure_seconds","iso"}
  if need-set(rd.fieldnames or []):raise ValueError(f"Required columns: {sorted(need)}")
  for n,r in enumerate(rd,2):
   p=(root/r["file_path"]).resolve()
   try:p.relative_to(root)
   except ValueError:raise ValueError(f"RAW path escapes root at row {n}")
   if not p.is_file():raise FileNotFoundError(p)
   if r["split"] not in {"train","val","test"}:raise ValueError(f"Invalid split at row {n}")
   pattern=r["bayer_pattern"].upper()
   if pattern not in PATTERNS:raise ValueError(f"Unsupported Bayer pattern at row {n}")
   black,white,exposure,iso=map(float,(r["black_level"],r["white_level"],r["exposure_seconds"],r["iso"]))
   if black<0 or white<=black or exposure<=0 or iso<=0:raise ValueError(f"Invalid sensor metadata at row {n}")
   groups[r["scene_id"]].add(r["split"])
   rows.append({"file_path":r["file_path"],"scene_id":r["scene_id"],"split":r["split"],"bayer_pattern":pattern,"black_level":black,"white_level":white,"exposure_seconds":exposure,"iso":iso})
 if not rows:raise ValueError("No RAW records")
 if any(len(v)>1 for v in groups.values()):raise ValueError("Scene leakage across splits")
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 (out/"raw_manifest.jsonl").write_text("".join(json.dumps(x)+"\\n" for x in rows),encoding="utf-8")
 card={"source":"User-provided licensed RAW captures","records":len(rows),"scenes":len(groups),"split_counts":{s:sum(x["split"]==s for x in rows) for s in ("train","val","test")},"note":"Record camera model, sensor bit depth, color filter array, white-balance metadata, and license in the capture log. A Bayer mosaic must not be treated as an ordinary grayscale photograph."}
 (out/"DATASET_CARD.json").write_text(json.dumps(card,indent=2),encoding="utf-8");return card

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--annotations",required=True);p.add_argument("--root",required=True);p.add_argument("--output",required=True);a=p.parse_args();print(json.dumps(prepare(a.annotations,a.root,a.output),indent=2))
