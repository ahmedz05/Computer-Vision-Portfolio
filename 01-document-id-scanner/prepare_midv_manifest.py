"""Prepare an annotated MIDV-style document manifest without downloading data.

CSV: image_path,video_id,document_id,split,corner_points (optional JSON: [[x,y],...]).
Splits are kept exactly as supplied; video IDs must not cross splits.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path

def prepare(csv_path,root,out):
    required={"image_path","video_id","document_id","split"}
    rows=[]
    with Path(csv_path).open(newline="",encoding="utf-8-sig") as f:
        reader=csv.DictReader(f)
        missing=required-set(reader.fieldnames or [])
        if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
        for n,r in enumerate(reader,2):
            split=r["split"].strip().lower()
            if split not in {"train","val","test"}: raise ValueError(f"Invalid split at row {n}")
            p=(Path(root)/r["image_path"]).resolve()
            try:p.relative_to(Path(root).resolve())
            except ValueError:raise ValueError(f"Image escapes dataset root at row {n}")
            if not p.is_file():raise FileNotFoundError(p)
            corners=json.loads(r["corner_points"]) if r.get("corner_points","").strip() else None
            if corners is not None and (not isinstance(corners,list) or len(corners)!=4 or any(not isinstance(x,list) or len(x)!=2 for x in corners)):
                raise ValueError(f"corner_points must contain four [x,y] pairs at row {n}")
            if not r["video_id"].strip() or not r["document_id"].strip():raise ValueError(f"Missing group IDs at row {n}")
            rows.append({"image_path":r["image_path"],"video_id":r["video_id"],"document_id":r["document_id"],"split":split,"corner_points":corners})
    groups=defaultdict(set)
    document_groups=defaultdict(set)
    for r in rows:
        groups[r["video_id"]].add(r["split"])
        document_groups[r["document_id"]].add(r["split"])
    if any(len(v)>1 for v in groups.values()):raise ValueError("Video leakage: a video_id appears in multiple splits")
    if any(len(v)>1 for v in document_groups.values()):raise ValueError("Document leakage: a document_id appears in multiple splits")
    if not rows:raise ValueError("No annotations found")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for s in ("train","val","test"):
        with (out/f"{s}.jsonl").open("w",encoding="utf-8") as f:
            for r in rows:
                if r["split"]==s:f.write(json.dumps(r)+"\n")
    card={"source":"User-provided extracted document frames","annotation_csv":str(csv_path),"records":len(rows),"split_counts":{s:sum(r["split"]==s for r in rows) for s in ("train","val","test")},"grouping":"video_id; cross-split leakage rejected","rights":"Confirm MIDV dataset and image-level rights before use or redistribution; this tool does not download data."}
    (out/"DATASET_CARD.json").write_text(json.dumps(card,indent=2),encoding="utf-8")
    return card

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--annotations",required=True);p.add_argument("--root",required=True);p.add_argument("--output",required=True);a=p.parse_args();print(json.dumps(prepare(a.annotations,a.root,a.output),indent=2))
