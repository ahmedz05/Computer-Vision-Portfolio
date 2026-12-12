# Phase 4 dataset adapter guide

These scripts prepare manifests from data and annotations that you have lawfully obtained. They do **not** download datasets, bypass access controls, generate ground truth, or claim model performance. Run commands from the repository root with the portfolio virtual environment active.

Every adapter writes a dataset card and/or JSONL manifest. Image paths are checked against the supplied dataset root. Keep raw datasets, personal data, restricted media, and model checkpoints out of Git.

## Projects 01, 03–06, 08–12

| Project | Script | Required CSV columns |
|---:|---|---|
| 01 Document scanner | `01-document-id-scanner/prepare_midv_manifest.py` | `image_path,video_id,document_id,split`; optional `corner_points` JSON |
| 03 Panorama | `03-landmark-campus-panorama/prepare_pairs.py` | `image1,image2,scene_id,split,pair_id`; optional `homography_json` |
| 04 Coin counter | `04-egyptian-currency-coin-counter/prepare_coin_manifest.py` | `image_path,coin_id,denomination,value_egp,diameter_mm,pixels_per_mm,split` |
| 05 OMR grader | `05-bubble-sheet-exam-grader/prepare_omr_manifest.py` | `image_path,student_id,sheet_id,split,answers_json` |
| 06 Court perspective | `06-sports-court-perspective/prepare_court_manifest.py` | `image_path,frame_id,sequence_id,split,court_points_json` |
| 08 Produce sizer | `08-fruit-produce-sizer/prepare_size_manifest.py` | `image_path,item_id,category,split,pixels_per_mm,reference_length_mm,measured_axis_px` |
| 09 Mock tag rectifier | `09-pilgrim-id-luggage-rectifier/prepare_tag_manifest.py` | `image_path,record_id,source_id,split,corners_json` |
| 10 HDR | `10-hdr-desert-lighting/prepare_brackets.py` | `image_path,scene_id,exposure_ev,split` |
| 11 ISP | `11-mini-image-signal-processor/prepare_raw_manifest.py` | `file_path,scene_id,split,bayer_pattern,black_level,white_level,exposure_seconds,iso` |
| 12 Exhibit guide | `12-ar-museum-campus-guide/prepare_exhibit_catalog.py` | `image_path,exhibit_id,name,description,location,split` |

Each script accepts `--annotations`, `--root`, and `--output`. Example:

```powershell
python .\01-document-id-scanner\prepare_midv_manifest.py --annotations .\annotations\midv.csv --root .\data\midv --output .\01-document-id-scanner\data\prepared
```

Split values must be `train`, `val`, or `test`. The scripts reject group leakage at the relevant unit: video, scene, student, sequence, item, source record, or exhibit. Project 04 and 08 require measured physical calibration; no scale is inferred from ordinary image classification data. Project 09 is for synthetic/mock or explicitly authorized examples only—never commit real passports, identity documents, or pilgrim records.

## Project 18 medical patient split audit

Supply a CSV with `image_path,patient_id,split`:

```powershell
python .\18-medical-imaging-screening-classifier\audit_patient_splits.py --manifest .\data\medical_manifest.csv
```

Exit code is 0 when patient IDs are disjoint and 2 when leakage is detected. This checks split metadata only; it does not assess clinical performance or establish external validation.

## Before claiming a real-data result

1. Record dataset provider, exact version, acquisition date, source URL, license/terms, citation, label mapping, and preprocessing.
2. Preserve official splits where provided; otherwise group by the true independent source unit.
3. Inspect image integrity and annotation quality, then run the actual project's end-to-end pipeline on held-out real data.
4. Save task-appropriate metrics, per-class/error analysis, and reproducible configuration.
5. Keep domain validation separate: a public benchmark is not evidence of Cairo, Egyptian, Hajj/Umrah, or campus deployment performance.

A manifest, smoke test, or successful download is not a real-data evaluation. See `PHASE_4_STATUS.md` for the verified status of all 18 projects.
