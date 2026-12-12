# Phase 4 — Real-Data Integration & Validation Tracker

This tracker records verified work separately from planned work. A source link, downloader, unit test, or manifest does not count as a real-data evaluation.

## Acceptance levels

- **A — source selected:** candidate dataset and access/rights caveats documented.
- **B — adapter implemented:** reproducible loader/preparation code and tests are in the repository.
- **C — real data prepared:** the actual source files were obtained, integrity-checked, and described in a dataset card.
- **D — real-data evaluation:** the project's actual pipeline completed on a leakage-safe held-out split and task-appropriate metrics/artifacts were saved.
- **E — external/domain validation:** independently sourced or locally relevant data was evaluated. This is distinct from benchmark performance.

## Project status

| # | Project | Candidate source / capture | Current verified level | Remaining work / gate |
|---:|---|---|---|---|
| 01 | Automatic Document & ID Scanner | MIDV-500 / MIDV-2020; non-personal mock documents | B (video/document manifest + tests) | Run the adapter on lawfully obtained MIDV frames, add detector corner-error evaluation, and run held-out evaluation. |
| 02 | Ring-Road Lane & Vehicle-Edge Detector | CULane | B (official split/annotation adapter + tests) | Obtain CULane; run the adapter; integrate official evaluator and held-out lane F1. Edge-region candidates are not vehicle detections. |
| 03 | Landmark & Campus Panorama Stitcher | Google Landmarks v2 + overlapping photo sequences | B (overlap-pair manifest + tests) | Curate authorized overlapping pairs and ground-truth homographies; evaluate reprojection error and stitch success. |
| 04 | Egyptian Currency Coin Counter & Sorter | Author-captured Egyptian coins | B (coin/calibration manifest + tests) | Capture real Egyptian coins with verified denominations and per-image scale; evaluate detection and denomination accuracy. |
| 05 | Automated Bubble-Sheet Exam Grader | Printed and hand-filled OMR sheets | B (OMR annotation manifest + tests) | Capture printed/filled sheets and verified answer keys; evaluate question-level and sheet-level grading accuracy. |
| 06 | Sports Court Line Detector | Author-captured court images/video | B (court landmark manifest + tests) | Collect authorized court footage with annotated points/lines; evaluate line localization and homography error. |
| 07 | Smart Parking Occupancy Counter | PKLot | B (PR #3; CI pending) | Preparation/evaluation scripts and tests submitted. Download archive, run manifest, execute baseline evaluation, inspect results. No PKLot metrics claimed yet. |
| 08 | Photogrammetric Fruit & Produce Sizer | Fruits-360 + calibrated produce capture | B (calibrated measurement manifest + tests) | Capture produce with known reference scale; evaluate absolute/relative size error in millimetres. |
| 09 | Pilgrim ID & Luggage-Tag Rectifier | Mock IDs/tags; MIDV-style document data | B (mock-tag quadrilateral manifest + tests) | Add authorized mock samples and OCR ground truth; evaluate corner error, rectification, and OCR; no real personal IDs. |
| 10 | Multi-Exposure HDR Fusion | Google HDR+ + bracketed outdoor captures | B (exposure-bracket manifest + tests) | Obtain authorized bracketed captures and reference/quality protocol; evaluate alignment and fusion quality. |
| 11 | Build-Your-Own ISP Demo | RAISE RAW dataset + camera RAW samples | B (RAW metadata manifest + tests) | Obtain licensed RAW captures and reference renders; validate bit depth/CFA metadata and compare ISP outputs. |
| 12 | AR Museum & Campus Exhibit Guide | Original exhibit reference/query captures | B (exhibit catalog manifest + tests) | Capture authorized query viewpoints; evaluate top-k retrieval and geometric verification on held-out views. |
| 13 | Egyptian Crop Leaf-Disease Classifier | PlantVillage + PlantDoc | B (source-group split utility + tests) | Export official source metadata into image_path,label,group_id; verify dataset terms; run benchmark and separate field evaluation. |
| 14 | Arabic OCR Character/Word Classifier | KHATT | B (writer-independent split utility + tests) | Verify registration/agreement; convert official writer/document annotations to CSV; run on authorized data and report CER/WER. |
| 15 | Deepfake / Face-Swap Frame Detector | FaceForensics++ | B (source-video split adapter + tests) | Access is controlled and terms are restrictive. Obtain approval first; prepare frames into one folder per source video; run video-level held-out evaluation only after authorized data access. |
| 16 | Cairo Junction Vehicle Counter & Classifier | UA-DETRAC + permitted Cairo clips | B (sequence-aware XML adapter + tests) | Obtain dataset; run manifest conversion; integrate detection/tracking/count metrics; Cairo domain validation requires lawful local footage and manual counts. |
| 17 | Hajj/Umrah Crowd Density Estimator | JHU-CROWD++ / ShanghaiTech | B (normalized point-manifest adapter + tests) | Convert provider annotations to documented CSV; verify academic/non-commercial terms; integrate density-map generation and report MAE/RMSE. Benchmark scores do not establish operational safety. |
| 18 | Medical Imaging Screening Classifier | PneumoniaMNIST / TCIA | D (PneumoniaMNIST educational benchmark) | User-reported local run: 5,856 images; 624 test; accuracy 88.46%, macro F1 87.39%; report/checkpoint exist locally. This is not clinical validation. Independent patient/study-level external validation remains outstanding. |

## Newly added preparation tooling (Phase 4 branch)\n\nSee [PHASE_4_ADAPTER_GUIDE.md](PHASE_4_ADAPTER_GUIDE.md) for required CSV columns and reproducible command examples.\n\n- Project 01: `prepare_midv_manifest.py` validates image paths, quadrilateral annotations, and video-level split isolation.\n- Project 03: `prepare_pairs.py` validates overlapping image pairs and optional 3×3 ground-truth homographies.\n- Project 04: `prepare_coin_manifest.py` validates coin denomination labels and per-image physical calibration.\n- Project 05: `prepare_omr_manifest.py` validates sheet answers and student-level split isolation.\n- Project 06: `prepare_court_manifest.py` validates court landmarks and sequence-level split isolation.\n- Project 08: `prepare_size_manifest.py` records explicit physical calibration and measured dimensions.\n- Project 09: `prepare_tag_manifest.py` validates mock-tag quadrilaterals and source-group isolation.\n- Project 10: `prepare_brackets.py` validates exposure brackets and keeps each scene in one split.\n- Project 11: `prepare_raw_manifest.py` validates Bayer pattern, black/white levels, exposure, ISO, and scene splits.\n- Project 12: `prepare_exhibit_catalog.py` validates authorized exhibit references and exhibit-level splits.\n- Project 18: `audit_patient_splits.py` audits patient IDs across supplied train/val/test manifests.\n\nAll new adapters have targeted smoke tests. They do not download data, grant access, or claim real-data metrics. Project 18 remains at D only for the previously recorded PneumoniaMNIST benchmark; the audit utility does not constitute external validation.\n\n## Non-negotiable data and evaluation rules

1. Do not commit raw datasets, patient data, identity documents, restricted videos, or model checkpoints.
2. Record provider, exact version, acquisition date, terms/license URL, citation, label mapping, and split policy in a project-local dataset card.
3. Preserve official splits when provided. Otherwise split by the independent source unit (video, writer, document, camera/date, patient/study, or capture session), not adjacent frames or duplicate crops.
4. A project only reaches level C after the real data is physically present and verified in an execution environment.
5. A project only reaches level D after the end-to-end project pipeline runs on held-out real data and produces task-appropriate metrics.
6. Synthetic images may support unit tests and controlled regression tests, but must never be presented as real-world dataset evidence.
7. Non-Egyptian datasets cannot establish Cairo/Egypt generalization. Keep domain validation separate.
8. Do not access gated datasets, accept agreements, or imply rights that have not been granted.

## Current branch work

- Branch: `phase-4/real-data-validation`
- PR #3: Project 07 PKLot preparation and baseline evaluation code.
- PR #3 remains a draft while CI is running and the scripts have not yet been executed against the real PKLot archive.
- The 18-project portfolio scope is unchanged.
