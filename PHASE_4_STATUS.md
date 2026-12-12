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
| 01 | Automatic Document & ID Scanner | MIDV-500 / MIDV-2020; non-personal mock documents | A | Check current provider terms; implement video/document-level manifest and quadrilateral detection evaluation; obtain data; run held-out evaluation. |
| 02 | Ring-Road Lane & Vehicle-Edge Detector | CULane | B (official split/annotation adapter + tests) | Obtain CULane; run the adapter; integrate official evaluator and held-out lane F1. Edge-region candidates are not vehicle detections. |
| 03 | Landmark & Campus Panorama Stitcher | Google Landmarks v2 + overlapping photo sequences | A | GLDv2 is a landmark retrieval dataset, not a ready-made panorama pair set. Verify each image's rights; curate overlapping pairs/sequences; evaluate homography inliers/reprojection and stitch success. |
| 04 | Egyptian Currency Coin Counter & Sorter | Author-captured Egyptian coins | A | No confirmed licensed Egyptian-coin benchmark. Requires physical coin photos and denomination/diameter ground truth; synthetic fixtures only test code. |
| 05 | Automated Bubble-Sheet Exam Grader | Printed and hand-filled OMR sheets | A | Requires physical printed sheets, independent answer key, and held-out scans/photos. Record blank, multiple, faint, and erased marks. |
| 06 | Sports Court Line Detector | Author-captured court images/video | A | Requires real court frames with annotated line landmarks; player/action datasets alone are not court-line ground truth. |
| 07 | Smart Parking Occupancy Counter | PKLot | B (PR #3; CI pending) | Preparation/evaluation scripts and tests submitted. Download archive, run manifest, execute baseline evaluation, inspect results. No PKLot metrics claimed yet. |
| 08 | Photogrammetric Fruit & Produce Sizer | Fruits-360 + calibrated produce capture | A | Fruits-360 can test recognition/segmentation, not metric dimensions. Requires physical calibration target and known-size fruit measurements for mm error. |
| 09 | Pilgrim ID & Luggage-Tag Rectifier | Mock IDs/tags; MIDV-style document data | A | Implement safe synthetic/mock tag generation or approved benchmark adapter; evaluate corner localization/rectification; no real personal IDs. |
| 10 | Multi-Exposure HDR Fusion | Google HDR+ + bracketed outdoor captures | A | Verify source terms and burst metadata; build matched-burst adapter; evaluate image quality and exposure consistency. |
| 11 | Build-Your-Own ISP Demo | RAISE RAW dataset + camera RAW samples | A | Verify access/terms and RAW metadata; implement Bayer/bit-depth-aware loader; compare output against reference processing. |
| 12 | AR Museum & Campus Exhibit Guide | Original exhibit reference/query captures | A | Requires reference/query views with permissions; evaluate recognition and homography reprojection on held-out viewpoints. |
| 13 | Egyptian Crop Leaf-Disease Classifier | PlantVillage + PlantDoc | B (source-group split utility + tests) | Export official source metadata into image_path,label,group_id; verify dataset terms; run benchmark and separate field evaluation. |
| 14 | Arabic OCR Character/Word Classifier | KHATT | B (writer-independent split utility + tests) | Verify registration/agreement; convert official writer/document annotations to CSV; run on authorized data and report CER/WER. |
| 15 | Deepfake / Face-Swap Frame Detector | FaceForensics++ | B (source-video split adapter + tests) | Access is controlled and terms are restrictive. Obtain approval first; prepare frames into one folder per source video; run video-level held-out evaluation only after authorized data access. |
| 16 | Cairo Junction Vehicle Counter & Classifier | UA-DETRAC + permitted Cairo clips | B (sequence-aware XML adapter + tests) | Obtain dataset; run manifest conversion; integrate detection/tracking/count metrics; Cairo domain validation requires lawful local footage and manual counts. |
| 17 | Hajj/Umrah Crowd Density Estimator | JHU-CROWD++ / ShanghaiTech | B (normalized point-manifest adapter + tests) | Convert provider annotations to documented CSV; verify academic/non-commercial terms; integrate density-map generation and report MAE/RMSE. Benchmark scores do not establish operational safety. |
| 18 | Medical Imaging Screening Classifier | PneumoniaMNIST / TCIA | D (PneumoniaMNIST educational benchmark) | User-reported local run: 5,856 images; 624 test; accuracy 88.46%, macro F1 87.39%; report/checkpoint exist locally. This is not clinical validation. Independent patient/study-level external validation remains outstanding. |

## Non-negotiable data and evaluation rules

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
