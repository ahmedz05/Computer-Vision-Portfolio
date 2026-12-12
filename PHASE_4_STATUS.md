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
| 01 | Automatic Document & ID Scanner | MIDV-500 (500 clips, 50 document types, 15K annotated frames; public-domain/publicly licensed source images) | B (FTP acquisition + document-disjoint manifests + corner evaluator workflow submitted) | Download 10 document types, evaluate only corner geometry on held-out document types, and keep raw ID imagery out of artifacts. No OCR/PII extraction. |
| 02 | Ring-Road Lane & Vehicle-Edge Detector | CULane | B (official split/annotation adapter + tests) | Obtain CULane; run the adapter; integrate official evaluator and held-out lane F1. Edge-region candidates are not vehicle detections. |
| 03 | Landmark & Campus Panorama Stitcher | HPatches full sequences (116 scenes, 1.3 GB, ground-truth H_1_X) | B (50-scene acquisition + scene-disjoint evaluator run succeeded) | 40 held-out pairs: 40 homography estimates; 35/40 pass the 8-inlier/0.35-ratio quality gate. On accepted pairs, median corner error 0.74 px, mean 32.86 px, and 74.3% are below 1% of image diagonal. Large outliers remain; no seam-quality or local-campus claim. |
| 04 | Egyptian Currency Coin Counter & Sorter | Author-captured Egyptian coins | B (coin/calibration manifest + tests) | Capture real Egyptian coins with verified denominations and per-image scale; evaluate detection and denomination accuracy. |
| 05 | Automated Bubble-Sheet Exam Grader | Wild-OMR (769 captures, 30 anonymous sheets, 40 questions × 5 options; CC BY 4.0 data) | B (archive acquisition + explicit-template reader + held-out benchmark workflow submitted) | Split by sheet and scenario (20 train / 5 val / 5 test). Dataset-author pipeline supplies rectification; Project 05 Otsu/measure_bubble scoring uses exact published bubble centers, with threshold tuned on val and tested on untouched sheets. Reference pipeline is reported separately. Metrics pending. |
| 06 | Sports Court Line Detector | Tennis Court Keypoints Dataset (8,841 images, 14 points, 7.25 GB; MIT declared by mirror) | B (archive inventory succeeded; bounded video-disjoint extraction + Hough line-support workflow submitted) | The archive contains `data_train.json`, `data_val.json`, and frame IDs encoding source video IDs; 434 of 498 source video IDs appear in both provider splits. New adapter merges both lists and re-splits by video, then samples 60 videos × 5 frames. Initial 45-frame test baseline: 97.1% GT line recall, 12.5% predicted-line precision, F1 21.8% (about 1,700 detected segments/frame). Validation-only Hough tuning now precedes the untouched test run. Source YouTube rights may vary. |
| 07 | Smart Parking Occupancy Counter | PKLot (official CC BY 4.0 archive; 2,193 images, 3 lots, 75K+ labeled space observations) | B (real subset downloaded; unknown-label handling and validation-only threshold tuning added) | Initial default baseline on 23,317 test space observations: accuracy 37.0%, occupied F1 44.6%, recall 100%, empty specificity 15.6% (severe overprediction). New run tunes thresholds on validation dates and evaluates untouched test dates. Brazilian data is not Cairo validation. |
| 08 | Photogrammetric Fruit & Produce Sizer | PFuji-Size (615 in-field + 25 lab apples; 3D point clouds + measured diameters; CC BY-NC-SA 4.0) | B (bounded 229 MB point-cloud acquisition + checksum/schema inventory workflow submitted) | Only point clouds and GT labels are downloaded; raw 27.2 GB photos are skipped. Next: parse point-cloud files, preserve apple/tree grouping, and compare robust 3D diameter estimates with measured GT. This is a 3D extension, not validation of the existing 2D sizer or Egyptian produce. |
| 09 | Pilgrim ID & Luggage-Tag Rectifier | Mock IDs/tags; MIDV-style document data | B (mock-tag quadrilateral manifest + tests) | Add authorized mock samples and OCR ground truth; evaluate corner error, rectification, and OCR; no real personal IDs. |
| 10 | Multi-Exposure HDR Fusion | SI-HDR benchmark (181 HDR scenes with RAW exposure stacks; CC BY 4.0) | B (exposure-bracket manifest + tests) | Verify stack compatibility with the existing fusion pipeline, obtain the raw archive, and evaluate alignment/fusion against references. |
| 11 | Build-Your-Own ISP Demo | RAISE (8,156 camera-native RAW images) | B (RAW metadata manifest + tests) | Verify the provider's precise reuse terms and available CFA/reference metadata; then prepare a reproducible subset and evaluate ISP outputs. |
| 12 | AR Museum & Campus Exhibit Guide | The Met Open Access Egyptian Art (CC0 public-domain multi-view objects) | B (40-object acquisition and ORB/RANSAC evaluation run succeeded) | Initial test: 40 references registered, 6 alternate-view queries, 0 recognized. This shows the current local-feature baseline does not transfer to these museum views; a stronger retrieval approach is needed. Not visitor-phone or live AR tracking validation. |
| 13 | Egyptian Crop Leaf-Disease Classifier | PlantDoc field-condition benchmark (2,578 images, 28 classes; mirror declares CC BY 4.0) | B (download and held-out evaluation succeeded; longer class-balanced rerun in progress) | Initial 3-epoch baseline: 9.7% accuracy and 5.4% macro-F1. Rerun uses 15 epochs, 224px inputs, class-weighted loss, and early stopping. One class has no provider test examples. Mirror images are web-scraped and image-level rights may vary; not Egypt-specific. |
| 14 | Arabic OCR Character/Word Classifier | SAQR (2,263 Egyptian Arabic line pairs; CC BY 4.0; pinned revision) | B (download and writer-split audit succeeded; CRNN training in progress) | Existing CRNN now uses a declared Arabic character inventory to handle valid held-out digits without learning from validation/test text. Only handwritten images and transcriptions are exported; demographic labels and writer IDs are omitted. No CER/WER claim until evaluation completes. |
| 15 | Deepfake / Face-Swap Frame Detector | FaceForensics++ | B (source-video split adapter + tests) | Access is controlled and terms are restrictive. Obtain approval first; prepare frames into one folder per source video; run video-level held-out evaluation only after authorized data access. |
| 16 | Cairo Junction Vehicle Counter & Classifier | UA-DETRAC + permitted Cairo clips | B (sequence-aware XML adapter + tests) | Obtain dataset; run manifest conversion; integrate detection/tracking/count metrics; Cairo domain validation requires lawful local footage and manual counts. |
| 17 | Hajj/Umrah Crowd Density Estimator | JHU-CROWD++ / ShanghaiTech | B (normalized point-manifest adapter + tests) | Convert provider annotations to documented CSV; verify academic/non-commercial terms; integrate density-map generation and report MAE/RMSE. Benchmark scores do not establish operational safety. |
| 18 | Medical Imaging Screening Classifier | PneumoniaMNIST / TCIA | D (PneumoniaMNIST educational benchmark) | User-reported local run: 5,856 images; 624 test; accuracy 88.46%, macro F1 87.39%; report/checkpoint exist locally. This is not clinical validation. Independent patient/study-level external validation remains outstanding. |

## Newly added preparation tooling (Phase 4 branch)

See [PHASE_4_ADAPTER_GUIDE.md](PHASE_4_ADAPTER_GUIDE.md) for required CSV columns and reproducible command examples.

- Project 01: `prepare_midv_manifest.py` validates image paths, quadrilateral annotations, and video-level split isolation.
- Project 03: `prepare_pairs.py` validates overlapping image pairs and optional 3×3 ground-truth homographies.
- Project 04: `prepare_coin_manifest.py` validates coin denomination labels and per-image physical calibration.
- Project 05: `prepare_omr_manifest.py` validates sheet answers and student-level split isolation.
- Project 06: `prepare_court_manifest.py` validates court landmarks and sequence-level split isolation.
- Project 08: `prepare_size_manifest.py` records explicit physical calibration and measured dimensions.
- Project 09: `prepare_tag_manifest.py` validates mock-tag quadrilaterals and source-group isolation.
- Project 10: `prepare_brackets.py` validates exposure brackets and keeps each scene in one split.
- Project 11: `prepare_raw_manifest.py` validates Bayer pattern, black/white levels, exposure, ISO, and scene splits.
- Project 12: `prepare_exhibit_catalog.py` validates authorized exhibit references and exhibit-level splits.
- Project 18: `audit_patient_splits.py` audits patient IDs across supplied train/val/test manifests.

All new adapters have targeted smoke tests. They do not download data, grant access, or claim real-data metrics. Project 18 remains at D only for the previously recorded PneumoniaMNIST benchmark; the audit utility does not constitute external validation.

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


## Automated public-data runs added

- Project 07: GitHub Actions workflow `.github/workflows/pklot-real-data.yml` streams a bounded PKLot subset, prepares date-disjoint manifests, and evaluates the existing empty-reference baseline. The first official URL returned 404; the published alternate archive URL is being retried.
- Project 13: GitHub Actions workflow `.github/workflows/plantdoc-real-data.yml` downloads the pinned PlantDoc mirror, preserves its provider test split, trains the existing Project 13 CNN, and uploads aggregate held-out metrics. This benchmark does not validate Egyptian field conditions.
- Neither project advances to level C or D until the real-data workflow finishes successfully and the output artifacts are inspected.
- Project 14: `.github/workflows/saqr-real-data.yml` downloads the pinned SAQR release, verifies writer-disjoint partitions, trains the existing CRNN, and evaluates CER/WER. Only aggregate metrics and a dataset card are uploaded; handwriting images, writer IDs, and demographic labels are not.
- Project 01: `.github/workflows/midv500-real-data.yml` downloads a bounded MIDV-500 subset, splits by document type, and evaluates only document-corner geometry on held-out frames. It does not OCR or report identity fields, and raw frames are not uploaded.
- Project 03: `.github/workflows/hpatches-real-data.yml` downloads a balanced HPatches illumination/viewpoint subset, preserves scene-level splits, and evaluates the existing SIFT/ORB + RANSAC estimator against provider homographies using corner reprojection error. This is not seam-quality or local-campus validation.
- Project 12: `.github/workflows/met-egyptian-exhibits.yml` downloads CC0 public-domain Egyptian Art images from The Met API, keeps alternate views grouped by object, and evaluates the existing ORB/RANSAC recognizer on alternate official photos. This is not visitor-phone or live AR tracking validation.
