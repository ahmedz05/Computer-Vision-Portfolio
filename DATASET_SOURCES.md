# Real Dataset Integration Roadmap

This repository contains 18 computer-vision projects. This document is the source-of-truth register for obtaining genuine evaluation data. **No dataset is considered integrated or tested merely because a source is listed here.** Each project becomes data-validated only after the files are obtained, their provenance and terms are recorded, the project-specific loader accepts them, and a reproducible evaluation has completed.

## Data handling rules

1. Do not commit downloaded datasets, personal documents, medical images, or large model weights to Git.
2. Keep raw data under each project's ignored `data/` directory (or an external data drive). Keep only download/setup scripts, source metadata, manifests, and small permitted examples in Git.
3. Read and retain the dataset's own license/terms before downloading or using it. A public download link is not proof of permission to redistribute or use commercially.
4. Preserve the source's official train/validation/test split when supplied. Otherwise split by the independent source unit: person/document, writer, video, vehicle sequence, patient/study, or capture session—not by adjacent frames or duplicate images.
5. Store source name, canonical URL, access date, version, license/terms URL, citation, class mapping, and split protocol in a local `DATASET_CARD.md` for each project.
6. Do not claim Egyptian/local generalization from non-Egyptian data. Add a separately collected Egyptian evaluation set where feasible and legally/ethically permitted.
7. Never use identifiable identity documents or patient data without authorization. For demonstrations, use mock IDs and de-identified, appropriately licensed medical data.

## Project-by-project source register

| # | Project | Candidate real data / acquisition route | Important constraints and intended validation |
|---:|---|---|---|
| 01 | Automatic Document & ID Scanner | MIDV-500 / MIDV-style document-video benchmark; supplement with photographs of blank, non-personal documents captured under varied lighting and perspective. | Check the benchmark's current access and use terms. Do not use real personal IDs in demos or tests. Validate document boundary detection and perspective correction separately. |
| 02 | Ring-Road Lane & Vehicle-Edge Detector | [CULane](https://xingangpan.github.io/projects/CULane.html) lane benchmark. | Follow the dataset's official access and usage terms. Preserve official splits; evaluate lane geometry on held-out road scenes. It is not Cairo-specific. |
| 03 | Landmark & Campus Panorama Stitcher | [Google Landmarks](https://github.com/cvdfoundation/google-landmark) for landmark imagery, plus original overlapping campus photo sequences captured by the project author. | Check image-level rights and dataset terms. The most meaningful panorama test is a sequence captured by one camera with controlled overlap; do not treat unrelated landmark photos as a stitchable sequence. |
| 04 | Egyptian Currency Coin Counter & Sorter | Collect original photographs of genuine Egyptian coins across denominations, wear, rotation, backgrounds, lighting, and coin arrangements. | No third-party dataset is assumed to contain a representative, licensed Egyptian-coin benchmark. Record denomination and physical diameter/weight where possible. Calibrate scale; keep capture sessions separated between development and test. |
| 05 | Automated Bubble-Sheet Exam Grader | Print the repository's OMR template, fill sheets by hand, then scan/photograph completed sheets under varied rotations, shadows, resolutions, and marks. | These are real captured physical sheets, not a fabricated pixel fixture. Record answer key and ground truth separately. Include blank, multiple-mark, faint-mark, and erasure cases. |
| 06 | Sports Court Line Detector | Capture original basketball/football/tennis court images and short clips from different camera positions; annotate court-line landmarks. | Generic sports video datasets may contain players but not court-line labels. Do not claim court-line accuracy without a labelled held-out set. Obtain venue/participant permission where needed. |
| 07 | Smart Parking Occupancy Counter | [PKLot parking-lot database](https://web.inf.ufpr.br/vri/databases/parking-lot-database/). | Check the current dataset terms and cite the original dataset paper. Preserve camera/weather/time splits where available; report per-space occupancy precision, recall, and F1. |
| 08 | Photogrammetric Fruit & Produce Sizer | [Fruits-360](https://github.com/Horea94/Fruit-Images-Dataset) can test fruit classification/segmentation components; collect calibrated top-down/side-view produce images with a ruler or calibration marker for actual sizing. | Fruits-360 is not a physical-size ground-truth dataset. Do not report metric size error from it. Use known dimensions and a fixed camera/calibration setup for measurement validation. |
| 09 | Pilgrim ID & Luggage-Tag Rectifier | Use non-personal mock ID cards and luggage tags printed and photographed in-house; consider MIDV-style document benchmarks only after reviewing their terms. | Do not collect or commit real pilgrim identity documents. OCR text must be fictional. Test rectification with perspective, blur, glare, folds, and low light. |
| 10 | Multi-Exposure HDR Fusion for Harsh Desert Lighting | [Google HDR+ dataset](https://hdrplusdata.org/) for burst photography; capture bracketed exposure sequences outdoors for a local lighting evaluation. | Review the dataset's terms before use. A valid input is a matched burst/ bracket of the same scene, not unrelated images. Record exposure metadata when available. |
| 11 | Build-Your-Own ISP Demo | [RAISE raw image dataset](https://loki.disi.unitn.it/RAISE/) for RAW-image processing experiments; use camera-produced RAW files for a second test set. | Review the dataset license/access terms. Confirm bit depth, Bayer pattern, white balance metadata, and camera profile. JPEG-only datasets cannot validate a RAW ISP pipeline. |
| 12 | AR Museum & Campus Exhibit Guide | Capture original reference images and query images of selected campus/museum exhibits from multiple viewpoints. | Keep reference/query captures separate. Obtain permission for indoor exhibits and people in the scene. Validate recognition and homography reprojection on held-out viewpoints. |
| 13 | Egyptian Crop Leaf-Disease Classifier | [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) as a controlled-background baseline; add field-condition images such as [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) after verifying its current license and provenance. | PlantVillage images are not equivalent to field conditions. Preserve source-level splits and report a separate field-image evaluation. Egyptian crop/disease claims require locally relevant, labelled data. |
| 14 | Arabic OCR Character/Word Classifier | [KHATT Arabic handwriting dataset](https://khatt.ideas2serve.net/) as a candidate handwritten-text benchmark. | Access may require registration or an agreement; follow the provider's terms. Split by writer/document, not image crop. Record transcription normalization and report CER/WER. |
| 15 | Deepfake / Face-Swap Frame Detector | [FaceForensics++](https://github.com/ondyari/FaceForensics) as a candidate benchmark. | Access is controlled and its terms restrict use to non-commercial research/education. Apply for access yourself; do not mirror or redistribute source videos. Split by original source video before frame extraction. |
| 16 | Cairo Junction Vehicle Counter & Classifier | [UA-DETRAC](https://detrac-db.rit.albany.edu/) for vehicle detection/tracking evaluation; add original Cairo junction clips only when safely and lawfully captured. | Verify the official terms and split by sequence/camera. Use manual counts on held-out clips as ground truth. UA-DETRAC is not Cairo footage. |
| 17 | Hajj/Umrah Crowd Density Estimator | **Primary Hajj-specific route:** [HAJJv2 original dataset](https://github.com/KAU-Smart-Crowd/HAJJv2_dataset) plus [HAJJv2-CrowdCount frame annotations](https://github.com/reem-8899/HAJJv2-CrowdCount). The annotation repository links the original video release and documents train/test video-level count annotations. | This is the preferred domain-specific route over generic crowd benchmarks. The annotation repository currently marks its license/citation fields TBC; verify original video and annotation terms before use. Keep the 9-video training and 9-video test split intact. A frame-count benchmark validates total counts only—not calibrated people/m², region density, flow anomalies, or operational safety. See the project's `DATASET_CARD.md` and `evaluate_hajjv2.py`. |
| 18 | Medical Imaging Screening Classifier | [MedMNIST](https://medmnist.com/) (choose a modality/task-specific dataset such as PneumoniaMNIST only after reviewing the original source terms); alternatively use an appropriately authorized collection from [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/). | Use de-identified data and patient/study-level splits. Check both the benchmark wrapper and original data-source terms. Report sensitivity, specificity, AUROC, calibration, confidence intervals, and external validation where appropriate. This remains a research prototype, not a medical device. |

## Acceptance gate for each project

A project is marked **real-data tested** only when all of the following are checked:

- [ ] Dataset downloaded from the named provider or captured by the author.
- [ ] License/terms and citation recorded in `DATASET_CARD.md`.
- [ ] Dataset integrity checked; corrupt files and missing labels reported.
- [ ] Class/annotation mapping documented and verified.
- [ ] Leakage-safe train/validation/test split established.
- [ ] Existing project loader successfully reads the real data.
- [ ] At least one end-to-end inference or training/evaluation run completed.
- [ ] Task-appropriate metrics and representative output examples saved.
- [ ] Limitations and any domain mismatch documented.

## Current status

This register is a curated acquisition plan, **not evidence that any dataset has already been downloaded, trained on, or evaluated**. The repository's existing unit tests remain software tests. Dataset integration and real-data metrics must be recorded project by project after the data is available locally.
