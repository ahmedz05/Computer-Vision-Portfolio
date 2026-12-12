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
| 01 | Automatic Document & ID Scanner | [MIDV-2020](https://l3i-share.univ-lr.fr/MIDV2020/midv2020.html) or MIDV-500. | MIDV-2020 is 124 GB and requires a request form plus acceptance of its licence. No access request or agreement is submitted automatically. Use only authorized samples; never expose real identity data. |
| 02 | Ring-Road Lane & Vehicle-Edge Detector | [CULane](https://xingangpan.github.io/projects/CULane.html) lane benchmark. | Follow the dataset's official access and usage terms. Preserve official splits; evaluate lane geometry on held-out road scenes. It is not Cairo-specific. |
| 03 | Landmark & Campus Panorama Stitcher | [HPatches full image sequences](https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip): 116 scenes, six images per scene, five ground-truth homographies per scene; 1.3 GB archive. | The branch acquires a balanced illumination/viewpoint subset, splits by scene, and evaluates the existing SIFT/ORB + RANSAC homography pipeline using corner reprojection error. Repository code is MIT, but underlying photographs retain source-specific rights; do not redistribute images. This validates geometry, not panorama seam quality or Egyptian campus performance. |
| 04 | Egyptian Currency Coin Counter & Sorter | Collect original photographs of genuine Egyptian coins across denominations, wear, rotation, backgrounds, lighting, and coin arrangements. | No third-party dataset is assumed to contain a representative, licensed Egyptian-coin benchmark. Record denomination and physical diameter/weight where possible. Calibrate scale; keep capture sessions separated between development and test. |
| 05 | Automated Bubble-Sheet Exam Grader | [Wild-OMR](https://zenodo.org/records/21710005), a public phone-camera benchmark with 769 released captures of 30 anonymous answer sheets and exact answer-key ground truth. | Images/annotations/metadata are CC BY 4.0; code is MIT. Archive is about 1.9 GB. The dataset includes controlled dim/glare/tilt/hand-held conditions. Adapt its QR/layout metadata to the existing fixed-grid grader before claiming evaluation. |
| 06 | Sports Court Line Detector | [Tennis court keypoints dataset](https://huggingface.co/datasets/Gholamreza/tennis_court_keypoints_dataset) (8,841 images, 14 annotated points) or [DeepSport basketball-instants](https://ispgroup.gitlab.io/code/deepsport/). | The tennis mirror declares MIT, but the original images were extracted from YouTube tournament videos and the provided split is frame-level; source-video leakage and image rights must be checked before test use. DeepSport is CC BY-NC-SA and non-commercial research only. |
| 07 | Smart Parking Occupancy Counter | [PKLot parking-lot database](https://web.inf.ufpr.br/vri/databases/parking-lot-database/), 12,417 frames and about 695,900 annotated parking-space instances. | CC BY 4.0; cite Almeida et al. (2015). A streaming subset downloader and held-out-date evaluator are now in the branch. The first official archive URL returned 404; a retry uses the published `www.inf.ufpr.br` archive URL. No metrics are claimed until the run succeeds. |
| 08 | Photogrammetric Fruit & Produce Sizer | [PFuji-Size](https://zenodo.org/records/4723302): 615 Fuji apples with diameter ground truth and 3D point clouds (229 MB point-cloud archive plus 45.6 KB diameter labels). | Research/education only; no commercial use. The 27.2 GB raw-image archive is unnecessary for a first 3D point-cloud benchmark. Adapt the 3D diameter ground truth to the existing estimator before use; preserve tree/specimen-level grouping. Egyptian produce calibration remains separate. |
| 09 | Pilgrim ID & Luggage-Tag Rectifier | Use non-personal mock ID cards and luggage tags printed and photographed in-house; consider MIDV-style document benchmarks only after reviewing their terms. | Do not collect or commit real pilgrim identity documents. OCR text must be fictional. Test rectification with perspective, blur, glare, folds, and low light. |
| 10 | Multi-Exposure HDR Fusion for Harsh Desert Lighting | [SI-HDR benchmark](https://www.repository.cam.ac.uk/items/c02ccdde-db20-4acd-8941-7816ef6b7dc7): 181 HDR scenes with RAW exposure stacks and reference HDR images. | The repository declares CC BY 4.0. The raw archive is about 20 GB, with smaller input/reference archives. Confirm that the chosen stack matches the project's multi-exposure fusion pipeline before using its metrics. |
| 11 | Build-Your-Own ISP Demo | [RAISE RAW dataset](https://loki.disi.unitn.it/RAISE/): 8,156 camera-native RAW images with metadata, plus optional subsets. | Public download is advertised, but the precise dataset reuse terms still need verification. Check CFA/Bayer metadata and reference rendering availability before evaluation; do not treat processed JPEGs as RAW input. |
| 12 | AR Museum & Campus Exhibit Guide | [The Met Open Access Collection API](https://metmuseum.github.io/), Egyptian Art department (ID 10), filtering to `isPublicDomain=true`; CC0 images and metadata. | The branch downloads primary reference images plus official alternate views, keeps all views of each object together, and evaluates the existing ORB/RANSAC recognizer. This is museum-photo retrieval, not visitor-phone or live AR tracking validation. |
| 13 | Egyptian Crop Leaf-Disease Classifier | [PlantDoc](https://huggingface.co/datasets/geraldmc/plantdoc-full), a 2,578-image field-condition benchmark with 28 classes; [EgyPLI](https://www.nature.com/articles/s41597-025-06539-8) is species identification, not disease ground truth. | PlantDoc mirror declares CC BY 4.0, but underlying web-scraped image rights may vary. The branch now includes an acquisition/manifest script and automated training/evaluation workflow that preserves the provider test partition. PlantDoc is not Egypt-specific. |
| 14 | Arabic OCR Character/Word Classifier | [SAQR](https://huggingface.co/datasets/mahmoudsalah01/SAQR): 2,263 Egyptian Arabic printed/handwritten line pairs, CC BY 4.0, immutable revision pinned in the project adapter. | Provider supplies writer-independent train/validation/test partitions. The adapter uses only handwritten images and transcriptions; it ignores demographic category labels and exports no writer IDs. Dataset includes student handwriting; no re-identification. |
| 15 | Deepfake / Face-Swap Frame Detector | [FaceForensics++](https://github.com/ondyari/FaceForensics) as the main benchmark candidate. | Access requires application and approval; the [provider terms](https://kaldir.vc.in.tum.de/faceforensics/webpage/FaceForensics_TOS.pdf) permit non-commercial research and educational use only. No application, acceptance, or video download is performed without the user's own authorization. Split by original source video. |
| 16 | Cairo Junction Vehicle Counter & Classifier | [UA-DETRAC](https://detrac-db.rit.albany.edu/): more than 140,000 annotated frames, 8,250 vehicles, and sequence-level tracking labels. | Verify the current provider terms and preserve official sequence splits. Footage is from Beijing/Tianjin, not Cairo; local validation requires lawful Cairo video and independently checked counts. |
| 17 | Hajj/Umrah Crowd Density Estimator | [JHU-CROWD++](https://www.crowd-counting.com/) (4,372 images and about 1.51 million head annotations) or [ShanghaiTech](https://github.com/desenzhou/ShanghaiTechDataset). | Check the provider's academic/non-commercial terms and access route. These datasets support crowd-counting research but do not establish Hajj/Umrah deployment or operational safety. |
| 18 | Medical Imaging Screening Classifier | [MedMNIST](https://medmnist.com/) for the existing educational PneumoniaMNIST benchmark; [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.1.0/) or [TCIA](https://www.cancerimagingarchive.net/) for authorized external data. | MIMIC-CXR requires credentialed access, ethics training, and a signed data-use agreement. Never bypass access controls or split images from one patient across partitions. This remains research software, not a medical device. |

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


## Verified public-data acquisition work added to Phase 4

- **Project 07 / PKLot:** The branch includes a streaming subset downloader that extracts only a deterministic number of capture dates per parking lot, a date-grouped manifest builder, and a held-out-date evaluator for the existing empty-reference occupancy algorithm. The GitHub Actions benchmark is being used to test the official archive endpoint and run the real pipeline. The initial endpoint returned HTTP 404; the downloader was updated to the archive URL published by the provider's page. No real-data result is recorded until the job completes.
- **Project 13 / PlantDoc:** The branch includes a downloader for the pinned `geraldmc/plantdoc-full` mirror, a manifest builder that preserves its provider test partition, a validation split drawn only from provider training images, and a training/evaluation runner using the existing Project 13 CNN. The automated benchmark is in progress. The result will be reported as PlantDoc field-benchmark performance, not Egyptian agricultural validation.
- **Project 05 / Wild-OMR:** Source and rights are verified at the Zenodo record, but its 1.9 GB archive has not yet been downloaded or adapted to the project's fixed-grid geometry.
- **Project 06 / tennis keypoints:** A candidate 8,841-image, 14-point dataset is identified. Its frame-level split and YouTube-derived image provenance require additional scrutiny before it can be treated as a held-out benchmark.

These acquisition scripts keep downloaded images outside Git. A failed download, metadata conversion, or unit test does not count as real-data validation.
