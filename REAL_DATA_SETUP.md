# Real-World Data & Image Integration — Portfolio Plan

This is the acquisition plan for all 18 projects. The goal is to run the existing project against genuine photographs, scans, RAW files, or video—not just synthetic fixtures. Dataset archives and model weights stay out of Git; the root `.gitignore` already excludes project `data/` directories.

## One-command acquisition tool

From the portfolio root in PowerShell:

```powershell
python .\scripts\prepare_real_data.py --list
python .\scripts\prepare_real_data.py --project all
```

The tool automatically handles sources with safe, public download routes. It prints manual instructions for sources that require an account, a licence agreement, or physical capture. Some downloads are multi-gigabyte and require explicit flags:

```powershell
# Review the non-commercial research terms first:
python .\scripts\prepare_real_data.py --project 02,17 --accept-noncommercial --allow-large

# Download the full PKLot source and the 12-image CC0 museum sample:
python .\scripts\prepare_real_data.py --project 07,12

# HDR+ curated RAW burst subset is about 37 GiB:
python .\scripts\prepare_real_data.py --project 10 --allow-large

# Existing MedMNIST exporter:
python .\scripts\prepare_real_data.py --project 18
```

Install optional tools only when needed:

```powershell
python -m pip install gdown
```

For HDR+, install Google Cloud SDK so `gsutil` is available. For Kaggle sources, configure the Kaggle CLI with your own API token; never put the token in this repository.

## Project-by-project real data plan

| # | Project | Real-world source / image plan | Data location | Status and caveat |
|---:|---|---|---|---|
| 01 | Document & ID Scanner | [MIDV-500](https://github.com/fcakyon/midv500) / official [MIDV-500 paper and download](https://arxiv.org/html/1807.05786v3). Real document videos with varied capture conditions. | `01-document-id-scanner/data/midv500/` | Provider says source document images are public domain or under public copyright licences; verify source-specific terms. Use fictional documents in public demos. |
| 02 | Lane & Vehicle-Edge Detector | [CULane](https://xingangpan.github.io/projects/CULane.html): 133,235 annotated road frames, with official train/validation/test split. | `02-lane-vehicle-edge-detector/data/CULane/` | Automated Google Drive download is provided. Non-commercial research/teaching/personal use only; no redistribution. Beijing footage is not Cairo validation. |
| 03 | Landmark & Campus Panorama | [San Francisco Landmark Dataset](https://purl.stanford.edu/vn158kj2087) is a landmark-image candidate; capture a contiguous overlapping campus photo sequence for the actual stitching demonstration. | `03-landmark-campus-panorama/data/campus_sequence_01/` | A valid panorama needs images of the same scene with overlap. A set of unrelated landmark images is not a valid stitching test. |
| 04 | Egyptian Currency & Coin Counter | [Egyptian New Currency with Coins](https://www.kaggle.com/datasets/samuelayman/egyptian-new-currency-with-coins) and [Egyptian Currency](https://www.kaggle.com/datasets/egyptiris/egyptian-currency). Add original coin photographs with a ruler/calibration marker. | `04-egyptian-currency-coin-counter/data/` | Kaggle account/API credentials may be needed; check the dataset licence. Physical diameter ground truth is required to validate sizing. |
| 05 | Bubble-Sheet Exam Grader | [Tamaulipas OMR dataset](https://data.mendeley.com/datasets/djmynjwjpy): 5,721 real scanned answer sheets with human-observed labels. | `05-bubble-sheet-exam-grader/data/omr/` | Check current download and licence terms. Add a small set of sheets filled and scanned using this project's own template to validate its layout calibration. |
| 06 | Sports Court Perspective | [Basketball Court Lines](https://universe.roboflow.com/1109923447-qq-com/basketball-court-lines): 848 annotated court-line images. | `06-sports-court-perspective/data/basketball_court_lines/` | Confirm the exact Roboflow version licence before downloading. Also test original full-court images from different camera angles. |
| 07 | Smart Parking Counter | [PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/): 12,417 real 1280×720 parking images, with XML parking-space annotations. | `07-smart-parking-counter/data/PKLot/` | Automated official archive download is provided. Provider lists CC BY 4.0; cite the PKLot paper. The current project uses a fixed empty-reference comparison, so camera/space alignment still needs configuration. |
| 08 | Fruit & Produce Sizer | [Fruits-360](https://github.com/Horea94/Fruit-Images-Dataset): 90,483 real fruit/vegetable images across 131 classes. | `08-fruit-produce-sizer/data/fruits360/` | Useful for real object images, but it has no physical-size ground truth. For metric sizing, capture produce beside a calibration marker and record measured dimensions. |
| 09 | Pilgrim ID & Luggage-Tag Rectifier | [MIDV-500](https://arxiv.org/html/1807.05786v3) for document rectification and [Luggage50](https://universe.roboflow.com/luggage-dg1f7/luggage50) for luggage imagery. | `09-pilgrim-id-luggage-rectifier/data/` | Check each source's terms. Create fictional pilgrim tags with invented data; never use real identity documents or personal luggage labels. |
| 10 | HDR Fusion for Desert Lighting | [Google HDR+ dataset](https://hdrplusdata.org/dataset.html): 3,640 RAW bursts; curated subset 153 bursts / about 37 GiB. | `10-hdr-desert-lighting/data/hdrplus/` | Automated `gsutil` route is provided. CC BY-SA 4.0; cite Hasinoff et al. Do not use final JPEGs as substitutes for RAW-burst inputs. |
| 11 | Mini ISP | [RAISE RAW dataset](https://loki.disi.unitn.it/RAISE/): 8,156 camera-native RAW images and metadata. | `11-mini-image-signal-processor/data/raise/` | Select a manageable subset from the provider page. Keep Bayer pattern, bit depth, and camera metadata. |
| 12 | AR Museum & Campus Guide | [Cleveland Museum of Art Open Access API](https://openaccess-api.clevelandart.org/): CC0 artwork images and metadata. | `12-ar-museum-campus-guide/data/museum_reference/` | Script downloads a small set of CC0 Egyptian-art reference images and records attribution metadata. Capture separate query images for the same objects; reference images alone do not validate AR matching. |
| 13 | Egyptian Crop Leaf-Disease Classifier | [PlantVillage on Hugging Face](https://huggingface.co/datasets/mohanty/PlantVillage) and [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset). | `13-egyptian-crop-leaf-disease-classifier/data/` | Check original source terms. Preserve official splits and `leaf_id` grouping. PlantVillage is controlled-background; locally captured Egyptian field images are needed for local generalization claims. |
| 14 | Arabic OCR Classifier | [KHATT](https://khatt.ideas2serve.net/): 1,000 writers, 4,000 paragraph images, 13,438 line images with verified Unicode text. | `14-arabic-ocr-classifier/assets/dataset/` | Requires a formal request and acceptance of KFUPM's non-commercial research licence. No redistribution. |
| 15 | Deepfake / Face-Swap Detector | [FaceForensics++](https://github.com/ondyari/FaceForensics): manipulated and original video sequences. | `15-deepfake-face-swap-detector/data/` | Controlled access via the official request form and terms. Do not use mirrors. Split by source video before extracting frames. |
| 16 | Cairo Junction Vehicle Counter | [UA-DETRAC](https://detrac-db.rit.albany.edu/): 100 traffic videos, over 140,000 frames and manually annotated vehicles. | `16-cairo-junction-vehicle-counter/data/ua_detrac/` | Obtain from the official provider and follow current terms. It is not Cairo footage; add safely captured and permissioned Cairo sequences for local validation. |
| 17 | Hajj / Umrah Crowd Density | [HAJJv2](https://github.com/KAU-Smart-Crowd/HAJJv2_dataset) and [HAJJv2-CrowdCount](https://github.com/reem-8899/HAJJv2-CrowdCount). | `17-hajj-umrah-crowd-density-estimator/data/hajjv2/` | Script downloads the original video archive only after the non-commercial terms are acknowledged. Do not commit videos. Frame-count evaluation does not validate calibrated people/m² or operational safety. |
| 18 | Medical Imaging Screening | [MedMNIST](https://medmnist.com/), including PneumoniaMNIST. | `18-medical-imaging-screening-classifier/data/medical_images/` | Existing exporter downloads the official benchmark and preserves its splits. MedMNIST is CC BY 4.0 except DermaMNIST (CC BY-NC 4.0); not for clinical use. |

## Capture checklist for projects that need local images

- **Project 03:** take a sequence of overlapping photos of one building or campus landmark. Do not move around the subject between shots.
- **Project 04:** photograph real coins separately and in groups; include a ruler/calibration marker in the same plane; record denomination and measured diameter.
- **Project 05:** print the exact answer-sheet template, fill it with pen/pencil, include blank/multiple/erased cases, and scan or photograph each sheet.
- **Project 06:** capture full court views from multiple positions; include different lighting and partial occlusion.
- **Project 09:** print fictional luggage tags and mock pilgrim cards; photograph them under rotation, glare, blur, and perspective distortion.
- **Project 12:** photograph museum/campus objects from different viewpoints; keep reference and query shots separate.
- **Project 16:** only capture from a safe, permitted position; avoid recording identifiable faces or plates unless there is a lawful basis and permission.

## What counts as integrated

A source is not marked complete merely because it is listed or downloaded. Each project must have:
1. The real files present locally.
2. Provenance, licence, and source version recorded.
3. A loader that reads the actual files.
4. A reproducible run against real data.
5. Saved example outputs and task-appropriate metrics.
6. Split discipline and limitations documented.

No real-data accuracy is claimed until those steps have actually completed.
