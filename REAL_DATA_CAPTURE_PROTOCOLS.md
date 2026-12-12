# Real-Data Capture & Annotation Protocols

This document defines the evidence needed to move the remaining projects from source-selected (A) to real-data-prepared (C) and real-data-evaluated (D). These are capture specifications, not claims that data has already been collected. Never commit private identity documents, patient records, restricted media, or raw datasets whose terms prohibit redistribution.

## General rules

- Record source/provider, version or capture date, license/permission, device/camera, image dimensions, and annotation procedure.
- Keep the independent acquisition unit together across splits: document, physical coin, exam-sheet template/session, court/video session, fruit specimen, HDR burst, RAW scene, exhibit, source video, patient/study, or camera/date.
- Keep raw files outside Git. Commit only small, non-sensitive manifests, scripts, and aggregate reports.
- Use a fixed random seed where a random split is appropriate. Preserve official dataset splits when supplied.
- Annotations should be created or checked by a person who did not tune the algorithm against the test set.
- Report per-class/per-condition metrics and failures, not just one accuracy value.

## Project-specific acquisition plans

| Project | Required real evidence | Ground truth / manifest fields | Minimum useful pilot |
|---|---|---|---|
| 01 Document & ID Scanner | Publicly permitted MIDV benchmark or non-personal mock documents photographed under varied lighting, blur, rotation and backgrounds | image_path, document_id, split, width, height, tl_x, tl_y, tr_x, tr_y, br_x, br_y, bl_x, bl_y | 100 images across at least 20 independent document instances; report corner error normalized by image diagonal and successful rectification rate. |
| 04 Egyptian Coin Counter | Physical Egyptian coins across denominations, sides, wear and lighting; include a ruler/calibration reference | image_path, coin_instance_id, denomination, diameter_mm, center_x, center_y, radius_px, split | 20 physical instances per denomination, both sides where applicable; report count accuracy, denomination macro-F1 and diameter MAE. |
| 05 Bubble-Sheet Grader | Printed sheets from each supported template, filled with pen/pencil, including blank, multiple, faint and erased marks | image_path, sheet_id, template_id, question_no, answer_key, ground_truth_mark, status, split | 30 sheets per template and multiple marking styles; score exact-answer accuracy, blank/multiple detection and total-score error. |
| 06 Sports Court Geometry | Court images/video from multiple courts, viewpoints, distances and lighting | image_path, session_id, court_type, split, landmark_id, x, y | 50 frames from at least 5 sessions with manually marked court intersections; report normalized landmark error and homography reprojection error. |
| 08 Fruit Sizer | Individually measured produce specimens on a flat calibrated board; include calibration marker in every capture | image_path, specimen_id, fruit_class, known_length_mm, known_width_mm, board_width_mm, board_height_mm, split | 30 specimens across at least 3 classes, 3 views each; report length/width MAE in mm and relative error. A classification dataset alone cannot validate metric size. |
| 09 Pilgrim ID & Luggage Tag Rectifier | Non-personal mock cards and luggage tags only; use generated names/numbers, never real pilgrim IDs | image_path, tag_instance_id, split, tl_x, tl_y, tr_x, tr_y, br_x, br_y, bl_x, bl_y | 100 mock-tag images across at least 20 tag instances; report corner error and rectification success. OCR is a separate evaluation. |
| 10 HDR Fusion | Matched exposure brackets of the same static scene, including harsh sun, shade, indoor/outdoor transitions and motion | burst_id, image_path, exposure_ev, exposure_time, iso, split | 30 bursts with 3–5 exposures each; report alignment failures, saturation/clipping and objective quality metrics alongside visual review. |
| 11 ISP Demo | Camera RAW files with recorded sensor metadata and a documented reference rendering | image_path, scene_id, camera, bit_depth, bayer_pattern, white_level, black_level, reference_path, split | 30 RAW scenes across at least 2 lighting conditions; report color error only when a valid color reference exists, plus noise/detail comparisons. |
| 12 AR Exhibit Guide | Permission-cleared reference and query images for each exhibit from different distances, angles and illumination | image_path, exhibit_id, view_id, session_id, split, corner_points | 20 exhibits and 5 query views per exhibit; report top-1 recognition, match inlier count and homography reprojection error. |
| 18 Medical Imaging | Independent, authorized patient/study-level benchmark with verified labels and compatible external protocol | image_path, patient_id, study_id, label, source, split | Follow the dataset's official split; never split images from one patient across sets. Report sensitivity, specificity, AUROC and calibration with clinical limitations. |

## Existing dataset-adapter conventions

- Project 02 CULane: official list/train.txt, list/val.txt, list/test.txt plus adjacent .lines.txt keypoints.
- Project 07 PKLot: XML space polygons and capture-date splits.
- Project 13 Crop disease: CSV image_path,label,group_id.
- Project 14 Arabic OCR: CSV image_path,text,writer_id.
- Project 15 Deepfake: one directory per source video; normalize the same original video to one ID across real/fake labels.
- Project 16 UA-DETRAC: official train/test XML directories; keep entire sequences together.
- Project 17 Crowd counting: normalized CSV image_path,width,height,split,point_x,point_y; one row per point and a blank point pair for a zero-count image.

## Stop conditions

Do not report a score when labels are incomplete, the split unit is unknown, duplicate/near-duplicate leakage is unresolved, source terms are unclear, or the project pipeline is not the code that generated the reported predictions. Synthetic fixtures validate implementation details only; they are not substitutes for the real evidence above.
