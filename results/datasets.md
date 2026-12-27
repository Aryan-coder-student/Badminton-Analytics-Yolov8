# Datasets and splits

## Annotation datasets for the rally and stroke models

| Dataset | Contents and use | Training | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| BFMD singles | Cached TrackNet shuttle coordinates, rally and contact timing, court calibration, and point-score annotations. The single-point score change labels the winning side. | 7 matches / 647 winner rows | 2 / 144 | 3 / 228 |
| ShuttleSet singles, rally endings | Annotated rally and stroke events, terminal reasons, court geometry, and human-annotated terminal locations. The terminal reason labels in/net/out. | 34 matches / 2,643 ending rows | 5 / 417 | 5 / 417 |
| ShuttleSet singles, actions | Hitter feet, shot locations, contact times, stroke labels, and backhand flags. | 34 matches / 27,720 contacts per model | 5 / 4,000 for family and smash, 3,999 for stroke side | 5 / 3,335 per model |
| S2 Doubles | Two men's doubles matches and one mixed doubles match from the 2022 Indonesia Masters. Includes rally boundaries, hitter and court-side annotations, cached TrackNet coordinates, score events, terminal locations and reasons, and stroke labels. | — | — | 3 matches / 6 sets / 207 available rallies, with 196 winner rows, 202 ending rows, and 1,907 action rows |

The seven tabular heads received **zero RGB training images**. Their input units are rallies or contacts. The original BFMD benchmark spans 12 singles and 7 doubles matches. The BFMD singles test used three 2025 Malaysia Open matches. The ShuttleSet publication describes 44 singles matches, 104 sets, 3,685 rallies, and 36,492 strokes in the source corpus. This study used ShuttleSet match IDs 1–34 for training, 35–38 and 41 for validation, and 39, 40, 42, 43, and 44 for testing. S2 Doubles supplied 69 available rallies per match and was used for transfer testing. [BFMD dataset](https://github.com/Ning-D/BFMD) · [ShuttleSet publication](https://arxiv.org/abs/2306.04948) · [Pinned ShuttleSet annotations](https://github.com/wywyWang/CoachAI-Projects/tree/45517f7d4cb936b03f3eabf939cc7959d39226fe/ShuttleSet) · [Pinned S2 Doubles annotations](https://github.com/HuangYuHsien/S2DoublesDataset/tree/c9168210e13f4869cbc8ebf47f9bc671b056cbab)

The BFMD winner extraction skipped 5 rows with missing contacts and 34 with distant court calibration. ShuttleSet ending extraction excluded 175 rows without a terminal reason, 21 with inconsistent winners, 4 with the unsupported fault reason `犯規`, 5 with ambiguous geometry, and 1 with missing geometry. Stroke extraction excluded 1,004/241/162 rows with unknown or unsupported types across train/validation/test, plus 20/0/2 with missing geometry. The stroke-side validation variant had one fewer row than the family and smash variants. S2 excluded one flagged segment from both outcome evaluations, ten additional rallies from winner evaluation for insufficient shuttle observations, and four additional rallies from ending evaluation for unsupported or missing terminal reasons.

## Image and video counts

| Local input | Quantity | Annotation and use |
| --- | ---: | --- |
| BFMD Malaysia Open 2023 men's doubles quarterfinal, Rankireddy/Shetty vs Liu/Ou | 1 video, 143,783 frames at 1280 × 720 and 30 fps | Camera segmentation identified 463 shots, with 115 gated for the wide-view pipeline. The candidate export saved 30 stills including 6 holdout stills. These are preparation counts. |
| YOLO11n-seg player pilot, same doubles match | 20 still images, 17 train and 3 validation | Four visually selected YOLO person polygons per image, giving 68 train and 12 validation polygons. The split is camera-shot disjoint. Validation uses selected prelabel boxes and has no independent hand-drawn mask reference. |
| Amateur TrackNetV3 output-head pilot | Local archive contained 14 clips across three venues. Training used 16 eight-frame windows (128 frame slots). Validation used 14 eight-frame windows (112 frame slots). | Training used the China2 venue (four clips) and validation used Yew Tee (three clips). Labels are shuttle coordinates and visibility converted to heatmaps. The other venue lacked the matching labels needed for this run. Frame slots count positions within model windows. |
| Recorded-video checks | Singles 912 frames. Longer doubles 495 frames. Short doubles 140 frames. | Raw-footage inference and overlay checks at 30 fps. The longer doubles clip has BFMD contact timing references. |
| Court refinement check | 5 sampled images per mode, 10 total at 1280 × 720 | One set of four manually marked reference corners per static camera view, applied to five sampled frames in each view. |
| Published checkpoints reused by the video pipeline | Training image counts are outside the local run records. | The reports give local image counts for the fine-tunes and cite the external models separately. |

[Amateur shuttle and hit-detection source](https://github.com/kwyoke/Badminton-hit-detection) · [TrackNetV3 publication](https://doi.org/10.1145/3595916.3626370)
