# Model evaluation

Accuracy is the fraction of correct hard predictions. Balanced accuracy is mean class recall, macro F1 weights each class equally, and the majority baseline always predicts the most common reference label in that partition. Coverage is the fraction retained at the given review threshold.

## Singles test and doubles transfer comparisons

| Model | Partition | Correct / evaluated | Accuracy | Balanced accuracy | Macro F1 | Majority baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original boosted winner | Singles test | 182 / 228 | 79.8% | 79.2% | 79.2% | 58.8% |
| Original boosted winner | Doubles transfer | 156 / 196 | 79.6% | 76.0% | 76.4% | 67.3% |
| Original boosted ending | Singles test | 401 / 417 | 96.2% | 96.2% | 96.2% | 36.7% |
| Original boosted ending | Doubles transfer | 180 / 202 | 89.1% | 88.6% | 88.2% | 44.1% |
| Winner forest | Singles test | 181 / 228 | 79.4% | 78.0% | 78.4% | 58.8% |
| Winner forest | Doubles transfer | 153 / 196 | 78.1% | 73.7% | 74.3% | 67.3% |
| Ending Extra Trees | Singles test | 399 / 417 | 95.7% | 95.8% | 95.8% | 36.7% |
| Ending Extra Trees | Doubles transfer | 181 / 202 | 89.6% | 89.2% | 88.6% | 44.1% |
| Stroke family | Singles test | 2,677 / 3,335 | 80.3% | 74.0% | 72.7% | 16.5% |
| Stroke family | Doubles transfer | 1,151 / 1,907 | 60.4% | 57.1% | 52.0% | 21.9% |
| Smash | Singles test | 3,162 / 3,335 | 94.8% | 86.7% | 88.4% | 86.4% |
| Smash | Doubles transfer | 1,826 / 1,907 | 95.8% | 87.2% | 89.8% | 87.2% |
| Stroke side | Singles test | 3,022 / 3,335 | 90.6% | 89.7% | 89.9% | 63.1% |
| Stroke side | Doubles transfer | 1,526 / 1,907 | 80.0% | 79.7% | 79.8% | 52.0% |

The alternative ending classifier had the highest doubles ending accuracy (89.6%). Stroke-family macro F1 fell from 72.7% in singles to 52.0% in doubles. Smash recall was 75.7% in singles and 75.8% in doubles. The action benchmarks use annotated contact geometry. Doubles is represented by three S2 matches from one tournament.

## Singles validation

| Model | Rows | Accuracy | Balanced accuracy | Macro F1 | Majority baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original boosted winner | 144 | — | 78.0% | — | — |
| Original boosted ending | 417 | — | 96.2% | — | — |
| Winner forest | 144 | 84.0% | 79.9% | 80.8% | 68.8% |
| Ending Extra Trees | 417 | 96.4% | 96.3% | 96.4% | 38.1% |
| Stroke family | 4,000 | 80.9% | 72.4% | 72.6% | 20.4% |
| Smash | 4,000 | 95.0% | 84.7% | 87.9% | 87.1% |
| Stroke side | 3,999 | 84.8% | 83.1% | 83.4% | 63.4% |

## Original model review policy

| Partition and head | Threshold | Accepted / evaluated | Coverage | Correct / accepted |
| --- | ---: | ---: | ---: | ---: |
| Singles winner | 0.70 | 161 / 228 | 70.6% | 142 / 161 (88.2%) |
| Singles ending | 0.50 | 415 / 417 | 99.5% | 400 / 415 (96.4%) |
| Doubles winner | 0.70 | 137 / 196 | 69.9% | 118 / 137 (86.1%) |
| Doubles ending | 0.50 | 202 / 202 | 100.0% | 180 / 202 (89.1%) |

In doubles, both heads were evaluable on 192 rallies. On 118 rallies, both passed their thresholds and agreed on whether the hitter’s side won. Both predictions were correct for 110 of those 118 (93.2% at 61.5% joint coverage).

| S2 Doubles match | Correct winners | Correct endings |
| --- | ---: | ---: |
| 001, men’s doubles final | 48 / 65 | 55 / 67 |
| 002, men’s doubles semifinal | 52 / 65 | 62 / 67 |
| 003, mixed doubles final | 56 / 66 | 63 / 68 |

Landing-noise sensitivity on the singles ending test was 96.2% at the original coordinates, 90.9% with simulated coordinate noise of 0.15 m standard deviation, 84.1% at 0.30 m, and 77.9% at 0.50 m.

## Confusion matrices and per-class metrics

Rows are actual classes. Each matrix cell list gives prediction counts in the displayed label order. Each panel includes predictions before review filtering.

### Original boosted winner

**Singles test** prediction order is hitter, opponent.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| hitter | 71, 23 | 94 | 75.5% | 75.5% | 75.5% |
| opponent | 23, 111 | 134 | 82.8% | 82.8% | 82.8% |

**Doubles transfer** prediction order is hitter, opponent.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| hitter | 42, 22 | 64 | 70.0% | 65.6% | 67.7% |
| opponent | 18, 114 | 132 | 83.8% | 86.4% | 85.1% |

### Original boosted ending

**Singles test** prediction order is in, net, out.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| in | 145, 4, 4 | 153 | 94.8% | 94.8% | 94.8% |
| net | 1, 130, 0 | 131 | 97.0% | 99.2% | 98.1% |
| out | 7, 0, 126 | 133 | 96.9% | 94.7% | 95.8% |

**Doubles transfer** prediction order is in, net, out.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| in | 49, 6, 9 | 64 | 96.1% | 76.6% | 85.2% |
| net | 1, 85, 3 | 89 | 91.4% | 95.5% | 93.4% |
| out | 1, 2, 46 | 49 | 79.3% | 93.9% | 86.0% |

### Winner forest

**Singles test** prediction order is hitter, opponent.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| hitter | 66, 28 | 94 | 77.6% | 70.2% | 73.7% |
| opponent | 19, 115 | 134 | 80.4% | 85.8% | 83.0% |

**Doubles transfer** prediction order is hitter, opponent.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| hitter | 39, 25 | 64 | 68.4% | 60.9% | 64.5% |
| opponent | 18, 114 | 132 | 82.0% | 86.4% | 84.1% |

### Ending Extra Trees

**Singles test** prediction order is in, net, out.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| in | 143, 6, 4 | 153 | 94.7% | 93.5% | 94.1% |
| net | 1, 130, 0 | 131 | 95.6% | 99.2% | 97.4% |
| out | 7, 0, 126 | 133 | 96.9% | 94.7% | 95.8% |

**Doubles transfer** prediction order is in, net, out.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| in | 50, 5, 9 | 64 | 92.6% | 78.1% | 84.7% |
| net | 1, 85, 3 | 89 | 94.4% | 95.5% | 95.0% |
| out | 3, 0, 46 | 49 | 79.3% | 93.9% | 86.0% |

### Stroke family

**Singles test** prediction order is block, clear, defensive_drive, defensive_lift, drive, drop, lift, long_serve, net, push_rush, short_serve, smash.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| block | 294, 0, 4, 0, 4, 4, 0, 0, 44, 0, 0, 0 | 350 | 78.8% | 84.0% | 81.3% |
| clear | 0, 344, 3, 11, 0, 5, 2, 0, 0, 2, 0, 12 | 379 | 94.5% | 90.8% | 92.6% |
| defensive_drive | 10, 4, 13, 13, 2, 0, 2, 0, 2, 7, 0, 5 | 58 | 31.0% | 22.4% | 26.0% |
| defensive_lift | 1, 1, 2, 18, 1, 0, 2, 0, 0, 1, 0, 0 | 26 | 36.7% | 69.2% | 48.0% |
| drive | 6, 5, 10, 1, 42, 14, 3, 0, 3, 20, 0, 39 | 143 | 54.5% | 29.4% | 38.2% |
| drop | 18, 1, 0, 0, 1, 270, 0, 0, 5, 0, 0, 20 | 315 | 80.4% | 85.7% | 82.9% |
| lift | 0, 0, 0, 0, 2, 0, 369, 0, 3, 60, 0, 0 | 434 | 69.1% | 85.0% | 76.2% |
| long_serve | 0, 0, 0, 0, 0, 0, 0, 101, 0, 0, 0, 0 | 101 | 99.0% | 100.0% | 99.5% |
| net | 39, 0, 0, 0, 0, 2, 0, 0, 506, 2, 0, 0 | 549 | 89.6% | 92.2% | 90.8% |
| push_rush | 1, 2, 1, 5, 4, 0, 155, 0, 2, 170, 0, 1 | 341 | 63.9% | 49.9% | 56.0% |
| short_serve | 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 186, 0 | 187 | 100.0% | 99.5% | 99.7% |
| smash | 4, 7, 9, 1, 21, 41, 1, 0, 0, 4, 0, 364 | 452 | 82.5% | 80.5% | 81.5% |

**Doubles transfer** prediction order is block, clear, defensive_drive, defensive_lift, drive, drop, lift, long_serve, net, push_rush, short_serve, smash.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| block | 10, 0, 0, 0, 0, 3, 0, 0, 9, 0, 0, 0 | 22 | 4.8% | 45.5% | 8.7% |
| clear | 0, 12, 1, 2, 0, 2, 0, 0, 0, 1, 0, 1 | 19 | 27.3% | 63.2% | 38.1% |
| defensive_drive | 10, 2, 4, 4, 12, 1, 1, 0, 1, 2, 0, 1 | 38 | 6.5% | 10.5% | 8.0% |
| defensive_lift | 1, 3, 1, 5, 0, 0, 1, 0, 0, 1, 0, 0 | 12 | 13.9% | 41.7% | 20.8% |
| drive | 59, 2, 42, 5, 135, 14, 3, 0, 25, 73, 0, 32 | 390 | 64.0% | 34.6% | 44.9% |
| drop | 11, 0, 0, 0, 0, 58, 0, 0, 4, 0, 0, 1 | 74 | 59.2% | 78.4% | 67.4% |
| lift | 8, 22, 14, 19, 5, 2, 144, 0, 4, 38, 0, 5 | 261 | 91.7% | 55.2% | 68.9% |
| long_serve | 0, 0, 0, 0, 0, 0, 1, 18, 0, 2, 13, 0 | 34 | 100.0% | 52.9% | 69.2% |
| net | 101, 0, 0, 0, 5, 5, 0, 0, 256, 49, 0, 1 | 417 | 77.6% | 61.4% | 68.5% |
| push_rush | 4, 0, 0, 1, 35, 0, 7, 0, 23, 148, 0, 5 | 223 | 45.7% | 66.4% | 54.1% |
| short_serve | 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 165, 0 | 173 | 92.7% | 95.4% | 94.0% |
| smash | 3, 3, 0, 0, 19, 13, 0, 0, 0, 10, 0, 196 | 244 | 81.0% | 80.3% | 80.7% |

### Smash

**Singles test** prediction order is other, smash.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| other | 2820, 63 | 2883 | 96.2% | 97.8% | 97.0% |
| smash | 110, 342 | 452 | 84.4% | 75.7% | 79.8% |

**Doubles transfer** prediction order is other, smash.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| other | 1641, 22 | 1663 | 96.5% | 98.7% | 97.6% |
| smash | 59, 185 | 244 | 89.4% | 75.8% | 82.0% |

### Stroke side

**Singles test** prediction order is backhand, forehand.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| backhand | 1060, 169 | 1229 | 88.0% | 86.2% | 87.1% |
| forehand | 144, 1962 | 2106 | 92.1% | 93.2% | 92.6% |

**Doubles transfer** prediction order is backhand, forehand.

| Actual class | Prediction counts in order | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| backhand | 660, 256 | 916 | 84.1% | 72.1% | 77.6% |
| forehand | 125, 866 | 991 | 77.2% | 87.4% | 82.0% |

## Recorded-video checks

| Excerpt | Source size | Contacts detected | Displayed smash / backhand labels | Score decisions |
| --- | ---: | ---: | ---: | --- |
| Singles, two rallies | 912 frames, 30.4 s | 29 | 2 / 6 | One accepted point and one net candidate sent to review. Output 1–0, reference 2–0. |
| Doubles, one rally, source frame 26,944 | 495 frames, 16.5 s | 23 | 3 / 6 | An out candidate scored 0.9924. The winner score of 0.589 was below the point threshold and no point was awarded. |
| Doubles, one rally, source frame 71,714 | 140 frames, 4.7 s | 3 | — | Four player identities were assigned. An in candidate scored 0.990 and the winner scored 0.680. The rally was sent to review and no point was awarded. |

For the 495-frame clip, all 23 detected contacts matched the 23 BFMD reference contacts within ±5 frames, with mean absolute timing error of 2.35 frames. The source supplies contact timing and a bounce for this clip. The displayed stroke labels, ending type, and point winner lack independent references for this clip. The two longer-excerpt videos render court lines, player masks, sides, tracks, contacts, actions, and score/review state. The local outputs are `data/action_analysis/{singles,doubles}/analyzed_match.mp4` with accompanying analytics and contact logs. Refined court overlays were also rendered under `data/court_optimization/`.

## Perception component checks

| Experiment | Reference and result |
| --- | --- |
| Court refinement, singles | Five sampled frames. Mean corner error fell from 17.92 to 6.07 px and mean line agreement rose from 0.307 to 0.684. |
| Court refinement, doubles | Five sampled frames. Mean corner error fell from 14.65 to 4.03 px and mean line agreement rose from 0.398 to 0.886. |
| Court fit runtime | Median 28.12 ms per sampled frame including refinement and fit, excluding pose inference and the rest of the video pipeline. The corner reference is shared within each static view. |
| YOLO11n-seg player pilot | Three validation frames with 12 visually selected prelabel boxes. Pretrained versus fine-tuned true positives 12 vs 12, false positives 12 vs 2, false negatives 0 vs 0, precision 50.0% vs 85.7%, recall 100% vs 100%, and box F1 66.7% vs 92.3%. No independent mask IoU measurement was available. |
| Player tracking pilot | Four active tracks in 189 of 240 frames (78.8%). The clip produced 11 local track IDs, indicating fragmentation. |
| Amateur TrackNetV3 pilot | Pretrained and fine-tuned both matched 70 of 81 visible shuttle references within 4 px at 512 × 288, with 11 visible misses and 4 invisible false positives each. |
| Player appearance and team clustering | 901 tracklets over 101 nonempty wide shots, from 115 gated shots. The earlier experiment ran 21 clustering combinations. Team assignment accuracy was unavailable without reviewed team ground truth. |

The raw-video evidence covers short recorded excerpts. Independent measurements of full-match scoring, live throughput, end-to-end stroke accuracy, and the detection of individual service, foot, player-net-contact, and racket faults remain open.
