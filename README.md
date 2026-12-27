# Badminton Analytics

Computer vision research for analyzing recorded singles and doubles badminton from match footage. The research pipeline estimates court geometry, segments and tracks players on two sides, follows the shuttle, detects racket contacts, classifies strokes and rally endings, and updates a point ledger when the winner prediction clears its review threshold.

## Video demos

The previews loop automatically. Click either GIF to download the full-resolution MP4. The clips show the refined court overlay, player masks and IDs, shuttle trails, shot labels, and score or review decisions.

| Singles · two rallies · 32 s | Doubles · one rally · 18 s |
| --- | --- |
| [![Singles badminton analysis showing two player masks, court lines, and shuttle tracking](docs/media/singles-analysis.gif)](https://github.com/Aryan-coder-student/Badminton-Analytics-Yolov8/releases/download/research-demos-v1/singles-analysis.mp4) | [![Doubles badminton analysis showing four tracked players and two sides](docs/media/doubles-analysis.gif)](https://github.com/Aryan-coder-student/Badminton-Analytics-Yolov8/releases/download/research-demos-v1/doubles-analysis.mp4) |
| [MP4](https://github.com/Aryan-coder-student/Badminton-Analytics-Yolov8/releases/download/research-demos-v1/singles-analysis.mp4) · [GIF](https://github.com/Aryan-coder-student/Badminton-Analytics-Yolov8/releases/download/research-demos-v1/singles-analysis.gif) | [MP4](https://github.com/Aryan-coder-student/Badminton-Analytics-Yolov8/releases/download/research-demos-v1/doubles-analysis.mp4) · [GIF](https://github.com/Aryan-coder-student/Badminton-Analytics-Yolov8/releases/download/research-demos-v1/doubles-analysis.gif) |

The singles excerpt contains 29 detected contacts, one awarded point, and one rally sent for review. In the doubles excerpt, all 23 predicted contacts matched BFMD reference contacts within ±5 frames. The runner flagged an out candidate and sent the rally for review. [Video release and clip notes](https://github.com/Aryan-coder-student/Badminton-Analytics-Yolov8/releases/tag/research-demos-v1) · [Recorded-video evaluation](results/evaluation.md#recorded-video-checks)

## Research results

| Task | Estimator | Singles accuracy | Doubles accuracy |
| --- | --- | ---: | ---: |
| Rally winner | Gradient boosting | 79.8% | 79.6% |
| Rally ending · in, net, or out | Gradient boosting | 96.2% | 89.1% |
| Stroke family · 12 classes | Histogram gradient boosting | 80.3% | 60.4% |
| Smash versus other stroke | Histogram gradient boosting | 94.8% | 95.8% |
| Forehand versus backhand | Random forest | 90.6% | 80.0% |

These are component scores on held-out singles annotations and a three-match S2 Doubles transfer set. The ending and action tests use annotated geometry. The reports also cover two alternative rally classifiers, class-level errors, and the accuracy and coverage of calls accepted by the review thresholds. Whole-match scoring, live latency, and specific service, foot, player-net-contact, and racket faults remain unevaluated.

[Full evaluation and confusion matrices](results/evaluation.md) · [Model architecture and input features](results/model-architecture.md) · [Training pipeline and optimizers](results/training-pipeline.md) · [Scoring and fouls](results/scoring-and-fouls.md)

## Datasets

| Dataset | How it was used |
| --- | --- |
| [BFMD](https://github.com/Ning-D/BFMD) | Singles rally-winner training, validation, and test using shuttle tracks, court calibration, and score annotations. A BFMD doubles match supplied the doubles demo and local player-segmentation pilot frames. |
| [ShuttleSet](https://github.com/wywyWang/CoachAI-Projects/tree/45517f7d4cb936b03f3eabf939cc7959d39226fe/ShuttleSet) | Singles rally endings and stroke annotations for the in/net/out, stroke-family, smash, and forehand/backhand classifiers. |
| [S2 Doubles](https://github.com/HuangYuHsien/S2DoublesDataset/tree/c9168210e13f4869cbc8ebf47f9bc671b056cbab) | Evaluation-only transfer test across two men's doubles matches and one mixed doubles match. |
| [Badminton Hit Detection](https://github.com/kwyoke/Badminton-hit-detection) | Amateur singles footage and shuttle labels for a separate TrackNetV3 output-head fine-tuning experiment. |

[Dataset sizes, image counts, annotation counts, and splits](results/datasets.md)

## Repository guide

The Python package requires Python 3.12 or newer. Install the dependencies with uv and run the tracked test suite.

```sh
uv sync
uv run pytest
```

The checked-in [pipeline documentation](docs/architecture/current-pipeline.md) covers the court, segmentation, and player-tracking code. The [research reports](results/) document the expanded shuttle, stroke, and scoring experiments, including their local run records. The annotated demos are available as release assets.
