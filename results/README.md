# Badminton video analysis research results

This report documents a raw-footage pipeline for singles and doubles badminton. The pipeline estimates the court, segments and tracks players, associates two sides, tracks the shuttle, detects contacts, and uses the resulting observations to estimate rally winners, update the score, and flag rally endings for review.

| Report | Contents |
| --- | --- |
| [Datasets and splits](datasets.md) | Source datasets, match and annotation counts, image and video-frame counts, labels, and exclusions |
| [Model architecture](model-architecture.md) | Locally trained and reused components, feature definitions, expected outputs, and checkpoint identities |
| [Scoring and fouls](scoring-and-fouls.md) | How rally winners, point totals, game wins, and in/net/out decisions are calculated |
| [Training pipeline](training-pipeline.md) | Preprocessing, objectives, optimizers, hyperparameters, model selection, and evaluation protocol |
| [Evaluation](evaluation.md) | Validation and test metrics, confusion matrices, per-class results, ablations, and recorded-video checks |

The original boosted winner achieved **79.8%** accuracy on the BFMD singles test and **79.6%** on S2 Doubles. The original in/net/out classifier achieved **96.2%** on ShuttleSet singles and **89.1%** on S2 Doubles with annotated terminal geometry. Five additional trained classifiers provide comparisons and expand the output to 12 stroke families, smash detection, and forehand/backhand classification.

The classifier results measure component performance on annotations and cached trajectories. The raw-video checks are short excerpts. Full-match scoring accuracy, live latency, and specific service, foot, player-net-contact, or racket faults remain unevaluated. This folder contains the report tables and methods in Markdown. Local experiment file paths identify the evidence behind the report.
