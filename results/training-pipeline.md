# Training pipeline and optimizers

## Rally and action models

1. Load the published annotations and cached shuttle observations, and split by match. BFMD score increments provide winner targets. ShuttleSet terminal reasons and coordinates provide ending targets and geometry. Stroke rows pair each contact with the next annotated contact or the terminal location.
2. Project and orient geometry, construct the 34-, 8-, or 16-feature vectors, and apply eligibility checks before fitting. Singles validation and held-out tests use disjoint matches. S2 Doubles is an evaluation-only transfer corpus.
3. For the original winner and ending heads, select tree depth from 2, 3, and 4 and boosting stage count from 80 and 160 by validation balanced accuracy. Train `GradientBoostingClassifier` with binary or multiclass log loss. Both fits use learning rate 0.06, subsample 0.85, minimum leaf size 8, and seed 17. Stagewise fitting follows the negative loss gradient. The winner's sigmoid and ending's softmax convert the exported tree scores to probabilities. Exported probabilities were checked against scikit-learn on the singles test partitions.
4. Fit the five comparison/action heads using the same singles partitions and fixed configurations below. Evaluate hard predictions against annotation labels and a majority-class baseline. For the original heads, also report coverage and accuracy at the saved review thresholds of 0.70 and 0.50. Doubles transfer uses frozen fits and thresholds.

| Additional head | Fitting method and settings |
| --- | --- |
| Winner forest | Bootstrap random forest, 128 trees, Gini splits, square-root feature sampling, maximum depth 8, minimum leaf size 6 |
| Ending Extra Trees | 128 trees, randomized split thresholds, Gini criterion, square-root feature sampling, maximum depth 8, minimum leaf size 5, bootstrap disabled |
| Stroke family HGB | Histogram gradient boosting with log loss, learning rate 0.10, maximum 110 stages, at most 21 leaves per tree, L2 0.5 |
| Smash HGB | Histogram gradient boosting with log loss, learning rate 0.10, maximum 125 stages, at most 16 leaves per tree, L2 0.5 |
| Stroke side forest | Bootstrap random forest, 120 trees, Gini splits, square-root feature sampling, maximum depth 12, minimum leaf size 10 |

All five use seed 17. Both histogram boosting fits use up to 255 bins, minimum leaf size 20, and scikit-learn automatic early stopping on a 10% internal validation allocation with patience 10 and tolerance `1e-7`. The saved stroke-family and smash checkpoints stopped at 63 and 72 stages, respectively. The separately reported validation split is match-disjoint. Forests pool predictions from independently grown trees.

## Neural fine-tunes and court fitting

| Run | Training or fitting details |
| --- | --- |
| Player segmentation | Fine-tuned pretrained YOLO11n-seg for 25 epochs on CPU at image size 640 and batch size 4. AdamW, initial learning rate 0.00025, zero warmup epochs, first 10 layers frozen, seed 42, deterministic mode, AMP disabled, mosaic disabled, scale 0.15 and translate 0.03. Ultralytics optimizes the model's box, classification, distribution focal, and mask losses. |
| Amateur shuttle | Trained the TrackNetV3 output predictor for two CPU epochs with AdamW at `1e-5`. The remaining weights were frozen. The training target uses radius-two disks on visible shuttle positions. The objective sums full-heatmap mean squared error and on-shuttle mean squared error when positive pixels are present. |
| Court line refinement | Fit a projective court grid from the published pose output using RANSAC. Refine the geometry on a distance field from bright court-line candidates using bounded SciPy Powell optimization. This step optimizes the per-view projection. |

## Local run records

| Area | Local implementation and evidence |
| --- | --- |
| Original outcomes | `scripts/train_singles_outcomes.py`, `src/badminton_analysis/learned_outcomes.py`, `models/singles_rally_model.json`, `models/singles_rally_model.metrics.json` |
| Doubles transfer | `scripts/evaluate_doubles_transfer.py`, `data/doubles_research/evaluation.json` |
| Five additional models | `scripts/train_action_suite.py`, `src/badminton_analysis/stroke_features.py`, `models/action_suite/`, `data/action_analysis/model_evaluation.json` |
| Video analysis | `scripts/setup_singles_backend.py`, `scripts/analyze_singles.py`, `data/action_analysis/singles/`, `data/action_analysis/doubles/` |
| Player segmentation and shuttle | `data/player_training_pilot/trained_player/args.yaml`, `data/player_training_pilot/validation_comparison.json`, `scripts/train_amateur_shuttle.py`, `models/tracknet_amateur_singles.json` |
| Court refinement | `src/badminton_analysis/model/court/`, `data/court_optimization/benchmark.json` |

The original exported rally classifier SHA-256 is `94c0ef527c657fd51d419d03ef448682efb221e496cf941cab91d5070cb0cead`. The published court checkpoint SHA-256 is `8d5ab588baf7dff05249b1c4c1173530783f92849b673f09f6d000921fe03f82`.

| Additional checkpoint | SHA-256 |
| --- | --- |
| `winner_forest.joblib` | `301dfd6af91135dd0ddca3984dd2afef8fc59b8a8607efa521e9232369582a70` |
| `ending_extra_trees.joblib` | `cb654633373efa8bbaaf77cd59ac9fbc68f0c29aa082233cc9d4b2dfe454fa19` |
| `stroke_family_hgb.joblib` | `455e56eae9499f5f7fb51342040340f0d865b20245cd52037a3948044f781f6f` |
| `smash_hgb.joblib` | `2d2826feb17c8c2024b6fd1f93637797178aee76338ea32a97109feb4321442c` |
| `stroke_side_forest.joblib` | `e2e85dcc2d9b88dc945b609227e6f82ba1e5181d1130e53c8e3d1a0538fca5b7` |
