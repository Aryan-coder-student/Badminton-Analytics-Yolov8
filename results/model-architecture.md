# Model architecture and training walkthrough

The analyzer takes a recorded badminton video and a match mode, singles or doubles. It estimates the court, tracks players and the shuttle, identifies racket contacts, groups contacts into rallies, and decides whether a completed rally adds a point. A renderer writes player masks, team colors, the shuttle trail, stroke labels, and the running score onto the video. The score is calculated from visual rally observations. BFMD's score annotations are used to label training examples.

[Video demos](../README.md#video-demos) · [Dataset sizes and splits](datasets.md) · [Hyperparameters and checkpoint hashes](training-pipeline.md) · [Evaluation](evaluation.md)

## How the pieces fit together

| Stage | Input | Output | Source of the model or logic |
| --- | --- | --- | --- |
| Court and view | Recorded frames and timestamps | Camera-view intervals and mappings between image coordinates and court metres | Published court models, with project court-grid and line-refinement code |
| Players | Frames and court region | Pose keypoints, track IDs, stable player IDs, and team assignments | Published pose weights, tracking, and appearance re-identification |
| Player masks | Frames and identified player positions | Pixel silhouettes associated with each player's track | Project YOLO segmentation adapter and a small local doubles fine-tune |
| Shuttle | Background image and consecutive frames | Shuttle `x, y` and visibility per frame | Published TrackNetV3 |
| Contact and stroke recognition | Player pose and shuttle motion over time | Contact frame, hitter, shot family, stroke side, and serve subtype where available | Published singles and doubles event models |
| Rally and terminal geometry | Contacts, camera boundaries, and post-contact shuttle track | Rally timing, last hitter, and estimated terminal position | Backend rally grouping and landing estimation, plus the project's visible-stop rule |
| Winner and ending | Final shuttle window and terminal court geometry | Winning court end, in/net/out prediction, and model support | Two locally trained boosted classifiers |
| Scoring and analytics | Resolved team, model scores, contacts, and geometry | Point and game totals, review flags, annotated MP4, and per-contact data | Project score ledger, overlay, and optional local action classifiers |

The demos used the pinned backend's singles event model v3 and doubles event model v5, with the same locally trained winner and ending heads in both modes. The local action suite was evaluated separately. [Pinned perception backend](https://github.com/Ken0u/badminton-match-analyzer/tree/083ba86fbe027a0573624026cfd94f71859eecbd)

## 1. Finding the court

A court homography maps a point in the image to a point on the floor. The feature code uses court coordinates in metres, with a 6.10 m by 13.40 m reference rectangle and the net at the middle of its length. This makes features such as the terminal shuttle's distance from a sideline comparable across camera views. Projecting an airborne shuttle gives the apparent floor position along the camera ray. It is a feature for the classifier, with no measured shuttle height.

For the refined overlays, the published YOLO11n-pose court checkpoint predicts 30 landmarks on a canonical 6 × 5 grid. RANSAC estimates the projection from the reliable landmarks. The project extracts bright line candidates from the frame and builds a distance map to them. Bounded Powell optimization adjusts the projected court corners to improve agreement between the predicted grid and the painted lines. The renderer samples up to five frames per view and chooses one court outline from the agreeing fits. The score and contact features in the recorded experiments use the backend's existing homography. The refined cyan outline is an overlay, and the same refinement was also integrated into the project’s gallery court filter. [Court-pose checkpoint](https://huggingface.co/Huydinh1205/court_yolo11n_pose) · [Court geometry documentation](../docs/modules/court.md)

## 2. Getting player masks and team identities

**How the segmentation dataset was made.** The starting point was one BFMD doubles recording. The frame export proposed 30 stills. Visual review approved 20 frames in which the four selected YOLO detections were court players. For each instance, the dataset builder found the largest contour in the pretrained mask, simplified it to a polygon, and divided its vertex coordinates by frame width and height. Each label row stored class ID 0 and the normalized polygon vertices for one player. The shot-disjoint split yielded 17 training images with 68 polygons and three validation images with 12 polygons. The contour boundaries came from pretrained YOLO masks.

**How the model learned segmentation.** The pilot started from pretrained YOLO11n-seg, retained its pretrained class-head dimensions and person weights, and renamed class 0 to player in the dataset configuration. It froze the first ten layers and trained for 25 epochs on CPU with 640-pixel inputs, batch size 4, and AdamW at an initial learning rate of 0.00025. Its box, class, distribution focal, and mask losses adapt the pretrained network to the approved instances. At validation, both models matched all 12 reviewed reference boxes. Extra detections fell from 12 to two. Those reference boxes came from selected prelabels, so the check measures detection agreement on three images. Independent mask IoU remains unmeasured.

**How a mask gets a player and team label.** The backend's YOLO11n-pose player detector estimates bodies and joints. Its tracking and re-identification stack links observations over time into anonymous player IDs. Singles uses one player per team and doubles uses two. The analytics renderer runs the person segmentation adapter to obtain a box, confidence, and binary mask at source-frame resolution. It projects tracked foot positions back into the image, pairs them with mask-box bottom centres by shortest distance, and assigns each mask and track at most once. Pairs farther apart than 6.5% of the frame diagonal are rejected. Player identity supplies the team color. The separately trained doubles segmentation checkpoint can supply the masks, while the backend pose and identity streams supply the players used for contact and score inference. [Project segmentation adapter](../docs/modules/player-segmentation.md) · [Player identity experiments](../docs/modules/cross-shot-reid.md)

## 3. Getting the shuttle, contact frame, and shot type

**Shuttle location.** TrackNetV3 receives a background image and eight consecutive RGB frames resized to 512 × 288. The stacked input has 27 channels and the network predicts eight heatmaps, one per frame. The backend merges overlapping window heatmaps, extracts a candidate from a component above the heatmap threshold, and checks continuity before recording the location. A frame can remain missing when there is no usable detection. The local amateur pilot trained only the output predictor for two epochs with AdamW and a heatmap mean-squared-error objective. At four pixels of tolerance, it matched 70 of 81 visible positions, the same as the published checkpoint. The demos use the published checkpoint. [TrackNetV3 publication](https://doi.org/10.1145/3595916.3626370)

**Racket contact and hitter.** The published event network combines per-player pose with shuttle motion over time. Each player slot contributes 17 normalized keypoints with confidence, a normalized box, and a presence flag (56 values). The shuttle contributes normalized position, visibility, and three motion features. The result is 118 inputs per time step in singles and 230 in doubles. Two temporal convolutions feed a bidirectional GRU. Separate output heads estimate contact, hitter slot, stroke family, forehand/backhand, and short/long serve. The backend looks for local peaks above the checkpoint's contact threshold in valid playing views, maps model time back to the source frame, and resolves the hitter slot to a tracked player when possible. This is how the demonstrated pipeline estimates the frame of a hit and who hit it.

**How the displayed and experimental shot labels are produced.** The HUD displays the published event model's family and stroke-side outputs. The local models independently classify each already-detected contact from the contact geometry. At inference the contact log uses hitter feet, contact position, and the following contact's shuttle position in the same court view, or a terminal landing estimate. It then writes separate predictions and support values for local stroke family, smash, and stroke side when the necessary geometry exists. These three classifiers do not set the rally winner.

## 4. How the locally trained models use the data

For the seven tabular heads, a training example is a rally or a contact converted to a fixed-length vector. The training script builds a feature matrix and a target column for each split. One row contains numerical observations, and its target comes from the corresponding dataset annotation. Whole matches are assigned to train, validation, or test. The frozen singles models were then tested on S2 Doubles. The player segmentation and TrackNet pilots described above are the local runs that used images.

### Winner head · BFMD rally observations

1. Join each valid rally's frame range to cached shuttle coordinates, inferred hit timing and player identity, and the nearest valid court calibration. The final inferred hit within the rally gives the contact window and the hitter's end of the court.
2. Use the annotated score increment as the label. Exactly one player's score must increase by one. The target is `hitter` if the annotated winner was the last hitter and `opponent` otherwise. Score and player name do not enter the feature vector.
3. Take up to 10 frames before and 70 frames after the final hit, clipped to the rally. Transform the visible shuttle observations into court coordinates and rotate near-side trajectories so the last hitter has the same orientation in every example. At least five usable observations are required.
4. Compute 34 inputs. Four summarize visibility and timing (seen fraction, first position in the window, last position in the window, and window length). Ten statistics each use three coordinates (normalized court x and y plus vertical image position). Those statistics are start, terminal median, displacement, minimum, maximum, four segment medians, and standard deviation.
5. Fit the binary classifier on 647 rallies, choose the configuration on 144 validation rallies, and test on 228 held-out rallies. Its output is the score for the last hitter's side versus the score for the opposing side. The 128-tree winner forest used the same rows and features for comparison.

### Ending head · ShuttleSet terminal observations

1. Group annotated strokes by rally and select the last annotated stroke. Map its terminal reason to `in`, `net`, or `out`. The `in` target includes annotated shots that landed in and were left by the opponent. Into-net and failed-to-cross labels are grouped as `net`. Off-court labels are grouped as `out`. Check that the annotated winner agrees with the mapped reason.
2. Project the annotated terminal location into court metres. Use the last hitter's court orientation and compute eight inputs. These are normalized terminal x and y, signed distances to the singles sideline, nearest baseline and net, two combinations of those margins, and `log(1 + contact count)`.
3. Fit the three-class head on 2,643 rallies, select on 417 validation rallies, and test on 417 held-out rallies. The 128-tree Extra Trees variant used the same rows and features. Both ending models were transferred to S2 Doubles with the same singles margin features. At raw-video inference the input location is the estimated terminal point, which adds uncertainty absent from the annotated ShuttleSet test.

### Stroke heads · ShuttleSet contact observations

1. Sort contacts by stroke order. For each contact, project the hitter's feet, hit location, and annotated shot endpoint to the court. Use the interval to the next contact when available and within three seconds. The terminal contact can have an endpoint with no later contact time.
2. Build 16 inputs. Six values are the oriented x/y pairs for hitter, origin, and endpoint. Four are the two x/y offsets (feet to origin and origin to endpoint). The remaining six are displacement length, clipped duration, displacement divided by time, origin-present and duration-present indicators, and the log-transformed contact index. The displacement/time value is a court-plane proxy. Missing origin falls back to the hitter's feet, and missing duration is represented explicitly.
3. Map the annotated shot type to one of 12 families. Block, clear, defensive drive, defensive lift, drive, drop, lift, long serve, net, push/rush, short serve, and smash are the supported classes. Smash versus other is derived from the family label. Forehand/backhand uses the dataset flag. Blank ShuttleSet backhand flags follow the source convention of false. Handedness is omitted for round-the-head cases marked as backhand in the singles preprocessing.
4. Fit the three models on 27,720 contacts each from 34 singles matches. Evaluate on 3,335 held-out singles contacts and 1,907 S2 Doubles contacts. These tests use annotation geometry and measure classification of the supplied contacts.

### How fitting becomes a runnable model

| Local model | Architecture and fit | Runtime output |
| --- | --- | --- |
| Original winner | Gradient boosting, binary log loss, depth 3, 160 stages and 160 trees | Two scores via sigmoid |
| Original ending | Gradient boosting, multiclass log loss, depth 4, 80 stages with three trees each | Three scores via softmax |
| Winner alternative | Random forest, 128 trees, maximum depth 8 | Winner class scores |
| Ending alternative | Extra Trees, 128 trees, maximum depth 8 | Ending class scores |
| Stroke family | Histogram gradient boosting, up to 110 stages (63 fitted) | 12 family scores |
| Smash | Histogram gradient boosting, up to 125 stages (72 fitted) | Smash and other scores |
| Stroke side | Random forest, 120 trees, maximum depth 12 | Forehand and backhand scores |

For the original boosted heads, the training script tries depths 2, 3, and 4 with 80 or 160 stages and selects the best validation balanced accuracy. The fit adds trees stage by stage using learning rate 0.06, subsample 0.85, minimum leaf size 8, and seed 17. The exported JSON contains the initial scores, tree splits, leaves, learning rate, and validation-selected review thresholds. The inference adapter walks the trees and applies the appropriate probability transform. Its outputs were checked against the fitted scikit-learn estimators before export. The five alternative models are stored as Joblib estimators. [Full training settings](training-pipeline.md)

## 5. How a completed rally becomes one point

1. **Find the rally.** Group detected contacts using available serve evidence, time gaps, and camera-view boundaries. The project's refinement also searches gaps of at least 1.6 seconds between contacts in the same segment. If a shuttle visibly descends and stays near one image point for at least 0.36 seconds, it can supply a missing rally-end proposal.
2. **Estimate where the last shot ended.** Look for the shuttle's descent after the final contact. The backend can project the estimated impact or rest location to the floor. A disappearance with no descent is treated as `track_end` and the local outcome stage sends it to review. Missing court geometry, last-hitter information, or a usable shuttle window can also prevent a decision.
3. **Decide the winner and ending separately.** If the top winner score is below 0.70, emit a review event and award zero points. When the winner clears the threshold, the in/net/out label is shown only if its own score is at least 0.50 and its interpretation agrees with the winner head. In means the last hitter won. Net or out means the opposing side won. If the two disagree or the ending score is too low, the winner can still receive a point with the ending recorded as unclassified.
4. **Resolve a team.** Convert `hitter` or `opponent` into the winning camera end. The match builder counts the identified players' team assignments on that court end over the rally's contacts. A unique majority resolves it to T1 or T2. A tie or missing observations leaves the point in review.
5. **Advance the ledger once.** Validate the identified team and the runner's final support gate (0.65 by default, after the local winner head's 0.70 gate). Process completed rallies in source-frame order and count at most one point per unique rally ID. The default game format is 21 points with a two-point margin and a 30-point cap. The alternative 15-point setting uses a 21-point cap. A new game resets points on its first accepted rally. Two game wins finish the match.

### Worked examples from the demos

| Source rally | Winner model | Ending model | What the ledger did |
| --- | --- | --- | --- |
| Singles rally 1, ends at frame 380 | Last hitter 0.889 | In 0.990 | Both gates passed, the winning court end mapped to T2, and T2 received one point. |
| Singles rally 2, ends at frame 908 | Last hitter 0.556 | Net 0.728 | The winner gate failed. The net prediction remained a review candidate and the score stayed unchanged. |
| Doubles rally 1, ends at frame 470 | Opponent 0.589 | Out 0.992 | The winner gate failed. The out prediction remained a review candidate and no point was awarded. |

The score report records a classified net or out only when the accepted point carries that detail. These categories cover rally-ending events. Service height, foot faults, player-net contact, and racket faults were outside this evaluation. The raw-video checks are short recorded excerpts. Full-match scoring and live performance remain unevaluated. [Video and component results](evaluation.md#recorded-video-checks)

## Implementation and run records

| What to inspect | File or run output |
| --- | --- |
| Frame-to-analytics runner and mask association | `scripts/analyze_singles.py`, `src/badminton_analysis/model/segmentation/inference/yolo.py` |
| Segmentation pilot and labels | `data/player_training_pilot/train_player.py`, `frames.json` and `trained_player/args.yaml` inside that pilot directory |
| Rally boundary refinement and learned outcomes | `scripts/refine_singles_analysis.py`, `src/badminton_analysis/rally_boundaries.py`, `src/badminton_analysis/learned_outcomes.py` |
| Training rows, splits, and checkpoint export | `scripts/train_singles_outcomes.py`, `scripts/train_action_suite.py`, `src/badminton_analysis/stroke_features.py` |
| Scoring and contact analytics | `src/badminton_analysis/match_scoring.py`, `src/badminton_analysis/video_analytics.py` |
| Evidence behind the demos | `match_analysis.json`, `score_report.json`, `analytics.json`, and `contacts.csv` in the local `data/action_analysis/singles/` and `data/action_analysis/doubles/` runs |

The project reused its segmentation adapter, court and camera-view tooling, and tracking experiments. The earlier DINOv2/HSV player-gallery and team-clustering experiments are separate from the features used by the trained winner, ending, and action heads. The local run records above identify the source code and evidence behind the reports. [Project model catalog](../docs/model-catalog.md)
