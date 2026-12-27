# Badminton analyzer architecture

[Video demos](../README.md#video-demos) · [Datasets](datasets.md) · [Training settings](training-pipeline.md) · [Scoring and fouls](scoring-and-fouls.md) · [Evaluation](evaluation.md)

## Terms and meanings

| Term | Meaning in this project |
| --- | --- |
| Court homography | A map from image coordinates to positions on the court floor, measured in metres. |
| Segmentation mask | The pixels belonging to one player. The outline and team tint in the demo come from this mask. |
| Pose keypoints | Estimated body joints, such as shoulders and wrists, used for tracking and shot recognition. |
| Track ID and re-identification | A track ID links a player across consecutive frames. Re-identification helps associate the same player after an interruption or camera change. |
| Near and far court ends | The two halves from the camera's viewpoint. The winning court end maps back to T1 or T2 using tracked identities. |
| Contact and stroke family | A contact is a detected racket hit. Stroke family describes the action, such as smash, clear, or drop. |
| Rally and terminal position | A rally is a sequence of contacts for one point. The terminal position is where the shuttle is estimated to have come down or stopped after the last shot. |
| Model support | The score assigned to a predicted class. A threshold decides when the analyzer accepts that score. |
| Review and unclassified ending | Review leaves the score unchanged. An unclassified ending can still award a point when the winning team is supported. |
| Score ledger | The running record that counts accepted points, game wins, and match completion. |

## From video to match analysis

```mermaid
flowchart TD
    V["Recorded video<br/>Singles or doubles"] --> C["Camera views<br/>Court homography"]
    C --> P["Player pose, tracks<br/>and team IDs"]
    C --> S["TrackNetV3<br/>Shuttle position per frame"]
    P --> H["Event model<br/>Hitter, contact frame, stroke"]
    S --> H
    H --> R["Group contacts into rallies<br/>Estimate terminal shuttle position"]
    R --> W["Local winner and ending models"]
    W --> L["Score ledger<br/>Point or review"]
    P --> M["Match player masks<br/>to tracked people"]
    C --> G["Refine court lines<br/>for the overlay"]
    H --> A["Annotated video<br/>and analytics"]
    L --> A
    M --> A
    G --> A
```

The backend homography supplies court coordinates for scoring. The 30-landmark court pose, RANSAC grid fit, and painted-line refinement supply the cyan overlay in the demos.

## How player segmentation works

```mermaid
flowchart LR
    subgraph DATA ["Build and train the mask model"]
        direction TB
        F["BFMD doubles video<br/>30 candidate stills"] --> R["20 approved frames<br/>4 players per frame"]
        R --> Y["Pretrained YOLO masks<br/>Converted to normalized polygons"]
        Y --> T["17 train / 3 validation images<br/>Split by camera shot"]
        T --> W["Fine-tune YOLO11n-seg<br/>25 epochs, AdamW"]
    end
    subgraph USE ["Apply masks to the video"]
        direction TB
        I["Video frame"] --> M["YOLO11n-seg<br/>Person boxes and masks"]
        I --> P["Pose, tracking and re-ID<br/>Player IDs and positions"]
        P --> X["Project tracked feet<br/>to image coordinates"]
        M --> J["Match mask-box bottoms<br/>to the nearest tracked feet"]
        X --> J
        J --> O["Draw each mask<br/>with its player's team color"]
    end
    DATA --> USE
```

The pilot used 68 training polygons and 12 validation polygons from reviewed pretrained masks. The fine-tune matched all 12 validation reference boxes and reduced extra detections from 12 to 2. Independent mask IoU remains unevaluated. [Player segmentation documentation](../docs/modules/player-segmentation.md)

## How the analyzer gets a shot

```mermaid
flowchart LR
    F["Background + 8 RGB frames"] --> T["TrackNetV3<br/>8 shuttle heatmaps"]
    T --> S["Shuttle location, visibility,<br/>and motion over time"]
    P["Tracked player pose<br/>2 slots singles / 4 doubles"] --> E["Published event model<br/>Temporal convolutions + bidirectional GRU"]
    S --> E
    E --> C["Contact peak<br/>Source frame + hitter ID"]
    E --> H["Shot family, stroke side,<br/>and serve subtype"]
    H --> V["Labels in the video"]
    C --> G["Contact geometry<br/>Feet, hit, endpoint, timing"]
    G --> M["Three local classifiers<br/>Stroke family, smash, forehand/backhand"]
    M --> L["Separate predictions<br/>in the contact log"]
```

The published event models detect hits from pose and shuttle motion. The three local action classifiers take an already detected contact and use its geometry to label the action.

## How the seven local classifiers were trained

```mermaid
flowchart LR
    B["BFMD singles<br/>Score increment labels winner"] --> W["34 final-shuttle features<br/>647 train rallies"]
    E["ShuttleSet singles<br/>Annotated terminal reason and location"] --> R["8 court-margin and rally features<br/>2,643 train rallies"]
    S["ShuttleSet singles<br/>Annotated shot type and backhand flag"] --> C["16 contact geometry features<br/>27,720 train contacts per head"]
    W --> A["Winner<br/>Boosted trees + random forest"]
    R --> F["Ending<br/>Boosted trees + Extra Trees"]
    C --> H["Stroke family and smash<br/>Histogram gradient boosting"]
    C --> I["Stroke side<br/>Random forest"]
    A --> V["Held-out singles matches<br/>and frozen S2 Doubles transfer"]
    F --> V
    H --> V
    I --> V
```

| Inputs | What each vector contains | Predicted labels |
| --- | --- | --- |
| 34 winner features | Final shuttle window, from up to 10 frames before to 70 frames after the final hit. Visibility, timing, and trajectory statistics in the hitter's reference frame. | Last hitter's side or opposing side |
| 8 ending features | Terminal x/y, signed distances to the singles sidelines, baseline and net, two combined margins, and log contact count. | In, net, or out |
| 16 contact features | Hitter feet, origin, endpoint, offsets, displacement, timing, speed proxy, availability flags, and rally position. | One of 12 stroke families, smash/other, and forehand/backhand |

The two original heads use log-loss gradient boosting with learning rate 0.06. Winner and ending model depth and tree counts were selected on match-disjoint validation sets, then exported as JSON. The five comparisons and action classifiers were exported as Joblib checkpoints. The segmentation fine-tune used images. The seven classifiers above used feature rows from annotations or cached trajectories. [Full optimizer settings and checkpoint hashes](training-pipeline.md)

## How a rally adds a point

```mermaid
flowchart TD
    R["Completed rally<br/>Last hitter + terminal shuttle estimate"] --> A{"Enough visual evidence<br/>to run the winner model?"}
    A -->|No| X["Send to review<br/>No point"]
    A -->|Yes| B{"Winner support at least 0.70?"}
    B -->|No| X
    B -->|Yes| C{"Does the winning court end<br/>resolve to T1 or T2?"}
    C -->|No| X
    C -->|Yes| D{"Ending support at least 0.50<br/>and agrees with winner?"}
    D -->|Yes| E["Record in, net, or out"]
    D -->|No| F["Record an unclassified ending"]
    E --> P["Ledger records the rally once<br/>and adds one point to the winning team"]
    F --> P
```

The demo ledger uses 21-point games, a two-point winning margin, a 30-point cap, and a best-of-three match. In the winner/ending agreement check, `in` implies that the last hitter won. `net` or `out` implies that the opposing side won.

| Demo rally | Top winner score | Top ending score | Result |
| --- | ---: | --- | --- |
| Singles 1 | Last hitter 0.889 | In 0.990 | One point to T2 |
| Singles 2 | Last hitter 0.556 | Net 0.728 | Review, no point |
| Doubles 1 | Opponent 0.589 | Out 0.992 | Review, no point |

[Component metrics, confusion matrices, and video checks](evaluation.md) · [Detailed implementation walkthrough](https://github.com/Aryan-coder-student/Badminton-Analytics-Yolov8/blob/0d512121e3abd8da5ac7730a32085b361ceef792/results/model-architecture.md)
