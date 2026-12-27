# Model architecture and expected outputs

## Raw-video inference

| Component | Input | Expected output |
| --- | --- | --- |
| Court pose and line fit | RGB frame | Published YOLO11n-pose estimates 30 court landmarks. RANSAC fits the canonical 6 × 5 grid. Edge-distance refinement aligns the projected lines. The overlay and player-region filtering consume the resulting court geometry. |
| Player segmentation and tracking | RGB frames, court region | Person boxes and instance masks from YOLO11n-seg, with temporal track IDs. The video analytics convention is two active players in singles and up to four in doubles, associated with two sides. |
| Shuttle and contact perception | Frame sequence, court calibration, and tracked observations | XY shuttle trajectory with visibility, contact frame, estimated hitter, and candidate terminal point. The pinned backend provides pretrained TrackNetV3, pose, tracking, appearance re-identification, and contact inference. |
| Rally and score ledger | Rally boundaries, contact sequence, landing estimate, model probabilities, and established side/team mapping | Winner and score update when the winner clears 0.70. Ending is reported when its support clears 0.50 and it agrees with the winner logic. Otherwise the ledger can leave the ending unspecified or send the rally for review. |
| Analytics overlay and contact log | Video, tracked objects and court, ledger state, and action outputs | Annotated video, score and review state, shuttle trail, contacts, and stroke labels. The evaluated clips display the backend's stroke labels. The separately trained action models write their predictions to the contact logs wherever the required geometry is available. |

The pinned perception backend uses pretrained YOLO11n-pose, ByteTrack/BoT-SORT, published OSNet appearance weights, and a published doubles contact model. The project reused a YOLO mask adapter, court and camera-shot tooling, rally-boundary checks, and the score ledger. Earlier DINOv2/HSV gallery and team-clustering outputs were evaluated separately from rally classification. [Pinned backend](https://github.com/Ken0u/badminton-match-analyzer/tree/083ba86fbe027a0573624026cfd94f71859eecbd) · [Court-pose checkpoint](https://huggingface.co/Huydinh1205/court_yolo11n_pose)

## Seven locally trained tabular classifiers

| Head | Estimator | Inputs | Output |
| --- | --- | --- | --- |
| Original rally winner | Gradient boosting, 160 stages and 160 trees, depth 3 | 34 terminal shuttle features | Probabilities for `hitter` and `opponent`, relative to the last hitter's side |
| Original rally ending | Gradient boosting, 80 stages and 240 trees, depth 4 | 8 landing and rally features | Probabilities for `in`, `net`, and `out` |
| Winner alternative | Random forest, 128 trees | Same 34 features | Last hitter's side or opposing side |
| Ending alternative | Extra Trees, 128 trees | Same 8 features | In, net, or out |
| Stroke family | Histogram gradient boosting, up to 110 stages | 16 contact features | One of 12 normalized stroke families |
| Smash | Histogram gradient boosting, up to 125 stages | Same 16 features | Smash or other |
| Stroke side | Random forest, 120 trees | Same 16 features | Backhand or forehand |

**Winner features.** The window spans at most 10 frames before and 70 frames after the final contact and is bounded by the rally. Projection and orientation put coordinates in the last hitter's reference frame. The 34 values contain observed-frame fraction, first/last observation timing, and window length (4) plus start, end, displacement, minimum, maximum, four segment medians, and standard deviation (10 × 3). The three coordinates are oriented court x and y plus vertical image position in pixels. Projection of an airborne shuttle gives an image-derived cue.

**Ending features.** Oriented terminal x and y, three signed distances to the singles sideline, baseline and net, two combined boundary margins, and the natural logarithm of one plus the contact count. The original ending head retained its singles geometry during doubles transfer.

**Contact features.** Oriented hitter feet, contact origin and endpoint (6), feet-to-origin and origin-to-endpoint offsets (4), displacement length, clipped duration to the next contact, displacement divided by time, origin-available indicator, duration-available indicator, and log-transformed contact index (6). The displacement/time feature is a court-plane proxy. A known terminal contact can have missing duration. Stroke families are block, clear, defensive drive, defensive lift, drive, drop, lift, long serve, net, push/rush, short serve, and smash. Source labels are mapped into these families. The ShuttleSet preprocessing treats blank backhand flags as false.

**Neural fine-tunes.** The player pilot retained the pretrained YOLO11n-seg person head and fine-tuned on doubles masks. The TrackNetV3 pilot updated the output predictor of the published shuttle network. The TrackNet input stacks a background image and eight RGB frames at 512 × 288 (27 channels), and the network predicts eight heatmaps. The recorded-video pipeline used the published TrackNet weights after the pilot tied their validation result.
