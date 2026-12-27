# How the analyzer calculates points, winners, and fouls

The analyzer counts **one point per accepted rally**. A rally may contain many shots. After the last shot, the winner model estimates which side won and the ending model estimates whether the shuttle was in, out, or stopped at the net. An uncertain winner leaves the score unchanged.

[Architecture and terms](model-architecture.md#terms-and-meanings) · [Video demos](../README.md#video-demos) · [Evaluation](evaluation.md)

## From rally to point

```mermaid
flowchart TD
    A["Find the last contact<br/>and estimate the terminal shuttle location"] --> B{"Usable court, hitter,<br/>and shuttle evidence?"}
    B -->|No| X["Review<br/>No point"]
    B -->|Yes| C["Winner model scores<br/>last hitter's side and opposing side"]
    C --> D{"Top winner score<br/>at least 0.70?"}
    D -->|No| X
    D -->|Yes| E["Find the winning court end<br/>and identify its team"]
    E --> F{"Team resolved and<br/>final support check passed?"}
    F -->|No| X
    F -->|Yes| G{"Ending score at least 0.50<br/>and agrees with the winner?"}
    G -->|Yes| H["Record in, net, or out"]
    G -->|No| I["Record unclassified ending"]
    H --> J["Ledger adds one point<br/>if the match is still open"]
    I --> J
```

1. **Find the rally end.** The analyzer groups racket contacts using serve evidence, timing gaps, and camera-view changes. A visible descent followed by a sustained stop can supply a missing rally-end boundary. If the shuttle track simply disappears in the air, the ending goes to review.
2. **Predict the winning side.** The trained winner model takes 34 features summarizing the shuttle's last trajectory, including timing, visibility, court position, and movement. The window is bounded by the rally and can span up to 10 frames before and 70 after the last detected contact. The model returns scores for `hitter` and `opponent`. In doubles these mean the last hitter's **team** and the other team.
3. **Identify the team.** The winner prediction first maps to the near or far court end. The system tallies identified players' teams at that end over the rally's contacts. A unique majority resolves the winner to T1 or T2. Missing or tied votes lead to review. The runner also applies its final minimum-support check, whose default is 0.65. The trained winner model's 0.70 threshold is already applied upstream.
4. **Update the score.** The ledger processes finished rallies in source-frame order. A supported result awards the winning team one point. A review adds zero points. The same rally ID cannot score twice. The overlay uses the ledger's score. BFMD score annotations provided labels during training.

## How in, net, and out are calculated

The backend follows the shuttle after the last racket contact and uses its descent or rest to estimate the terminal position. A court homography projects that position from image pixels to court metres. The ending classifier gets eight values derived from the oriented terminal position, its signed margins to the singles sideline, baseline and net, two combinations of those margins, and the number of contacts. For example, the sideline margin is the smaller of the distances to the left and right singles sidelines. A negative margin is evidence that the estimated position was beyond a sideline.

The trained classifier combines those features into scores for all three classes. It keeps the top ending label when its score is at least **0.50** and it fits the independently predicted winner. A location near the net is one input to the model. The ending head was trained on singles and retains the singles sideline features in doubles.

| Ending | What the label means | Compatible winner |
| --- | --- | --- |
| **In** | The last shot was predicted to land in and end the rally in the hitter's favor. | Last hitter's side |
| **Out** | The last shot was predicted to land outside the court. | Opposing side |
| **Net** | The last shot was predicted to get caught in the net or fail to cross it. | Opposing side |
| **Unclassified** | The winning team passed the point checks, but the ending score was too low or its label disagreed with the winner. | The resolved team still receives one point. |
| **Review** | The system could not resolve and accept a winner. Ending evidence, if available, can still appear as a candidate in the analytics. | No point is awarded. |

The score report's `faults_called` counter increases by one only when the ledger **awards a point** and its accepted ending is `net` or `out`. An out or net candidate shown during review does not enter that count. Here, net refers to the shuttle failing to cross. Service-height, foot, player-net-contact, and racket faults are outside the trained ending model's coverage.

## How the ledger decides game and match winners

Every analyzed clip starts at 0–0. The current ledger does not recover the score from earlier footage or the broadcast graphic.

| Setting | Win a game | Point cap | Win the match |
| --- | --- | ---: | --- |
| Default 21-point format | Reach at least 21 points and lead by at least two, or reach the cap | 30 | Win two games |
| Optional 15-point format | Reach at least 15 points and lead by at least two, or reach the cap | 21 | Win two games |

At 20–20, an accepted point makes it 21–20 and the game continues. A second point for the same team makes it 22–20 and wins the game. At 29–29, the next point wins the game at 30–29. Once a game is won, the next accepted rally begins the next game's score. After either team wins its second game, the ledger stops awarding points.

## Worked calls from the saved videos

Scores below are the top model outputs for each rally.

| Rally | Winner score | Ending score | Point decision | Added to foul count |
| --- | --- | --- | --- | ---: |
| Singles 1 | Last hitter 0.889 | In 0.990 | T2 receives one point. | 0 |
| Singles 2 | Last hitter 0.556 | Net 0.728 | Winner below 0.70. Score stays unchanged. | 0 |
| Doubles 1 | Opponent 0.589 | Out 0.992 | Winner below 0.70. Score stays unchanged. | 0 |

For comparison, if the opponent scores **0.84** and the ending is **out at 0.91**, the two models agree. If that opposing side maps to T1 and the match is open, T1 gets one point and the out-fault total increases by one.

[Confusion matrices and measured accuracy](evaluation.md) · [How the models were trained](training-pipeline.md)
