# Team 8 final presentation: slide plan and speaker notes

Generated from `presentation/deck/Team8_Final_Presentation.pptx` (built by `src/build_deck.py`); the speaker notes in the deck are the source of truth.
Structure follows the six required parts: overview, data & methodology, visualization design, implementation & demo, key findings, team contributions.

| # | Section | Slide | Time |
|---|---|---|---|
| 1 |  | When Does Recent Performance Improve Predictions of Football Player Market-Value Changes? | 0:10 |
| 2 | 1 · Project Overview | Project overview | 0:30 |
| 3 | 2 · Data & Methodology | Data and prediction target | 0:35 |
| 4 | 2 · Data & Methodology | Methodology: models and evaluation protocol | 0:35 |
| 5 | 3 · Visualization Design | Design: residual-superiority heatmap | 0:45 |
| 6 | 3 · Visualization Design | Design: linked views and player timeline | 0:45 |
| 7 | 4 · Implementation & Demo | Implementation: from raw tables to a linked web view | 0:30 |
| 8 | 4 · Implementation & Demo | Live demo | 1:00 |
| 9 | 5 · Key Findings & Insights | Finding 1: a small but reliable overall gain | 0:30 |
| 10 | 5 · Key Findings & Insights | Finding 2: gains concentrate in young players | 0:35 |
| 11 | 5 · Key Findings & Insights | Finding 3: minutes and availability, not goals | 0:30 |
| 12 | 5 · Key Findings & Insights | Finding 4: near-term updates and valuable players | 0:20 |
| 13 | 5 · Key Findings & Insights | Finding 5: young players are predicted too low | 0:25 |
| 14 | 5 · Key Findings & Insights | Limitations and evaluation | 0:15 |
| 15 | 6 · Team Contributions | Team contributions | 0:20 |
| 16 |  | Takeaways | 0:15 |
| 17 | Backup | Backup: the same heatmap for Ridge | – |
| 18 | Backup | Backup: gain and SHAP share by age | – |
| 19 | Backup | Backup: what the model uses (SHAP) | – |
| | | **Total (main slides)** | **8:00** |

## Speaker notes

### 1. When Does Recent Performance Improve Predictions of Football Player Market-Value Changes?

We asked whether a player's last five matches help predict their next market-value change and, more importantly for this class, for whom it helps, using visualization to find out.

### 2. Project overview

Problem: a single global score such as MAE or R-squared hides local failures. Motivation: market values are public, updated irregularly, and analysts care whether recent form moves them. Objective: a controlled comparison plus linked visual views that answer not only whether recent form helps but where and for whom.

### 3. Data and prediction target

Each row is one valuation date tau_j for one player. The target is the change in log market value to the NEXT RECORDED valuation. All features use only data strictly before tau_j, and the code asserts this. The target is balanced: 36% up, 33% down, 31% unchanged; median gap to the next update is 168 days.

### 4. Methodology: models and evaluation protocol

The only difference between long-term and combined within a learner is the recent-form block, so this is a feature-block ablation. The split is by time: training targets are fully observed before validation, validation before test, and intervals crossing a boundary are dropped. T is the key paper's residual-superiority target: positive means recent form reduced the error for that row.

### 5. Design: residual-superiority heatmap

Why a heatmap: the question is two categorical factors (age, position) and one signed quantity, so a grid with color is the most compact encoding, and the margins give the one-dimensional answers. Why diverging: the sign matters, helps versus hurts, so zero is a neutral gray. Why hatching: a small cell with a big color can be noise; texture flags that without removing information. Why withhold sparse cells: coloring a cell with 20 rows would invite over-reading. The bias metric uses a second diverging palette (orange = predicted too low, purple = too high) so it cannot be confused with the gain view.

### 6. Design: linked views and player timeline

The heatmap answers where; the timeline answers why for this player. Panels are juxtaposed on one time axis because minutes, euros and log errors have different units. Residuals appear at the date the next valuation is published, which is when the error becomes knowable. The recent-form effect panel is the local explanation from the proposal: for each prediction, how much the recent-form block pushed it up or down. The color code for the two models is the same across every chart.

### 7. Implementation: from raw tables to a linked web view

Scripts: train_value_models.py builds features and trains and evaluates the models; build_viz_data.py turns results into compact data for the browser; the page in viz/ is plain HTML, CSS and D3 with no backend, so it opens directly from disk. Timelines are sharded so the page loads only the selected player's history.

### 8. Live demo

Live: run  python3 -m http.server 8765 --directory viz  and open localhost:8765; if it fails, talk over these screenshots. 1) Hover Under 20 Attack, then switch the metric to bias: young players are predicted too low. 2) Filter top-5 leagues and value at least 10m: gains get larger. 3) Click a cell: most players change little, a few a lot. 4) Click a player; the recent-form effect panel shows how the last five matches moved each prediction. Default example Justin Kalumba, right winger in Ligue 1: 7 test updates, mean absolute residual 0.446 long-term vs 0.397 with recent form. 5) Hover the timeline: the crosshair aligns minutes, the valuation update and both residuals.

### 9. Finding 1: a small but reliable overall gain

Small but real. Direction accuracy rises from 28.8% for M0 to 55.6% for LightGBM plus last 5. Stopping here, we would say recent form barely matters; the heatmap shows why that is wrong for some players.

### 10. Finding 2: gains concentrate in young players

Read it top to bottom: the benefit fades with age, and it holds across positions for players under 25. Under 20 overall: +2.3%. The 30+ row is hatched everywhere: no reliable effect.

### 11. Finding 3: minutes and availability, not goals

We refit the model adding one recent feature family at a time. Whether and how much a player has been playing explains the gain; scoring adds little and discipline nothing. Dropping availability halves LightGBM's gain; dropping playing time removes three quarters of Ridge's.

### 12. Finding 4: near-term updates and valuable players

Recent form matters for the next update when it comes soon, and for expensive players whose recent matches are closely watched. Over longer horizons the last five matches are old news by the time the value is updated.

### 13. Finding 5: young players are predicted too low

Switching the heatmap to the bias metric shows a different problem: both models systematically under-predict how much young players rise, about 20 percent, and slightly over-predict players over 30. Recent form barely changes this, so the gap is not about missing recent matches; it points to factors outside our features.

### 14. Limitations and evaluation

Be upfront about the selection effect and stale match histories. Evaluation of the interface with users has not been done yet; only the models are evaluated, on a held-out test period.

### 15. Team contributions

Each member names their own part in one sentence. Ishanvi's and Lisa's entries are taken from the roles in our Nov 3 project update and must be confirmed.

### 16. Takeaways

Recap in three sentences: small but real overall; concentrated where it should be; and a bias that recent form cannot fix. Then open for questions. Likely questions and answers are in presentation/slides_outline.md.

### 17. Backup: the same heatmap for Ridge

Ridge agrees on the main pattern: positive under 30, negative at 30+ (-0.4%, CI -0.8 to -0.1). Ridge alpha 100,000.

### 18. Backup: gain and SHAP share by age

Two independent views agree: what the model gains (error reduction) and what it uses (SHAP share, 24% under 20 down to 11% at 30+). For veterans the long-term profile already says most of it; being on the pitch at all carries signal.

### 19. Backup: what the model uses (SHAP)

LightGBM uses an L1 objective, 31 leaves, 152 and 208 boosting rounds for the long-term and combined models, learning rate 0.03.

## Likely questions

| Question | Answer |
|---|---|
| Is +0.9% meaningful? | It is small on average, but the player-level bootstrap CI excludes 0, and it is +2.3% under 20. The visualization exists to show that the average hides this. |
| Why not a random split? | Valuations are time-ordered; a random split leaks future information. We used train → validation → test by date and dropped intervals that cross a boundary. |
| Why LightGBM's RMSE is worse than Ridge's | Validation selected an L1 (MAE) objective, which trades RMSE for MAE. |
| Why are 31% of changes zero? | The dataset contains consecutive valuation records with the same value. We keep them as real outcomes; M0 predicts exactly this case, which is why it is a strong baseline. |
| Does form *cause* value changes? | No claim. Both target and features are observational, and a transfer or injury can drive both. |
| Why bootstrap by player? | Rows from the same player are correlated; resampling players keeps the intervals honest. |
| Why are young players predicted too low? | Both models under-predict under-20 changes by about 0.18 log points; recent form barely changes it. Young players' values rise in jumps (transfers, breakthroughs) our features do not capture, and LightGBM's L1 objective predicts the median change. |
| Which part of recent form matters? | Playing time and availability (days since last match). Goals and assists add 0.2–0.3%; cards nothing (feature-family ablation). |
| Why is under-20 GK empty? | Fewer than 50 test rows; we withhold the cell instead of coloring noise. |
