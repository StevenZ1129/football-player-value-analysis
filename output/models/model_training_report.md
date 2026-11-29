# Model training report

## Prediction task

The target is `delta_log_v = log(V_t+1) - log(V_t)`, where `V_t+1` is the
next recorded valuation for the same player. Every performance feature is
calculated from appearances strictly before the current valuation date `t`.
Data: dcaribou Transfermarkt dataset only.

## Models

- `M0_no_change`: predicts zero for every observation.
- `*_long`: static profile, cumulative career performance, valuation context.
- `*_combined`: all long-term inputs plus the recent-five-match block (last-five
  totals and per-90 rates, span of the five matches, days since the last
  appearance, and recent-minus-career deviations).

Two learners, Ridge and LightGBM. Within each learner the long and combined
models share rows, split, preprocessing, and hyperparameter grid; the recent
block is the only design difference.

## Chronological split

| Block | Rule | Rows | Players |
| --- | --- | ---: | ---: |
| tune-train | next date < 2021-06-28 | 149,524 | 15,151 |
| validation | date >= 2021-06-28, next date < 2023-06-26 | 40,522 | 12,782 |
| final-train | next date < 2023-06-26 | 201,339 | 17,623 |
| test | date >= 2023-06-26 | 53,600 | 11,205 |

9,763 rows whose interval crosses the test boundary are excluded from the final
fit; 11,293 rows crossing the validation boundary are excluded from tuning.

The median gap between the last prior appearance and the valuation date is 45
days, but 34% of modeling rows have a gap above 180 days, so "last five
matches" can be stale. `days_since_last_appearance` is the strongest recent
feature by mean |SHAP|.

## Hyperparameter selection (validation MAE)

| Model | Grid | Chosen |
| --- | --- | --- |
| Ridge (both) | alpha 1 to 3,000,000 | alpha = 100,000 |
| LightGBM long | objective {L2, L1} x num_leaves {31, 63, 127} x min_child_samples {50, 200}, lr 0.03, early stopping | L1, 31 leaves, 200, 152 rounds |
| LightGBM combined | same | L1, 31 leaves, 50, 208 rounds |

## Test results

| Model | MAE | RMSE | R-squared | Direction accuracy |
| --- | ---: | ---: | ---: | ---: |
| M0 no change | 0.1944 | 0.2925 | -0.002 | 28.8% |
| Ridge long | 0.1775 | 0.2610 | 0.202 | 53.4% |
| Ridge combined | 0.1764 | 0.2595 | 0.211 | 54.3% |
| LightGBM long | 0.1733 | 0.2654 | 0.175 | 54.9% |
| LightGBM combined | 0.1717 | 0.2625 | 0.193 | 55.6% |

LightGBM uses an L1 objective chosen on validation MAE, so it trades some RMSE
for lower MAE.

Gain from the recent block, `T = |r_long| - |r_combined|`, with player-level
bootstrap 95% intervals (1,000 resamples):

| Learner | Mean T | Relative MAE gain |
| --- | --- | --- |
| Ridge | 0.00116 [0.00094, 0.00138] | 0.65% [0.53%, 0.78%] |
| LightGBM | 0.00157 [0.00133, 0.00183] | 0.91% [0.76%, 1.06%] |

The gain is small but its interval excludes zero for both learners. By
subgroup (LightGBM), it is largest for under-20 players (2.3%) and 20-24
(1.4%), smaller for 25-29 (0.5%), and indistinguishable from zero for 30+.
Full tables: `subgroup_superiority.csv`.

## Follow-up analyses (`run_extra_analyses.py`)

**Which part of recent form helps.** Long-term model plus one recent feature
family (hyperparameters fixed to the combined model's), MAE reduction vs. the
long-term model:

| Family | LightGBM | Ridge |
| --- | --- | --- |
| All recent features | +0.93% [0.80, 1.07] | +0.65% [0.53, 0.78] |
| Availability (days since last match, span) | +0.54% [0.42, 0.67] | −0.12% [−0.15, −0.09] |
| Playing time (minutes, vs. career) | +0.50% [0.41, 0.58] | +0.64% [0.54, 0.75] |
| Scoring (goals, assists, per 90, vs. career) | +0.20% [0.14, 0.26] | +0.28% [0.21, 0.35] |
| Discipline (cards) | +0.03% [−0.03, 0.08] | +0.00% |

**When it helps (LightGBM).** By days to the next valuation: ≤ 90 days +2.5%,
91–150 days +1.8%, 151–180 days −0.5%, > 180 days −0.7%. By current value:
< €0.5m +0.4%, €0.5–2m +0.7%, €2–10m +1.1%, ≥ €10m +2.0%. Top-5 leagues +1.3%,
other leagues +0.7%.

**Bias.** Mean observed − predicted (LightGBM, long-term → combined): under 20
+0.185 → +0.184, 20–24 +0.089 → +0.084, 25–29 +0.024 → +0.028, 30+ −0.021 →
−0.021. Young players' rises are under-predicted by both models; recent form
does not remove this.

## Interpretation limits

The target is conditional on another valuation record occurring. The model
does not predict when Transfermarkt will issue that record. Player profile
fields are snapshot attributes; current/highest market value and current club
are excluded because they can reveal future information. Both learned models
use only players with five earlier recorded appearances.
