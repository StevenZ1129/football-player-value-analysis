# Football Player Market-Value Change: Model Comparison

DS-GA 3001 (Visualization in Machine Learning) project. We ask whether a
player's last five appearances add predictive information, beyond a long-term
player profile, about the **next recorded change in Transfermarkt market
value**, and for which age and position groups that information helps.

## Target

```text
delta_log_v = log(next market value) - log(current market value)
```

Market values are strictly positive euro amounts, so no `+1` offset is used.
The target is conditional on a new valuation record being published: the
models predict the size and direction of the next recorded adjustment, not
when Transfermarkt will update a player.

## Data

All data come from the dcaribou Transfermarkt dataset (CC0 1.0):
<https://github.com/dcaribou/transfermarkt-datasets>. Three tables are used,
and the scripts download them into `data/raw/` when missing:

- [`player_valuations.csv.gz`](https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/player_valuations.csv.gz):
  historical valuation records and the target.
- [`players.csv.gz`](https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/players.csv.gz):
  profile attributes used for age, position, foot, and height.
- [`appearances.csv.gz`](https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/appearances.csv.gz):
  match-level minutes, goals, assists, and cards used for cumulative and
  recent-five-match features.

The dataset is refreshed regularly, so row counts can change slightly between
downloads.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python src/analyze_target_feasibility.py   # target audit -> output/
.venv/bin/python src/train_value_models.py           # models      -> output/models/
.venv/bin/python src/run_extra_analyses.py           # ablation, breakdowns -> output/models/
```

Useful options for `train_value_models.py`: `--test-start-date` (default
`2023-06-26`), `--val-start-date`, `--bootstrap-samples` (default 1000),
`--skip-lgbm`.

## Models

| Name | Learner | Features |
| --- | --- | --- |
| `M0_no_change` | none | predicts `delta_log_v = 0` |
| `ridge_long`, `lgbm_long` | Ridge / LightGBM | static profile, cumulative career performance, valuation context |
| `ridge_combined`, `lgbm_combined` | Ridge / LightGBM | the long-term features **plus** the recent-five-match block |

The recent block contains last-five minutes, goals, assists, cards, per-90
rates, the span of those five matches, days since the last appearance, and the
deviation of recent minutes/goals/assists rates from the player's career
averages. Within each learner, the long and combined models share rows,
split, preprocessing, and hyperparameter grid, so the comparison is a
feature-block ablation.

## Chronological protocol

| Block | Rule |
| --- | --- |
| tune-train | next valuation date < validation start |
| validation | current date >= validation start and next date < test start |
| final-train | next valuation date < test start |
| test | current date >= test start (2023-06-26) |

Rows whose valuation interval crosses a boundary are excluded. Hyperparameters
(Ridge `alpha`; LightGBM `num_leaves`, `min_child_samples`, early-stopped
rounds) are chosen on validation MAE only, then refit on final-train and
evaluated once on test. Every performance feature uses appearances strictly
before the current valuation date; the script asserts this.

## Outputs (`output/models/`)

- `model_metrics.csv`: MAE, RMSE, R², direction accuracy per model.
- `tuning_results.csv`: validation MAE for every hyperparameter setting.
- `subgroup_metrics.csv`: errors by age group, position, and age × position.
- `subgroup_superiority.csv`: residual superiority `T = |r_long| - |r_combined|`
  per subgroup and learner, with player-level bootstrap 95% intervals. Positive
  `T` means the recent-form block reduced error. This is the data behind the
  residual-superiority heatmap.
- `lgbm_shap_summary.csv`: mean |SHAP| per feature for `lgbm_combined`,
  overall and by age group.
- `standardized_coefficients.csv`: Ridge coefficients.
- `feature_definitions.csv`, `model_data_summary.csv`.
- `test_predictions.csv.gz` (not committed): one row per test observation with
  predictions, absolute errors, `T` per learner, and the summed SHAP of the
  recent block, for the linked player views.

From `run_extra_analyses.py`:

- `feature_family_ablation.csv`: the recent block split into four families
  (scoring, playing time, discipline, availability). Each family is dropped from,
  and separately added alone to, the long-term model; hyperparameters are fixed
  to those chosen for the combined model. Gains vs. the long-term model with
  player-level bootstrap CIs.
- `error_breakdowns.csv`: MAE, gain and bias (mean observed − predicted) by
  current value tier, days to the next valuation, and league group (top-5 vs.
  other).
- `ridge_recent_contributions.csv.gz` (not committed): per test row, the Ridge
  recent-block contribution (coefficient × standardized value, summed).

Age groups use completed years: `under_20`,
`20_to_24`, `25_to_29`, `30_plus`.

## Interactive views (`viz/`)

```bash
.venv/bin/python src/build_viz_data.py               # data for viz/ + static PNGs
python3 -m http.server 8765 --directory viz          # then open http://localhost:8765
```

`viz/index.html` (D3 v7) links two views:

- **Residual-superiority heatmap**: age group × position (plus marginals),
  with bootstrap CIs; hatching marks cells whose 95% CI includes 0.
  - Metric: MAE reduction from the recent-form block (blue/red), or the bias
    (mean observed − predicted) of the long-term or combined model
    (orange = predicted too low, purple = too high).
  - Filters: league group (top-5 leagues vs. others) and current value tier;
    every filtered cell has its own precomputed bootstrap CI, and cells with
    fewer than 50 rows are withheld.
  - Toggle LightGBM/Ridge, hover for details, click a cell to see the
    per-player distribution and the most extreme players. "Show as table"
    gives the same numbers as a table.
  - The initial view can be set in the URL, e.g.
    `?metric=biasLong&league=top5&tier=10m_plus`.
- **Linked player timeline**: click a player (or search by name) to see, on
  one time axis, minutes per appearance with the last-five mean, the
  recent-form effect on each prediction (LightGBM SHAP sum or Ridge
  coefficient × value), the recorded market value with its irregular update
  dates, and the long-term vs. combined residuals at each test-period update.
  Add `?player=<player_id>` to the URL to open a player directly, e.g.
  `?player=937958`.

The page also opens directly from disk. D3 is loaded from a CDN, so it needs
an internet connection. Static copies of the heatmap are written to
`output/figures/residual_superiority_<learner>.png`.

## Figures (`presentation/figures/`)

```bash
.venv/bin/python src/make_slide_figures.py           # result figures
.venv/bin/python src/capture_screenshots.py          # page screenshots (headless Chrome, no server)
```

`capture_screenshots.py` opens `viz/index.html` from disk and saves the
heatmap (`10_demo_heatmap_only.png`), its bias view for the long-term and
combined LightGBM models (`14_demo_bias_heatmap.png`,
`16_demo_bias_heatmap_combined.png`), the detail panel of the under-20
attacker cell in the bias view (`17_demo_bias_detail.png`) and the linked
timeline for Lamine Yamal (`18_demo_timeline_yamal.png`).

## Limitations

- Only players with at least five recorded prior appearances are modeled.
- Appearances cover the competitions in the dcaribou dataset, so "career"
  totals are career totals within that coverage.
- Player profile fields are snapshots; current/highest market value, current
  club, and contract dates are excluded because they can leak future
  information into historical rows.
- Results are predictive associations, not causal effects of form on value.
