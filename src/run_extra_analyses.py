"""Follow-up analyses on top of train_value_models.py.

1. Feature-family ablation of the recent-form block. For each learner the
   hyperparameters chosen for the combined model are held fixed, and models
   are refit on the final-train block with:
     - long-term features only (reference),
     - all recent features (combined),
     - combined minus one recent family (leave-one-family-out),
     - long-term plus one recent family (add-one-family).
   Gains are relative MAE reductions vs. the long-term reference, with
   player-level bootstrap 95% CIs.
2. Error breakdowns by current value tier, days to the next valuation, and
   league group (top five leagues vs. others) for the main models.
3. Ridge recent-block contributions per test row (coefficient x standardized
   value, summed over the recent features), the linear-model analogue of the
   LightGBM SHAP sum already in test_predictions.

Outputs go to output/models/.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train_value_models import (
    COMBINED_CATEGORICAL_FEATURES,
    LONG_CATEGORICAL_FEATURES,
    LONG_NUMERIC_FEATURES,
    RECENT_NUMERIC,
    LGBMModel,
    build_model_frame,
    chronological_split,
    player_bootstrap,
    ridge_pipeline,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MODELS_OUT = ROOT / "output" / "models"
MODEL_DIR = ROOT / "models"

FAMILIES = {
    "scoring": [
        "last5_goals", "last5_assists", "last5_goals_per90", "last5_assists_per90",
        "last5_goals_per90_dev", "last5_assists_per90_dev",
    ],
    "playing_time": ["last5_minutes", "last5_minutes_per_match_dev"],
    "discipline": ["last5_yellow_cards", "last5_red_cards"],
    "availability": ["days_since_last_appearance", "last5_span_days"],
}
FAMILY_LABELS = {
    "scoring": "Scoring (goals, assists, per-90, vs. career)",
    "playing_time": "Playing time (minutes, vs. career)",
    "discipline": "Discipline (cards)",
    "availability": "Availability (days since last match, span)",
}
assert sorted(sum(FAMILIES.values(), [])) == sorted(RECENT_NUMERIC)

TOP5_LEAGUES = {"GB1", "ES1", "IT1", "L1", "FR1"}
VALUE_TIERS = [
    (0, 500_000, "under_0.5m", "< €0.5m"),
    (500_000, 2_000_000, "0.5m_to_2m", "€0.5–2m"),
    (2_000_000, 10_000_000, "2m_to_10m", "€2–10m"),
    (10_000_000, np.inf, "10m_plus", "≥ €10m"),
]
HORIZONS = [
    (0, 90, "up_to_90d", "≤ 90 days"),
    (90, 150, "91_to_150d", "91–150 days"),
    (150, 180, "151_to_180d", "151–180 days"),
    (180, np.inf, "over_180d", "> 180 days"),
]
SEED = 20261201
SAMPLES = 1000


def value_tier(values: pd.Series) -> pd.Series:
    out = pd.Series("unknown", index=values.index, dtype=object)
    for lo, hi, key, _ in VALUE_TIERS:
        out[(values >= lo) & (values < hi)] = key
    return out


def horizon_bucket(days: pd.Series) -> pd.Series:
    out = pd.Series("unknown", index=days.index, dtype=object)
    for lo, hi, key, _ in HORIZONS:
        out[(days > lo) & (days <= hi)] = key
    return out


def league_group(league: pd.Series) -> pd.Series:
    return np.where(league.isin(TOP5_LEAGUES), "top5", "other")


def gain_with_ci(player_ids, abs_ref, abs_model, rng):
    diff = abs_ref - abs_model
    _, rel = player_bootstrap(player_ids, diff, abs_ref, SAMPLES, rng)
    lo, hi = np.percentile(rel, [2.5, 97.5])
    return float(diff.sum() / abs_ref.sum()), float(lo), float(hi)


# --------------------------------------------------------------------------
# 1. Feature-family ablation
# --------------------------------------------------------------------------


def fit_predict(learner, numeric, categorical, params, train, test):
    columns = numeric + categorical
    y = train["delta_log_v"].to_numpy(dtype="float64")
    if learner == "ridge":
        model = ridge_pipeline(numeric, categorical, params["alpha"], 50)
        model.fit(train[columns], y)
    else:
        p = {k: v for k, v in params.items() if k != "n_estimators"}
        model = LGBMModel(numeric, categorical, p, params["n_estimators"], 50, SEED)
        model.fit(train[columns], y)
    return np.asarray(model.predict(test[columns]), dtype="float64")


def ablation(blocks, chosen) -> pd.DataFrame:
    train, test = blocks["final_train"], blocks["test"]
    observed = test["delta_log_v"].to_numpy(dtype="float64")
    players = test["player_id"].to_numpy()
    rows = []
    for learner in ("lgbm", "ridge"):
        params = chosen[f"{learner}_combined"]
        variants = {"long_only": [], "all_recent": list(RECENT_NUMERIC)}
        for fam, feats in FAMILIES.items():
            variants[f"drop_{fam}"] = [f for f in RECENT_NUMERIC if f not in feats]
            variants[f"only_{fam}"] = list(feats)
        abs_err = {}
        for name, recent in variants.items():
            numeric = LONG_NUMERIC_FEATURES + recent
            print(f"  {learner} {name}: {len(recent)} recent features")
            pred = fit_predict(learner, numeric, LONG_CATEGORICAL_FEATURES, params, train, test)
            abs_err[name] = np.abs(observed - pred)
        rng = np.random.default_rng(SEED)
        for name, err in abs_err.items():
            gain, lo, hi = gain_with_ci(players, abs_err["long_only"], err, rng)
            kind, _, fam = name.partition("_")
            rows.append({
                "learner": learner,
                "variant": name,
                "kind": {"long": "reference", "all": "all_recent"}.get(kind, kind),
                "family": fam if kind in ("drop", "only") else "",
                "family_label": FAMILY_LABELS.get(fam, ""),
                "n_recent_features": len(variants[name]),
                "mae": float(err.mean()),
                "gain_vs_long": gain,
                "gain_ci_low": lo,
                "gain_ci_high": hi,
            })
    out = pd.DataFrame(rows)
    full = out.loc[out["variant"] == "all_recent"].set_index("learner")["gain_vs_long"]
    out["share_of_full_gain"] = out["gain_vs_long"] / out["learner"].map(full)
    return out


# --------------------------------------------------------------------------
# 2. Breakdowns
# --------------------------------------------------------------------------


def breakdowns(pred: pd.DataFrame) -> pd.DataFrame:
    pred = pred.copy()
    pred["value_tier"] = value_tier(pred["market_value_in_eur"])
    pred["horizon"] = horizon_bucket(pred["days_to_next_valuation"])
    pred["league_group"] = league_group(pred["player_club_domestic_competition_id"])
    labels = {k: lab for *_, k, lab in VALUE_TIERS} | {k: lab for *_, k, lab in HORIZONS} | {
        "top5": "Top-5 leagues", "other": "Other leagues"}
    observed = pred["delta_log_v"].to_numpy(dtype="float64")
    rows = []
    rng = np.random.default_rng(SEED)
    for dim in ("value_tier", "horizon", "league_group"):
        for key, g in pred.groupby(dim):
            if key == "unknown" or len(g) < 50:
                continue
            idx = g.index.to_numpy()
            for learner in ("lgbm", "ridge"):
                a_long = g[f"abs_err__{learner}_long"].to_numpy()
                a_comb = g[f"abs_err__{learner}_combined"].to_numpy()
                gain, lo, hi = gain_with_ci(g["player_id"].to_numpy(), a_long, a_comb, rng)
                res_long = observed[idx] - g[f"pred__{learner}_long"].to_numpy()
                res_comb = observed[idx] - g[f"pred__{learner}_combined"].to_numpy()
                rows.append({
                    "dimension": dim,
                    "group": key,
                    "group_label": labels.get(key, key),
                    "learner": learner,
                    "observations": int(len(g)),
                    "players": int(g["player_id"].nunique()),
                    "mae_m0": float(g["abs_err__M0_no_change"].mean()),
                    "mae_long": float(a_long.mean()),
                    "mae_combined": float(a_comb.mean()),
                    "gain_vs_long": gain,
                    "gain_ci_low": lo,
                    "gain_ci_high": hi,
                    "bias_long": float(res_long.mean()),
                    "bias_combined": float(res_comb.mean()),
                })
    order = {k: i for i, (*_, k, _) in enumerate(VALUE_TIERS + HORIZONS)} | {"top5": 0, "other": 1}
    out = pd.DataFrame(rows)
    out["order"] = out["group"].map(order)
    return out.sort_values(["dimension", "learner", "order"]).drop(columns="order")


# --------------------------------------------------------------------------
# 3. Ridge recent-block contributions
# --------------------------------------------------------------------------


def ridge_recent_contributions(test: pd.DataFrame) -> pd.Series:
    pipe = joblib.load(MODEL_DIR / "ridge_combined.joblib")
    pre, reg = pipe.named_steps["preprocess"], pipe.named_steps["regressor"]
    columns = list(pre.feature_names_in_)
    X = pre.transform(test[columns])
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    names = pre.get_feature_names_out()
    recent = np.array([any(n.endswith(f"__{f}") or n.endswith(f"_{f}") for f in RECENT_NUMERIC)
                       for n in names])
    return pd.Series((X[:, recent] * reg.coef_[recent]).sum(axis=1), index=test.index)


def main() -> None:
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text())
    print("Building the modeling frame...")
    frame, _ = build_model_frame(RAW / "player_valuations.csv.gz", RAW / "players.csv.gz",
                                 RAW / "appearances.csv.gz", 5)
    blocks, *_ = chronological_split(frame, meta["validation_start_date"],
                                     meta["test_start_date"], 0.2)
    test = blocks["test"]

    print("Feature-family ablation...")
    abl = ablation(blocks, meta["chosen_hyperparameters"])
    abl.to_csv(MODELS_OUT / "feature_family_ablation.csv", index=False)
    print(abl[["learner", "variant", "mae", "gain_vs_long", "gain_ci_low", "gain_ci_high",
               "share_of_full_gain"]].round(4).to_string(index=False))

    print("Breakdowns by value tier, horizon, league group...")
    pred = pd.read_csv(MODELS_OUT / "test_predictions.csv.gz")
    br = breakdowns(pred)
    br.to_csv(MODELS_OUT / "error_breakdowns.csv", index=False)
    print(br[["dimension", "group", "learner", "observations", "mae_long", "gain_vs_long",
              "gain_ci_low", "gain_ci_high", "bias_long", "bias_combined"]].round(4)
          .to_string(index=False))

    print("Ridge recent-block contributions...")
    contrib = ridge_recent_contributions(test)
    keys = test[["player_id", "date"]].copy()
    keys["date"] = keys["date"].dt.strftime("%Y-%m-%d")
    keys["recent_block_contrib__ridge_combined"] = contrib.to_numpy()
    keys.to_csv(MODELS_OUT / "ridge_recent_contributions.csv.gz", index=False, compression="gzip")
    print(keys["recent_block_contrib__ridge_combined"].describe().round(4))


if __name__ == "__main__":
    main()
