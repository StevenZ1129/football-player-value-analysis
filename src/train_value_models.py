"""Train baseline, long-term, and combined player-value regression models.

The prediction target is the next recorded market-value adjustment:

    delta_log_v = log(V_{i,t+1}) - log(V_{i,t})

Market values are strictly positive euro amounts, so the plain log ratio is
used (no +1 offset).

Two learners are evaluated, Ridge regression and LightGBM.  Within each
learner, the long-term and combined models use the same rows, chronological
split, preprocessing, and hyperparameter grid.  The combined model differs only
by adding the recent-form block computed from the five appearances strictly
before the current valuation date.  This makes the comparison an interpretable
ablation of the incremental value of recent form.

Chronological protocol (train / validation / test):

- tuning-train: next valuation recorded before the validation start date
- validation:   current date >= validation start and next date < test start
- final-train:  next valuation recorded before the test start date
- test:         current date >= test start

Hyperparameters are selected on validation MAE only.  The selected
configuration is refit on the final-train block and evaluated once on test.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import urllib.request
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from analyze_target_feasibility import prepare_target

# lightgbm>=4.6 deprecates fit(eval_set=...) in favor of eval_X/eval_y, which
# older 4.x versions lack.  Keep eval_set for compatibility and silence it.
warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")


DATA_BASE_URL = (
    "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
)
SOURCE_URLS = {
    "player_valuations": f"{DATA_BASE_URL}/player_valuations.csv.gz",
    "players": f"{DATA_BASE_URL}/players.csv.gz",
    "appearances": f"{DATA_BASE_URL}/appearances.csv.gz",
}

STATIC_NUMERIC = ["age_years", "height_in_cm"]
STATIC_CATEGORICAL = [
    "position",
    "sub_position",
    "foot",
    "country_of_citizenship",
]
LONG_TERM_NUMERIC = [
    "career_matches",
    "career_minutes",
    "career_goals",
    "career_assists",
    "career_yellow_cards",
    "career_red_cards",
    "career_goals_per90",
    "career_assists_per90",
    "career_minutes_per_match",
]
CONTEXT_NUMERIC = [
    "log_market_value",
    "previous_delta_log_v",
    "days_since_previous_valuation",
    "valuation_count_prior",
    "has_previous_valuation",
]
CONTEXT_CATEGORICAL = [
    "player_club_domestic_competition_id",
    "valuation_month",
]
LAST_FIVE_NUMERIC = [
    "last5_minutes",
    "last5_goals",
    "last5_assists",
    "last5_yellow_cards",
    "last5_red_cards",
    "last5_goals_per90",
    "last5_assists_per90",
    "last5_span_days",
]
# Recency and deviation-from-career features.  They describe recent form, so
# they belong to the recent block that the ablation adds.
RECENT_DERIVED_NUMERIC = [
    "days_since_last_appearance",
    "last5_minutes_per_match_dev",
    "last5_goals_per90_dev",
    "last5_assists_per90_dev",
]
RECENT_NUMERIC = LAST_FIVE_NUMERIC + RECENT_DERIVED_NUMERIC

LONG_NUMERIC_FEATURES = STATIC_NUMERIC + LONG_TERM_NUMERIC + CONTEXT_NUMERIC
LONG_CATEGORICAL_FEATURES = STATIC_CATEGORICAL + CONTEXT_CATEGORICAL
COMBINED_NUMERIC_FEATURES = LONG_NUMERIC_FEATURES + RECENT_NUMERIC
COMBINED_CATEGORICAL_FEATURES = LONG_CATEGORICAL_FEATURES

FEATURE_SETS = {
    "long": (LONG_NUMERIC_FEATURES, LONG_CATEGORICAL_FEATURES),
    "combined": (COMBINED_NUMERIC_FEATURES, COMBINED_CATEGORICAL_FEATURES),
}

APPEARANCE_STATS = [
    "minutes_played",
    "goals",
    "assists",
    "yellow_cards",
    "red_cards",
]

# Spelling variants of the same country in the players table.
COUNTRY_ALIASES = {"Türkiye": "Turkey"}

# Age bands from the proposal, based on completed years of age.
AGE_BINS = [-np.inf, 20, 25, 30, np.inf]
AGE_LABELS = ["under_20", "20_to_24", "25_to_29", "30_plus"]

RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 300_000.0, 1_000_000.0, 3_000_000.0]
LGBM_GRID = [
    {"objective": objective, "num_leaves": leaves, "min_child_samples": child}
    for objective in ("regression", "regression_l1")
    for leaves in (31, 63, 127)
    for child in (50, 200)
]
LGBM_FIXED = {
    "metric": "l1",
    "learning_rate": 0.03,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "n_jobs": -1,
    "verbose": -1,
}
LGBM_MAX_ROUNDS = 3000
LGBM_EARLY_STOPPING = 100


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    raw_dir = project_root / "data" / "raw"
    parser = argparse.ArgumentParser(
        description=(
            "Train M0 and long-term vs long-term plus last-five-match models "
            "(Ridge and LightGBM) for the next recorded market-value adjustment."
        )
    )
    parser.add_argument(
        "--valuations-path", type=Path, default=raw_dir / "player_valuations.csv.gz"
    )
    parser.add_argument("--players-path", type=Path, default=raw_dir / "players.csv.gz")
    parser.add_argument(
        "--appearances-path", type=Path, default=raw_dir / "appearances.csv.gz"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=project_root / "output" / "models"
    )
    parser.add_argument("--model-dir", type=Path, default=project_root / "models")
    parser.add_argument(
        "--test-start-date",
        type=str,
        default="2023-06-26",
        help="First current-valuation date in the test block (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--val-start-date",
        type=str,
        default=None,
        help=(
            "First current-valuation date in the validation block. If omitted, "
            "chosen so that about --val-fraction of the final-train rows have "
            "a current date on or after it."
        ),
    )
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument(
        "--min-prior-matches",
        type=int,
        default=5,
        help="Require this many appearances strictly before the valuation date.",
    )
    parser.add_argument(
        "--min-category-frequency",
        type=int,
        default=50,
        help="Minimum training frequency for a separate category level.",
    )
    parser.add_argument(
        "--direction-threshold",
        type=float,
        default=0.01,
        help="Absolute delta-log band treated as no material change.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=1000,
        help="Player-level bootstrap resamples for error-difference intervals.",
    )
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument(
        "--skip-lgbm", action="store_true", help="Train only the Ridge learner."
    )
    args = parser.parse_args()
    if not 0 < args.val_fraction < 0.5:
        parser.error("--val-fraction must be between 0 and 0.5")
    if args.min_prior_matches < 1 or args.min_prior_matches > 5:
        parser.error("--min-prior-matches must be between 1 and 5")
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be at least 100")
    return args


def download_if_missing(url: str, destination: Path) -> None:
    """Download a source file without replacing an existing nonempty raw file."""
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Using existing raw file: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "player-value-model-training/1.0"},
    )
    print(f"Downloading {url}")
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            with temporary_path.open("wb") as output_file:
                shutil.copyfileobj(response, output_file)
        temporary_path.replace(destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    print(f"Saved raw file: {destination}")


def load_players(path: Path) -> pd.DataFrame:
    columns = [
        "player_id",
        "name",
        "date_of_birth",
        "position",
        "sub_position",
        "foot",
        "height_in_cm",
        "country_of_citizenship",
    ]
    players = pd.read_csv(path, compression="gzip", usecols=columns, low_memory=False)
    players["player_id"] = pd.to_numeric(players["player_id"], errors="coerce")
    players["date_of_birth"] = pd.to_datetime(
        players["date_of_birth"], errors="coerce"
    )
    players["height_in_cm"] = pd.to_numeric(
        players["height_in_cm"], errors="coerce"
    )
    players.loc[players["height_in_cm"] <= 0, "height_in_cm"] = np.nan
    players["country_of_citizenship"] = players["country_of_citizenship"].replace(
        COUNTRY_ALIASES
    )
    # The source uses the literal string "Missing" for unknown positions.
    players.loc[players["position"] == "Missing", "position"] = np.nan
    players = players.dropna(subset=["player_id"]).copy()
    players["player_id"] = players["player_id"].astype("int64")
    players = players.drop_duplicates("player_id", keep="last")
    return players


def safe_per90(numerator: pd.Series, minutes: pd.Series) -> pd.Series:
    result = np.zeros(len(numerator), dtype="float64")
    valid = minutes.to_numpy(dtype="float64") > 0
    result[valid] = (
        numerator.to_numpy(dtype="float64")[valid]
        * 90.0
        / minutes.to_numpy(dtype="float64")[valid]
    )
    return pd.Series(result, index=numerator.index)


def load_appearance_snapshots(path: Path) -> pd.DataFrame:
    """Create cumulative and rolling-five features at every appearance date."""
    columns = ["appearance_id", "player_id", "date", *APPEARANCE_STATS]
    appearances = pd.read_csv(
        path,
        compression="gzip",
        usecols=columns,
        low_memory=False,
    )
    appearances["date"] = pd.to_datetime(appearances["date"], errors="coerce")
    appearances["player_id"] = pd.to_numeric(
        appearances["player_id"], errors="coerce"
    )
    appearances = appearances.dropna(subset=["player_id", "date"]).copy()
    appearances["player_id"] = appearances["player_id"].astype("int64")
    appearances = appearances.drop_duplicates("appearance_id", keep="last")

    for column in APPEARANCE_STATS:
        appearances[column] = (
            pd.to_numeric(appearances[column], errors="coerce")
            .fillna(0.0)
            .astype("float64")
        )

    appearances = appearances.sort_values(
        ["player_id", "date", "appearance_id"]
    ).reset_index(drop=True)
    grouped = appearances.groupby("player_id", sort=False)
    appearances["career_matches"] = grouped.cumcount().add(1).astype("int32")

    for statistic in APPEARANCE_STATS:
        career_name = f"career_{statistic.replace('_played', '')}"
        appearances[career_name] = grouped[statistic].cumsum()
        rolling = (
            grouped[statistic]
            .rolling(window=5, min_periods=1)
            .sum()
            .reset_index(level=0, drop=True)
        )
        last_five_name = f"last5_{statistic.replace('_played', '')}"
        appearances[last_five_name] = rolling

    appearances["last5_matches_observed"] = np.minimum(
        appearances["career_matches"], 5
    ).astype("int8")
    appearances["last5_span_days"] = (
        appearances["date"] - grouped["date"].shift(4)
    ).dt.days
    appearances["last5_span_days"] = appearances["last5_span_days"].fillna(0.0)

    appearances["career_goals_per90"] = safe_per90(
        appearances["career_goals"], appearances["career_minutes"]
    )
    appearances["career_assists_per90"] = safe_per90(
        appearances["career_assists"], appearances["career_minutes"]
    )
    appearances["career_minutes_per_match"] = (
        appearances["career_minutes"] / appearances["career_matches"]
    )
    appearances["last5_goals_per90"] = safe_per90(
        appearances["last5_goals"], appearances["last5_minutes"]
    )
    appearances["last5_assists_per90"] = safe_per90(
        appearances["last5_assists"], appearances["last5_minutes"]
    )
    snapshot_columns = [
        "player_id",
        "date",
        "career_matches",
        "last5_matches_observed",
        *LONG_TERM_NUMERIC[1:],
        *LAST_FIVE_NUMERIC,
    ]
    snapshots = appearances[snapshot_columns].rename(
        columns={"date": "appearance_date"}
    )
    return snapshots


def add_valuation_features(
    values: pd.DataFrame, target: pd.DataFrame
) -> pd.DataFrame:
    values = values.copy()
    values["valuation_count_prior"] = (
        values.groupby("player_id", sort=False).cumcount().astype("int32")
    )
    values["days_since_previous_valuation"] = (
        values["date"] - values["previous_date"]
    ).dt.days
    values["log_market_value"] = np.log(values["market_value_in_eur"])
    values["has_previous_valuation"] = values["previous_date"].notna().astype("int8")
    values["valuation_month"] = values["date"].dt.month.astype("Int64").astype("string")
    latest_date_by_player = values.groupby("player_id")["date"].max()

    added_columns = [
        "player_id",
        "date",
        "valuation_count_prior",
        "days_since_previous_valuation",
        "log_market_value",
        "has_previous_valuation",
        "valuation_month",
    ]
    frame = target.drop(
        columns=[
            column
            for column in added_columns[2:]
            if column in target.columns
        ],
        errors="ignore",
    ).merge(values[added_columns], on=["player_id", "date"], how="left")
    frame["is_latest_recorded_target"] = (
        frame["next_date"] == frame["player_id"].map(latest_date_by_player)
    )
    return frame


def add_recent_derived_features(frame: pd.DataFrame) -> None:
    """Recency of the last appearance and recent form relative to career."""
    frame["days_since_last_appearance"] = (
        frame["date"] - frame["appearance_date"]
    ).dt.days.astype("float64")
    frame["last5_minutes_per_match_dev"] = (
        frame["last5_minutes"] / 5.0 - frame["career_minutes_per_match"]
    )
    frame["last5_goals_per90_dev"] = (
        frame["last5_goals_per90"] - frame["career_goals_per90"]
    )
    frame["last5_assists_per90_dev"] = (
        frame["last5_assists_per90"] - frame["career_assists_per90"]
    )


def age_group(age_years: pd.Series) -> pd.Series:
    """Proposal age bands on completed years: <20, 20-24, 25-29, 30+."""
    groups = pd.cut(
        np.floor(age_years), bins=AGE_BINS, labels=AGE_LABELS, right=False
    ).astype("object")
    groups[groups.isna()] = "unknown"
    return groups


def build_model_frame(
    valuations_path: Path,
    players_path: Path,
    appearances_path: Path,
    min_prior_matches: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    values, target, target_checks = prepare_target(valuations_path)
    target = add_valuation_features(values, target)
    players = load_players(players_path)
    snapshots = load_appearance_snapshots(appearances_path)

    left = target.sort_values(["date", "player_id"]).reset_index(drop=True)
    right = snapshots.sort_values(
        ["appearance_date", "player_id"]
    ).reset_index(drop=True)
    frame = pd.merge_asof(
        left,
        right,
        by="player_id",
        left_on="date",
        right_on="appearance_date",
        direction="backward",
        allow_exact_matches=False,
    )
    frame = frame.merge(players, on="player_id", how="left", validate="many_to_one")
    frame["age_years"] = (
        (frame["date"] - frame["date_of_birth"]).dt.days / 365.25
    )
    frame.loc[~frame["age_years"].between(14, 50), "age_years"] = np.nan
    frame["age_group"] = age_group(frame["age_years"])

    before_filter_rows = len(frame)
    complete_history = (
        frame["last5_matches_observed"].fillna(0) >= min_prior_matches
    )
    frame = frame.loc[complete_history].copy()
    frame = frame.loc[np.isfinite(frame["delta_log_v"])].copy()
    add_recent_derived_features(frame)

    leakage_appearance_rows = int(
        (frame["appearance_date"] >= frame["date"]).fillna(False).sum()
    )
    invalid_target_order_rows = int((frame["next_date"] <= frame["date"]).sum())
    if leakage_appearance_rows or invalid_target_order_rows:
        raise AssertionError(
            "Temporal leakage check failed: "
            f"appearance_rows={leakage_appearance_rows}, "
            f"target_order_rows={invalid_target_order_rows}"
        )

    for column in sorted(set(LONG_CATEGORICAL_FEATURES + COMBINED_CATEGORICAL_FEATURES)):
        frame[column] = frame[column].astype("object")
        frame.loc[frame[column].isna(), column] = np.nan

    for column in sorted(set(LONG_NUMERIC_FEATURES + COMBINED_NUMERIC_FEATURES)):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.reset_index(drop=True)
    checks: dict[str, object] = {
        **target_checks,
        "target_rows_before_match_history_filter": int(before_filter_rows),
        "modeling_rows": int(len(frame)),
        "modeling_unique_players": int(frame["player_id"].nunique()),
        "minimum_prior_matches": int(min_prior_matches),
        "minimum_modeling_date": frame["date"].min().date().isoformat(),
        "maximum_modeling_date": frame["date"].max().date().isoformat(),
        "appearance_feature_rows_on_or_after_valuation": leakage_appearance_rows,
        "targets_not_after_current_valuation": invalid_target_order_rows,
        "missing_player_profile_share": float(frame["date_of_birth"].isna().mean()),
        "median_days_since_last_appearance": float(
            frame["days_since_last_appearance"].median()
        ),
        "share_last_appearance_over_180_days": float(
            (frame["days_since_last_appearance"] > 180).mean()
        ),
    }
    return frame, checks


def chronological_split(
    frame: pd.DataFrame,
    val_start_date: str | None,
    test_start_date: str,
    val_fraction: float,
) -> tuple[dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp, dict[str, int]]:
    test_start = pd.to_datetime(test_start_date, errors="raise").normalize()
    final_train_mask = frame["next_date"] < test_start
    test_mask = frame["date"] >= test_start

    if val_start_date:
        val_start = pd.to_datetime(val_start_date, errors="raise").normalize()
    else:
        val_start = pd.Timestamp(
            frame.loc[final_train_mask, "date"].quantile(1.0 - val_fraction)
        ).normalize()
    if val_start >= test_start:
        raise ValueError("Validation start must precede the test start date")

    tune_train_mask = frame["next_date"] < val_start
    val_mask = (frame["date"] >= val_start) & (frame["next_date"] < test_start)

    blocks = {
        "tune_train": frame.loc[tune_train_mask].copy(),
        "validation": frame.loc[val_mask].copy(),
        "final_train": frame.loc[final_train_mask].copy(),
        "test": frame.loc[test_mask].copy(),
    }
    for name, block in blocks.items():
        if len(block) < 1_000:
            raise ValueError(f"Block {name} is too small: {len(block):,} rows")

    if blocks["tune_train"]["next_date"].max() >= val_start:
        raise AssertionError("A tuning target is observed after validation start")
    if blocks["validation"]["date"].min() < val_start:
        raise AssertionError("A validation feature date precedes validation start")
    if blocks["final_train"]["next_date"].max() >= test_start:
        raise AssertionError("A training target is not fully observed before test")
    if blocks["test"]["date"].min() < test_start:
        raise AssertionError("A test feature date precedes test start")

    counts = {
        "tune_boundary_rows_excluded": int(
            (final_train_mask & ~tune_train_mask & ~val_mask).sum()
        ),
        "boundary_rows_excluded": int((~(final_train_mask | test_mask)).sum()),
    }
    return blocks, val_start, test_start, counts


# --------------------------------------------------------------------------
# Learners
# --------------------------------------------------------------------------


def ridge_pipeline(
    numeric: list[str], categorical: list[str], alpha: float, min_freq: int
) -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_freq,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("regressor", Ridge(alpha=alpha, solver="lsqr", tol=1e-5, max_iter=10_000)),
        ]
    )


def lgbm_preprocessor(
    numeric: list[str], categorical: list[str], min_freq: int
) -> ColumnTransformer:
    """Numeric columns pass through (LightGBM handles NaN natively);
    categorical columns become integer codes with rare levels pooled."""
    return ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric),
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                    min_frequency=min_freq,
                    dtype=np.float64,
                ),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


class LGBMModel:
    """A fitted preprocessor plus LightGBM booster with a sklearn-like API."""

    def __init__(self, numeric, categorical, params, n_estimators, min_freq, seed):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.params = dict(params)
        self.n_estimators = int(n_estimators)
        self.min_freq = min_freq
        self.seed = seed
        self.preprocess = lgbm_preprocessor(self.numeric, self.categorical, min_freq)
        self.model: lgb.LGBMRegressor | None = None

    @property
    def categorical_index(self) -> list[int]:
        start = len(self.numeric)
        return list(range(start, start + len(self.categorical)))

    def _regressor(self, n_estimators: int) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            n_estimators=n_estimators,
            random_state=self.seed,
            **LGBM_FIXED,
            **self.params,
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray, eval_set=None) -> "LGBMModel":
        X_t = self.preprocess.fit_transform(X)
        self.model = self._regressor(self.n_estimators)
        fit_kwargs: dict[str, object] = {"categorical_feature": self.categorical_index}
        if eval_set is not None:
            X_val, y_val = eval_set
            fit_kwargs["eval_set"] = [(self.preprocess.transform(X_val), y_val)]
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=False)
            ]
        self.model.fit(X_t, y, **fit_kwargs)
        return self

    @property
    def best_iteration(self) -> int:
        assert self.model is not None
        best = self.model.best_iteration_
        return int(best) if best else int(self.n_estimators)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return self.model.predict(self.preprocess.transform(X))

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-row TreeSHAP contributions (last column is the expected value)."""
        assert self.model is not None
        values = self.model.predict(self.preprocess.transform(X), pred_contrib=True)
        names = self.numeric + self.categorical + ["expected_value"]
        return pd.DataFrame(values, columns=names, index=X.index)


def mae(observed: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(observed - predicted)))


def tune_and_fit(
    learner: str,
    feature_set: str,
    blocks: dict[str, pd.DataFrame],
    args: argparse.Namespace,
) -> tuple[object, list[dict[str, object]], dict[str, object]]:
    """Select hyperparameters on validation MAE, then refit on final-train."""
    numeric, categorical = FEATURE_SETS[feature_set]
    columns = numeric + categorical
    tune, val, final = blocks["tune_train"], blocks["validation"], blocks["final_train"]
    y_tune = tune["delta_log_v"].to_numpy(dtype="float64")
    y_val = val["delta_log_v"].to_numpy(dtype="float64")
    y_final = final["delta_log_v"].to_numpy(dtype="float64")

    rows: list[dict[str, object]] = []
    if learner == "ridge":
        for alpha in RIDGE_ALPHAS:
            model = ridge_pipeline(numeric, categorical, alpha, args.min_category_frequency)
            model.fit(tune[columns], y_tune)
            rows.append(
                {
                    "learner": learner,
                    "feature_set": feature_set,
                    "params": json.dumps({"alpha": alpha}),
                    "validation_mae": mae(y_val, model.predict(val[columns])),
                    "best_iteration": np.nan,
                }
            )
        best = min(rows, key=lambda row: row["validation_mae"])
        chosen = json.loads(best["params"])
        final_model = ridge_pipeline(
            numeric, categorical, chosen["alpha"], args.min_category_frequency
        )
        final_model.fit(final[columns], y_final)
        return final_model, rows, chosen

    for params in LGBM_GRID:
        model = LGBMModel(
            numeric, categorical, params, LGBM_MAX_ROUNDS,
            args.min_category_frequency, args.seed,
        )
        model.fit(tune[columns], y_tune, eval_set=(val[columns], y_val))
        rows.append(
            {
                "learner": learner,
                "feature_set": feature_set,
                "params": json.dumps(params),
                "validation_mae": mae(y_val, model.predict(val[columns])),
                "best_iteration": model.best_iteration,
            }
        )
        print(f"  lgbm {feature_set} {params}: val MAE {rows[-1]['validation_mae']:.5f}"
              f" @ {model.best_iteration} rounds")
    best = min(rows, key=lambda row: row["validation_mae"])
    chosen = {**json.loads(best["params"]), "n_estimators": int(best["best_iteration"])}
    final_model = LGBMModel(
        numeric, categorical, json.loads(best["params"]), chosen["n_estimators"],
        args.min_category_frequency, args.seed,
    )
    final_model.fit(final[columns], y_final)
    return final_model, rows, chosen


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def direction(values: np.ndarray, threshold: float) -> np.ndarray:
    return np.select(
        [values > threshold, values < -threshold],
        ["increase", "decrease"],
        default="no_material_change",
    )


def regression_metrics(
    model_name: str,
    split_name: str,
    observed: np.ndarray,
    predicted: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    errors = observed - predicted
    denominator = float(np.sum(np.square(observed - observed.mean())))
    if model_name == "M0_no_change":
        learner, feature_set = "none", "no_change"
    else:
        learner, _, feature_set = model_name.partition("_")
    return {
        "model": model_name,
        "learner": learner,
        "feature_set": feature_set,
        "evaluation_split": split_name,
        "observations": int(len(observed)),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(math.sqrt(np.mean(np.square(errors)))),
        "r2": (
            float(1.0 - np.sum(np.square(errors)) / denominator)
            if denominator > 0
            else float("nan")
        ),
        "direction_accuracy": float(
            np.mean(direction(observed, threshold) == direction(predicted, threshold))
        ),
        "mean_prediction": float(np.mean(predicted)),
        "mean_observed": float(np.mean(observed)),
    }


def subgroup_metric_frame(
    test: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    minimum_size: int = 50,
) -> pd.DataFrame:
    """Summarize errors for age, position, and age-by-position views."""
    working = test[["age_group", "position", "delta_log_v"]].copy()
    working["position"] = working["position"].fillna("Unknown").astype(str)
    for model_name, predicted in predictions.items():
        working[f"prediction__{model_name}"] = predicted

    rows: list[dict[str, object]] = []
    for subgroup_type, group_columns in subgroup_specs().items():
        for key_lookup, group in iterate_groups(working, group_columns):
            if len(group) < minimum_size:
                continue
            observed = group["delta_log_v"].to_numpy(dtype="float64")
            for model_name in predictions:
                error = observed - group[f"prediction__{model_name}"].to_numpy(
                    dtype="float64"
                )
                rows.append(
                    {
                        "subgroup_type": subgroup_type,
                        "age_group": key_lookup.get("age_group", "all"),
                        "position": key_lookup.get("position", "all"),
                        "model": model_name,
                        "observations": int(len(group)),
                        "mae": float(np.mean(np.abs(error))),
                        "rmse": float(math.sqrt(np.mean(np.square(error)))),
                        # Positive mean error = model under-predicts the change.
                        "mean_error": float(np.mean(error)),
                    }
                )
    return pd.DataFrame(rows)


def subgroup_specs() -> dict[str, list[str]]:
    return {
        "overall": [],
        "age_group": ["age_group"],
        "position": ["position"],
        "age_by_position": ["age_group", "position"],
    }


def iterate_groups(frame: pd.DataFrame, group_columns: list[str]):
    if not group_columns:
        yield {}, frame
        return
    grouper = group_columns[0] if len(group_columns) == 1 else group_columns
    for keys, group in frame.groupby(grouper, dropna=False, observed=True):
        key_values = (keys,) if len(group_columns) == 1 else tuple(keys)
        yield dict(zip(group_columns, key_values)), group


def player_bootstrap(
    player_ids: np.ndarray,
    difference: np.ndarray,
    reference_error: np.ndarray,
    samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster bootstrap over players for mean(difference) and its ratio to
    mean(reference_error).  Rows of one player are resampled together."""
    codes, unique_index = np.unique(player_ids, return_inverse=True)
    n_players = len(codes)
    diff_sum = np.bincount(unique_index, weights=difference, minlength=n_players)
    ref_sum = np.bincount(unique_index, weights=reference_error, minlength=n_players)
    row_count = np.bincount(unique_index, minlength=n_players).astype("float64")
    weights = rng.multinomial(
        n_players, np.full(n_players, 1.0 / n_players), size=samples
    ).astype("float64")
    total_rows = weights @ row_count
    mean_diff = (weights @ diff_sum) / total_rows
    relative = (weights @ diff_sum) / (weights @ ref_sum)
    return mean_diff, relative


def superiority_frame(
    test: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    learners: list[str],
    samples: int,
    seed: int,
    minimum_size: int = 50,
) -> pd.DataFrame:
    """Residual-superiority summary T = |r_long| - |r_combined| per subgroup.

    Positive T means the combined (recent-form) model has smaller absolute
    error.  Intervals come from a player-level bootstrap.
    """
    observed = test["delta_log_v"].to_numpy(dtype="float64")
    working = test[["player_id", "age_group", "position"]].copy()
    working["position"] = working["position"].fillna("Unknown").astype(str)
    rows: list[dict[str, object]] = []
    for learner in learners:
        abs_long = np.abs(observed - predictions[f"{learner}_long"])
        abs_comb = np.abs(observed - predictions[f"{learner}_combined"])
        working["abs_long"] = abs_long
        working["abs_comb"] = abs_comb
        rng = np.random.default_rng(seed)
        for subgroup_type, group_columns in subgroup_specs().items():
            for key_lookup, group in iterate_groups(working, group_columns):
                if len(group) < minimum_size:
                    continue
                diff = (group["abs_long"] - group["abs_comb"]).to_numpy()
                ref = group["abs_long"].to_numpy()
                boot_diff, boot_rel = player_bootstrap(
                    group["player_id"].to_numpy(), diff, ref, samples, rng
                )
                low, high = np.percentile(boot_diff, [2.5, 97.5])
                rel_low, rel_high = np.percentile(boot_rel, [2.5, 97.5])
                rows.append(
                    {
                        "learner": learner,
                        "subgroup_type": subgroup_type,
                        "age_group": key_lookup.get("age_group", "all"),
                        "position": key_lookup.get("position", "all"),
                        "observations": int(len(group)),
                        "players": int(group["player_id"].nunique()),
                        "mae_long": float(ref.mean()),
                        "mae_combined": float(group["abs_comb"].mean()),
                        "mean_T": float(diff.mean()),
                        "mean_T_ci_low": float(low),
                        "mean_T_ci_high": float(high),
                        "relative_gain": float(diff.sum() / ref.sum()),
                        "relative_gain_ci_low": float(rel_low),
                        "relative_gain_ci_high": float(rel_high),
                        "share_rows_combined_better": float(np.mean(diff > 0)),
                        "ci_excludes_zero": bool(low > 0 or high < 0),
                    }
                )
    return pd.DataFrame(rows)


def feature_definition_frame() -> pd.DataFrame:
    meanings = {
        "age_years": "Age at the current valuation date.",
        "height_in_cm": "Player height from the profile table.",
        "position": "Broad playing position.",
        "sub_position": "Detailed playing position.",
        "foot": "Preferred foot.",
        "country_of_citizenship": "Player citizenship (spelling variants merged).",
        "log_market_value": "Log of market value at the current valuation date.",
        "previous_delta_log_v": "Previous recorded log market-value adjustment.",
        "days_since_previous_valuation": "Days since the preceding valuation record.",
        "valuation_count_prior": "Number of valuation records before the current one.",
        "has_previous_valuation": "Indicator that a preceding valuation exists.",
        "player_club_domestic_competition_id": "Domestic competition at valuation t.",
        "valuation_month": "Calendar month of valuation t.",
        "career_matches": "Appearances strictly before valuation t.",
        "career_minutes": "Cumulative minutes strictly before valuation t.",
        "career_goals": "Cumulative goals strictly before valuation t.",
        "career_assists": "Cumulative assists strictly before valuation t.",
        "career_yellow_cards": "Cumulative yellow cards before valuation t.",
        "career_red_cards": "Cumulative red cards before valuation t.",
        "career_goals_per90": "Cumulative goals per 90 minutes before valuation t.",
        "career_assists_per90": "Cumulative assists per 90 minutes before valuation t.",
        "career_minutes_per_match": "Cumulative average minutes per appearance.",
        "last5_minutes": "Minutes in the five appearances before valuation t.",
        "last5_goals": "Goals in the five appearances before valuation t.",
        "last5_assists": "Assists in the five appearances before valuation t.",
        "last5_yellow_cards": "Yellow cards in the five prior appearances.",
        "last5_red_cards": "Red cards in the five prior appearances.",
        "last5_goals_per90": "Goals per 90 in the five prior appearances.",
        "last5_assists_per90": "Assists per 90 in the five prior appearances.",
        "last5_span_days": "Days covered by the five prior appearances.",
        "days_since_last_appearance": "Days from the last prior appearance to valuation t.",
        "last5_minutes_per_match_dev": "Last-five minutes per match minus career average.",
        "last5_goals_per90_dev": "Last-five goals per 90 minus career goals per 90.",
        "last5_assists_per90_dev": "Last-five assists per 90 minus career assists per 90.",
    }
    rows = []
    for feature in dict.fromkeys(COMBINED_NUMERIC_FEATURES + COMBINED_CATEGORICAL_FEATURES):
        if feature in STATIC_NUMERIC + STATIC_CATEGORICAL:
            block = "static"
        elif feature in LONG_TERM_NUMERIC:
            block = "long_term"
        elif feature in CONTEXT_NUMERIC + CONTEXT_CATEGORICAL:
            block = "context"
        else:
            block = "recent_five_matches"
        rows.append(
            {
                "feature": feature,
                "block": block,
                "used_in_long_model": feature
                in LONG_NUMERIC_FEATURES + LONG_CATEGORICAL_FEATURES,
                "used_in_combined_model": True,
                "definition": meanings[feature],
            }
        )
    return pd.DataFrame(rows)


def ridge_coefficients(model_name: str, pipeline: Pipeline) -> pd.DataFrame:
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    coefficients = pipeline.named_steps["regressor"].coef_
    frame = pd.DataFrame(
        {"model": model_name, "transformed_feature": names, "coefficient": coefficients}
    )
    frame["absolute_coefficient"] = frame["coefficient"].abs()
    return frame.sort_values("absolute_coefficient", ascending=False)


def shap_summary(
    test: pd.DataFrame, contributions: pd.DataFrame
) -> pd.DataFrame:
    """Mean |SHAP| per feature, overall and by age group."""
    features = [c for c in contributions.columns if c != "expected_value"]
    absolute = contributions[features].abs()
    absolute["age_group"] = test["age_group"].to_numpy()
    overall = absolute[features].mean().rename("all")
    by_age = absolute.groupby("age_group")[features].mean().T
    summary = pd.concat([overall, by_age], axis=1).reset_index(names="feature")
    summary["block"] = np.where(summary["feature"].isin(RECENT_NUMERIC), "recent", "long")
    return summary.sort_values("all", ascending=False)


def save_metadata(
    path: Path,
    val_start: pd.Timestamp,
    test_start: pd.Timestamp,
    checks: dict[str, object],
    chosen: dict[str, dict[str, object]],
    args: argparse.Namespace,
) -> None:
    metadata = {
        "target": "delta_log_v = log(next_market_value) - log(current_market_value)",
        "prediction_event": "next recorded market-value adjustment",
        "validation_start_date": val_start.date().isoformat(),
        "test_start_date": test_start.date().isoformat(),
        "split_rule": {
            "tune_train": "next_date < validation_start_date",
            "validation": "date >= validation_start_date and next_date < test_start_date",
            "final_train": "next_date < test_start_date",
            "test": "date >= test_start_date",
            "boundary_rows": "excluded",
        },
        "selection_metric": "validation MAE",
        "ridge_alpha_grid": RIDGE_ALPHAS,
        "lgbm_grid": LGBM_GRID,
        "lgbm_fixed": LGBM_FIXED,
        "chosen_hyperparameters": chosen,
        "minimum_prior_matches": args.min_prior_matches,
        "direction_threshold": args.direction_threshold,
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "long_numeric_features": LONG_NUMERIC_FEATURES,
        "long_categorical_features": LONG_CATEGORICAL_FEATURES,
        "combined_added_features": RECENT_NUMERIC,
        "source_urls": SOURCE_URLS,
        "data_checks": checks,
    }
    path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def prediction_output_frame(
    test: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    learners: list[str],
    recent_shap: np.ndarray | None,
    threshold: float,
) -> pd.DataFrame:
    """Row-level test predictions for the visualization views."""
    columns = [
        "player_id",
        "name",
        "date_of_birth",
        "age_years",
        "age_group",
        "position",
        "sub_position",
        "player_club_domestic_competition_id",
        "date",
        "next_date",
        "days_to_next_valuation",
        "market_value_in_eur",
        "next_market_value_eur",
        "delta_log_v",
        "is_latest_recorded_target",
        "career_matches",
        *RECENT_NUMERIC,
    ]
    output = test[columns].copy()
    observed = output["delta_log_v"].to_numpy(dtype="float64")
    output["observed_direction"] = direction(observed, threshold)
    for model_name, predicted in predictions.items():
        output[f"pred__{model_name}"] = predicted
        output[f"abs_err__{model_name}"] = np.abs(observed - predicted)
    for learner in learners:
        # T(x) = |r_long| - |r_combined|; positive => recent form helped.
        output[f"T__{learner}"] = (
            output[f"abs_err__{learner}_long"] - output[f"abs_err__{learner}_combined"]
        )
    if recent_shap is not None:
        output["recent_block_shap__lgbm_combined"] = recent_shap
    return output


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    for name, path in (
        ("player_valuations", args.valuations_path),
        ("players", args.players_path),
        ("appearances", args.appearances_path),
    ):
        download_if_missing(SOURCE_URLS[name], path)

    print("Building leakage-safe valuation and appearance features...")
    frame, checks = build_model_frame(
        args.valuations_path,
        args.players_path,
        args.appearances_path,
        args.min_prior_matches,
    )
    blocks, val_start, test_start, boundary_counts = chronological_split(
        frame, args.val_start_date, args.test_start_date, args.val_fraction
    )
    test = blocks["test"]
    checks.update(
        {
            "validation_start_date": val_start.date().isoformat(),
            "test_start_date": test_start.date().isoformat(),
            **{f"{name}_rows": int(len(block)) for name, block in blocks.items()},
            **{
                f"{name}_unique_players": int(block["player_id"].nunique())
                for name, block in blocks.items()
            },
            **boundary_counts,
            "latest_recorded_test_rows": int(test["is_latest_recorded_target"].sum()),
        }
    )

    learners = ["ridge"] if args.skip_lgbm else ["ridge", "lgbm"]
    fitted: dict[str, object] = {}
    tuning_rows: list[dict[str, object]] = []
    chosen: dict[str, dict[str, object]] = {}
    for learner in learners:
        for feature_set in FEATURE_SETS:
            name = f"{learner}_{feature_set}"
            print(f"Tuning and fitting {name}...")
            model, rows, params = tune_and_fit(learner, feature_set, blocks, args)
            fitted[name] = model
            tuning_rows.extend(rows)
            chosen[name] = params
            print(f"  chosen {params}")

    predictions: dict[str, np.ndarray] = {
        "M0_no_change": np.zeros(len(test), dtype="float64")
    }
    for name, model in fitted.items():
        numeric, categorical = FEATURE_SETS[name.split("_", 1)[1]]
        predictions[name] = np.asarray(
            model.predict(test[numeric + categorical]), dtype="float64"
        )

    observed = test["delta_log_v"].to_numpy(dtype="float64")
    metric_rows = [
        regression_metrics(name, "chronological_test", observed, pred, args.direction_threshold)
        for name, pred in predictions.items()
    ]
    latest_mask = test["is_latest_recorded_target"].to_numpy(dtype=bool)
    if latest_mask.any():
        metric_rows.extend(
            regression_metrics(
                name,
                "latest_recorded_target_per_player",
                observed[latest_mask],
                pred[latest_mask],
                args.direction_threshold,
            )
            for name, pred in predictions.items()
        )
    metrics = pd.DataFrame(metric_rows)
    m0 = metrics.loc[metrics["model"] == "M0_no_change", ["evaluation_split", "mae", "rmse"]]
    metrics = metrics.merge(
        m0.rename(columns={"mae": "m0_mae", "rmse": "m0_rmse"}),
        on="evaluation_split",
        how="left",
    )
    metrics["mae_improvement_vs_m0"] = 1.0 - metrics["mae"] / metrics["m0_mae"]
    metrics["rmse_improvement_vs_m0"] = 1.0 - metrics["rmse"] / metrics["m0_rmse"]
    metrics = metrics.drop(columns=["m0_mae", "m0_rmse"])

    print("Bootstrapping residual superiority by subgroup...")
    superiority = superiority_frame(
        test, predictions, learners, args.bootstrap_samples, args.seed
    )

    recent_shap = None
    if "lgbm_combined" in fitted:
        numeric, categorical = FEATURE_SETS["combined"]
        contributions = fitted["lgbm_combined"].contributions(test[numeric + categorical])
        recent_shap = contributions[RECENT_NUMERIC].sum(axis=1).to_numpy()
        shap_summary(test, contributions).to_csv(
            args.output_dir / "lgbm_shap_summary.csv", index=False
        )

    coefficients = pd.concat(
        [ridge_coefficients(n, fitted[n]) for n in ("ridge_long", "ridge_combined")],
        ignore_index=True,
    )

    metrics.to_csv(args.output_dir / "model_metrics.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(args.output_dir / "tuning_results.csv", index=False)
    pd.DataFrame(
        [{"metric": key, "value": value} for key, value in checks.items()]
    ).to_csv(args.output_dir / "model_data_summary.csv", index=False)
    feature_definition_frame().to_csv(args.output_dir / "feature_definitions.csv", index=False)
    coefficients.to_csv(args.output_dir / "standardized_coefficients.csv", index=False)
    subgroup_metric_frame(test, predictions).to_csv(
        args.output_dir / "subgroup_metrics.csv", index=False
    )
    superiority.to_csv(args.output_dir / "subgroup_superiority.csv", index=False)
    prediction_output_frame(
        test, predictions, learners, recent_shap, args.direction_threshold
    ).to_csv(args.output_dir / "test_predictions.csv.gz", index=False, compression="gzip")
    for name, model in fitted.items():
        joblib.dump(model, args.model_dir / f"{name}.joblib", compress=3)
    save_metadata(
        args.model_dir / "model_metadata.json", val_start, test_start, checks, chosen, args
    )

    print(metrics.to_string(index=False))
    overall = superiority.loc[superiority["subgroup_type"] == "overall"]
    print(overall.to_string(index=False))
    print(f"Model outputs written to: {args.output_dir}")
    print(f"Trained model files written to: {args.model_dir}")


if __name__ == "__main__":
    main()
