"""Prepare data for the residual-superiority heatmap and render a static copy.

Reads the training outputs in ``output/models`` and writes:

- ``viz/data/heatmap_data.js``: data for the D3 page (``viz/index.html``),
  written as a script that sets ``window.HEATMAP_DATA`` so the page also works
  when opened directly from disk.
- ``output/figures/residual_superiority_<learner>.png``: static heatmaps for
  slides and the report.

Cell value: relative MAE gain from adding the recent-five-match block,
``sum(|r_long| - |r_combined|) / sum(|r_long|)``. Positive means recent form
reduced error. Intervals come from the player-level bootstrap in
``train_value_models.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

AGE_ORDER = ["under_20", "20_to_24", "25_to_29", "30_plus"]
AGE_LABELS = {
    "under_20": "Under 20",
    "20_to_24": "20–24",
    "25_to_29": "25–29",
    "30_plus": "30+",
    "all": "All ages",
}
POSITION_ORDER = ["Attack", "Midfield", "Defender", "Goalkeeper"]
POSITION_LABELS = {p: p for p in POSITION_ORDER} | {"all": "All positions"}
LEARNER_LABELS = {"lgbm": "LightGBM", "ridge": "Ridge"}

# Symmetric color domain for the relative gain, in percent.
COLOR_LIMIT_PCT = 3.0


# --------------------------------------------------------------------------
# Diverging ramp: gray midpoint, blue arm (combined better), red arm (worse).
# The blue arm uses the reference sequential blue steps; the red arm is built
# in OKLCH at the same lightness and similar chroma so both arms read as equal
# strength for equal magnitudes.
# --------------------------------------------------------------------------

MIDPOINT = "#f0efec"
BLUE_ARM = ["#b7d3f6", "#5598e7", "#184f95"]  # steps 150, 350, 600
RED_HUE_DEG = 27.0


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def hex_to_oklch(hex_color: str) -> tuple[float, float, float]:
    rgb = np.array([int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    r, g, b = _srgb_to_linear(rgb)
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    bb = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return float(L), float(np.hypot(a, bb)), float(np.degrees(np.arctan2(bb, a)) % 360)


def oklch_to_hex(L: float, C: float, h: float) -> str:
    """Convert OKLCH to sRGB hex, reducing chroma until the color is in gamut."""
    for scale in np.linspace(1.0, 0.0, 41):
        a = C * scale * np.cos(np.radians(h))
        b = C * scale * np.sin(np.radians(h))
        l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
        m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
        s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
        rgb = np.array(
            [
                4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
                -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
                -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_,
            ]
        )
        if np.all(rgb >= -1e-4) and np.all(rgb <= 1 + 1e-4):
            srgb = _linear_to_srgb(rgb)
            return "#" + "".join(f"{round(float(v) * 255):02x}" for v in srgb)
    raise ValueError("Color could not be mapped into sRGB")


def diverging_stops() -> list[dict[str, object]]:
    """Stops from -1 (red pole) through 0 (gray) to +1 (blue pole)."""
    red_arm = []
    for blue in BLUE_ARM:
        L, C, _ = hex_to_oklch(blue)
        red_arm.append(oklch_to_hex(L, C, RED_HUE_DEG))
    positions = [1 / 3, 2 / 3, 1.0]
    stops = [{"t": -p, "color": c} for p, c in zip(positions[::-1], red_arm[::-1])]
    stops.append({"t": 0.0, "color": MIDPOINT})
    stops.extend({"t": p, "color": c} for p, c in zip(positions, BLUE_ARM))
    return stops


# Bias view: orange = model under-predicts (observed above prediction),
# violet = model over-predicts. Same lightness steps as the gain arms.
BIAS_UNDER_HUE_DEG = 55.0
BIAS_OVER_HUE_DEG = 305.0
BIAS_LIMIT = 0.2  # log points


def bias_stops() -> list[dict[str, object]]:
    """Stops from -1 (over-prediction pole) through 0 (gray) to +1 (under)."""
    under, over = [], []
    for blue in BLUE_ARM:
        L, C, _ = hex_to_oklch(blue)
        under.append(oklch_to_hex(L, C, BIAS_UNDER_HUE_DEG))
        over.append(oklch_to_hex(L, C, BIAS_OVER_HUE_DEG))
    positions = [1 / 3, 2 / 3, 1.0]
    stops = [{"t": -p, "color": c} for p, c in zip(positions[::-1], over[::-1])]
    stops.append({"t": 0.0, "color": MIDPOINT})
    stops.extend({"t": p, "color": c} for p, c in zip(positions, under))
    return stops


# Filter dimensions for the interactive heatmap.
TOP5_LEAGUES = {"GB1", "ES1", "IT1", "L1", "FR1"}
LEAGUE_GROUPS = [("top5", "Top-5 leagues"), ("other", "Other leagues")]
VALUE_TIERS = [
    ("under_0.5m", "< €0.5m", 0, 500_000),
    ("0.5m_to_2m", "€0.5–2m", 500_000, 2_000_000),
    ("2m_to_10m", "€2–10m", 2_000_000, 10_000_000),
    ("10m_plus", "≥ €10m", 10_000_000, float("inf")),
]
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 20261201
MIN_CELL_ROWS = 50


def add_filter_columns(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    frame["league_group"] = np.where(
        frame["player_club_domestic_competition_id"].isin(TOP5_LEAGUES), "top5", "other")
    tier = pd.Series("unknown", index=frame.index, dtype=object)
    for key, _, lo, hi in VALUE_TIERS:
        tier[(frame["market_value_in_eur"] >= lo) & (frame["market_value_in_eur"] < hi)] = key
    frame["value_tier"] = tier
    frame["position"] = frame["position"].fillna("Unknown")
    return frame


def relative_luminance(hex_color: str) -> float:
    rgb = _srgb_to_linear(np.array([int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]))
    return float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def cell_records(superiority: pd.DataFrame) -> list[dict[str, object]]:
    keep = superiority["age_group"].isin(AGE_ORDER + ["all"]) & superiority[
        "position"
    ].isin(POSITION_ORDER + ["all"])
    records = []
    for row in superiority.loc[keep].itertuples(index=False):
        records.append(
            {
                "learner": row.learner,
                "age": row.age_group,
                "position": row.position,
                "rows": int(row.observations),
                "players": int(row.players),
                "maeLong": round(float(row.mae_long), 5),
                "maeCombined": round(float(row.mae_combined), 5),
                "meanT": round(float(row.mean_T), 6),
                "meanTLow": round(float(row.mean_T_ci_low), 6),
                "meanTHigh": round(float(row.mean_T_ci_high), 6),
                "gainPct": round(100 * float(row.relative_gain), 3),
                "gainLowPct": round(100 * float(row.relative_gain_ci_low), 3),
                "gainHighPct": round(100 * float(row.relative_gain_ci_high), 3),
                "shareImproved": round(float(row.share_rows_combined_better), 4),
                "ciExcludesZero": bool(row.ci_excludes_zero),
            }
        )
    return records


def _cluster_weights(player_ids: np.ndarray, rng: np.random.Generator):
    codes, index = np.unique(player_ids, return_inverse=True)
    n = len(codes)
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAP_SAMPLES).astype("float64")
    return index, n, weights


def _per_player(index, n, values):
    return np.bincount(index, weights=values, minlength=n)


def filtered_cells(predictions: pd.DataFrame, learners: list[str],
                   base_cells: list[dict[str, object]]) -> list[dict[str, object]]:
    """Cells for every league-group x value-tier filter, with the relative MAE
    gain and the mean signed residual (bias) of both models, each with a
    player-level bootstrap 95% CI. The unfiltered gains reuse the training
    script's bootstrap so they match the static figures exactly."""
    frame = add_filter_columns(predictions)
    observed = frame["delta_log_v"].to_numpy(dtype="float64")
    for learner in learners:
        for fs in ("long", "combined"):
            frame[f"res__{learner}_{fs}"] = observed - frame[f"pred__{learner}_{fs}"]
    base = {(c["learner"], c["age"], c["position"]): c for c in base_cells}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    records = []
    leagues = ["all"] + [k for k, _ in LEAGUE_GROUPS]
    tiers = ["all"] + [k for k, *_ in VALUE_TIERS]
    for league in leagues:
        for tier in tiers:
            sub = frame
            if league != "all":
                sub = sub.loc[sub["league_group"] == league]
            if tier != "all":
                sub = sub.loc[sub["value_tier"] == tier]
            for age in AGE_ORDER + ["all"]:
                for pos in POSITION_ORDER + ["all"]:
                    g = sub
                    if age != "all":
                        g = g.loc[g["age_group"] == age]
                    if pos != "all":
                        g = g.loc[g["position"] == pos]
                    if len(g) < MIN_CELL_ROWS:
                        continue
                    index, n, weights = _cluster_weights(g["player_id"].to_numpy(), rng)
                    rows_w = weights @ np.bincount(index, minlength=n).astype("float64")
                    for learner in learners:
                        a_long = g[f"abs_err__{learner}_long"].to_numpy()
                        a_comb = g[f"abs_err__{learner}_combined"].to_numpy()
                        s_long = weights @ _per_player(index, n, a_long)
                        s_diff = weights @ _per_player(index, n, a_long - a_comb)
                        rel = s_diff / s_long
                        rec = {
                            "learner": learner, "league": league, "tier": tier,
                            "age": age, "position": pos,
                            "rows": int(len(g)), "players": int(n),
                            "maeLong": round(float(a_long.mean()), 5),
                            "maeCombined": round(float(a_comb.mean()), 5),
                            "gainPct": round(100 * float((a_long - a_comb).sum() / a_long.sum()), 3),
                            "gainLowPct": round(100 * float(np.percentile(rel, 2.5)), 3),
                            "gainHighPct": round(100 * float(np.percentile(rel, 97.5)), 3),
                            "shareImproved": round(float(np.mean(a_long > a_comb)), 4),
                        }
                        for fs, key in (("long", "biasLong"), ("combined", "biasCombined")):
                            res = g[f"res__{learner}_{fs}"].to_numpy()
                            boot = (weights @ _per_player(index, n, res)) / rows_w
                            rec[key] = round(float(res.mean()), 5)
                            rec[key + "Low"] = round(float(np.percentile(boot, 2.5)), 5)
                            rec[key + "High"] = round(float(np.percentile(boot, 97.5)), 5)
                        if league == "all" and tier == "all":
                            ref = base[(learner, age, pos)]
                            for k in ("gainPct", "gainLowPct", "gainHighPct", "shareImproved"):
                                rec[k] = ref[k]
                        rec["ciExcludesZero"] = bool(rec["gainLowPct"] > 0 or rec["gainHighPct"] < 0)
                        for key in ("biasLong", "biasCombined"):
                            rec[key + "CiExcludesZero"] = bool(rec[key + "Low"] > 0 or rec[key + "High"] < 0)
                        records.append(rec)
    return records


def player_records(predictions: pd.DataFrame, learners: list[str]) -> dict[str, object]:
    """Per player and age-by-position cell, the sums needed to rebuild any
    cell or marginal in the browser (players can cross age bands)."""
    frame = add_filter_columns(predictions)
    frame = frame.loc[
        frame["age_group"].isin(AGE_ORDER)
        & frame["position"].isin(POSITION_ORDER)
        & frame["value_tier"].isin([k for k, *_ in VALUE_TIERS])
    ].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    observed = frame["delta_log_v"].to_numpy(dtype="float64")
    keys = ["age_group", "position", "league_group", "value_tier", "player_id"]
    league_index = {k: i for i, (k, _) in enumerate(LEAGUE_GROUPS)}
    tier_index = {k: i for i, (k, *_) in enumerate(VALUE_TIERS)}
    latest = (
        frame.sort_values("date")
        .groupby("player_id")
        .agg(name=("name", "last"), value=("market_value_in_eur", "last"),
             subPosition=("sub_position", "last"),
             league=("player_club_domestic_competition_id", "last"))
    )
    columns = ["age", "position", "league", "tier", "playerId", "rows", "sumAbsLong",
               "sumAbsCombined", "sumResLong", "sumResCombined"]
    rows_by_learner = {}
    for learner in learners:
        frame["res_long"] = observed - frame[f"pred__{learner}_long"].to_numpy()
        frame["res_comb"] = observed - frame[f"pred__{learner}_combined"].to_numpy()
        grouped = frame.groupby(keys).agg(
            rows=("delta_log_v", "size"),
            sumAbsLong=(f"abs_err__{learner}_long", "sum"),
            sumAbsCombined=(f"abs_err__{learner}_combined", "sum"),
            sumResLong=("res_long", "sum"),
            sumResCombined=("res_comb", "sum"),
        ).reset_index()
        rows_by_learner[learner] = [
            [
                AGE_ORDER.index(r.age_group),
                POSITION_ORDER.index(r.position),
                league_index[r.league_group],
                tier_index[r.value_tier],
                int(r.player_id),
                int(r.rows),
                round(float(r.sumAbsLong), 5),
                round(float(r.sumAbsCombined), 5),
                round(float(r.sumResLong), 5),
                round(float(r.sumResCombined), 5),
            ]
            for r in grouped.itertuples(index=False)
        ]
    players = {
        int(pid): {
            # row["name"], not row.name: Series.name is the index label.
            "name": str(row["name"]),
            "value": None if pd.isna(row.value) else int(row.value),
            "subPosition": None if pd.isna(row.subPosition) else str(row.subPosition),
            "league": None if pd.isna(row.league) else str(row.league),
        }
        for pid, row in latest.iterrows()
    }
    return {"columns": columns, "rows": rows_by_learner, "players": players}


# --------------------------------------------------------------------------
# Linked player timeline
# --------------------------------------------------------------------------

TIMELINE_SHARDS = 100
TIMELINE_LEAD_DAYS = 365


def timeline_shards(
    predictions: pd.DataFrame,
    valuations_path: Path,
    appearances_path: Path,
    test_start: pd.Timestamp,
    learners: list[str],
) -> tuple[dict[int, dict[str, object]], dict[str, object]]:
    """Per-player history for test-set players, split into shards by
    player_id % TIMELINE_SHARDS. Dates are integer days since ``origin``.

    a: appearances [day, minutes, goals, assists]
    v: valuations  [day, market value in EUR]
    p: test rows   [day, next day, observed delta, predictions per model, then
                    the recent-form contribution to each combined model's
                    prediction (LightGBM SHAP sum, Ridge coef x value sum)]
    """
    origin = test_start - pd.Timedelta(days=TIMELINE_LEAD_DAYS)
    player_ids = set(predictions["player_id"].astype("int64"))

    def day(series: pd.Series) -> np.ndarray:
        return ((series - origin).dt.days).to_numpy()

    appearances = pd.read_csv(
        appearances_path,
        compression="gzip",
        usecols=["appearance_id", "player_id", "date", "minutes_played", "goals", "assists"],
    )
    appearances["date"] = pd.to_datetime(appearances["date"], errors="coerce")
    appearances = appearances.dropna(subset=["date", "player_id"]).drop_duplicates("appearance_id")
    appearances = appearances.loc[
        appearances["player_id"].isin(player_ids) & (appearances["date"] >= origin)
    ].sort_values(["player_id", "date", "appearance_id"])
    for column in ("minutes_played", "goals", "assists"):
        appearances[column] = pd.to_numeric(appearances[column], errors="coerce").fillna(0).astype(int)
    appearances["d"] = day(appearances["date"])

    valuations = pd.read_csv(
        valuations_path, compression="gzip", usecols=["player_id", "date", "market_value_in_eur"]
    )
    valuations["date"] = pd.to_datetime(valuations["date"], errors="coerce")
    valuations = valuations.dropna().loc[lambda f: f["player_id"].isin(player_ids)]
    valuations = valuations.sort_values(["player_id", "date"]).drop_duplicates(
        ["player_id", "date"], keep="last"
    )
    # Keep the last valuation before the window so the value line starts at the edge.
    before = valuations.loc[valuations["date"] < origin].groupby("player_id").tail(1)
    valuations = pd.concat([before, valuations.loc[valuations["date"] >= origin]])
    valuations = valuations.sort_values(["player_id", "date"])
    valuations["d"] = day(valuations["date"])

    rows = predictions.copy()
    rows["date"] = pd.to_datetime(rows["date"])
    rows["next_date"] = pd.to_datetime(rows["next_date"])
    rows = rows.sort_values(["player_id", "date"])
    rows["d"] = day(rows["date"])
    rows["nd"] = day(rows["next_date"])
    model_names = [f"{learner}_{fs}" for learner in learners for fs in ("long", "combined")]
    contrib_columns = {
        "lgbm_combined": "recent_block_shap__lgbm_combined",
        "ridge_combined": "recent_block_contrib__ridge_combined",
    }
    contrib_models = [m for m in contrib_columns if m.split("_")[0] in learners]
    contrib_fields = [contrib_columns[m] for m in contrib_models]

    shards: dict[int, dict[str, object]] = {k: {} for k in range(TIMELINE_SHARDS)}
    app_groups = {pid: g for pid, g in appearances.groupby("player_id")}
    val_groups = {pid: g for pid, g in valuations.groupby("player_id")}
    for pid, g in rows.groupby("player_id"):
        pid = int(pid)
        apps = app_groups.get(pid)
        vals = val_groups.get(pid)
        record = {
            "a": [] if apps is None else apps[["d", "minutes_played", "goals", "assists"]]
            .astype(int).to_numpy().tolist(),
            "v": [] if vals is None else [
                [int(d), int(v)] for d, v in zip(vals["d"], vals["market_value_in_eur"])
            ],
            "p": [
                [int(r[0]), int(r[1])] + [round(float(x), 4) for x in r[2:]]
                for r in g[["d", "nd", "delta_log_v"] + [f"pred__{m}" for m in model_names]
                           + contrib_fields]
                .itertuples(index=False, name=None)
            ],
        }
        shards[pid % TIMELINE_SHARDS][str(pid)] = record
    meta = {
        "origin": origin.date().isoformat(),
        "shards": TIMELINE_SHARDS,
        "predictionModels": model_names,
        "contributionModels": contrib_models,
    }
    return shards, meta


# --------------------------------------------------------------------------
# Static figure
# --------------------------------------------------------------------------


def render_static(
    cells: pd.DataFrame,
    learner: str,
    stops: list[dict[str, object]],
    meta: dict[str, object],
    path: Path,
    show_title: bool = True,
    surface: str = "#fcfcfb",
    figsize: tuple[float, float] = (9.6, 6.4),
    show_subtitle: bool = True,
    show_players: bool = True,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    plt.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
    plt.rcParams["hatch.linewidth"] = 0.6
    hatch_ink = (0.04, 0.04, 0.04, 0.13)
    ink, ink2, muted = "#0b0b0b", "#52514e", "#898781"
    cmap = LinearSegmentedColormap.from_list(
        "diverging", [((s["t"] + 1) / 2, s["color"]) for s in stops]
    )

    data = cells.loc[cells["learner"] == learner].set_index(["age", "position"])
    rows = AGE_ORDER + ["all"]
    cols = POSITION_ORDER + ["all"]
    cell_w, cell_h, gap, margin_gap = 1.0, 0.74, 0.03, 0.14

    def x0(ci: int) -> float:
        return ci * cell_w + (margin_gap if ci == len(POSITION_ORDER) else 0.0)

    def y0(ri: int) -> float:
        return ri * cell_h + (margin_gap if ri == len(AGE_ORDER) else 0.0)

    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)

    for ri, age in enumerate(rows):
        for ci, pos in enumerate(cols):
            x, y = x0(ci) + gap, y0(ri) + gap
            w, h = cell_w - 2 * gap, cell_h - 2 * gap
            if (age, pos) not in data.index:
                ax.add_patch(Rectangle((x, y), w, h, facecolor="#f4f3f0",
                                       edgecolor="#e1e0d9", linewidth=0.8))
                ax.text(x + w / 2, y + h / 2, "n < 50", ha="center", va="center",
                        fontsize=9, color=muted)
                continue
            cell = data.loc[(age, pos)]
            t = float(np.clip(cell["gainPct"] / COLOR_LIMIT_PCT, -1, 1))
            fill = cmap((t + 1) / 2)
            fill_hex = matplotlib.colors.to_hex(fill)
            text_color = "#ffffff" if relative_luminance(fill_hex) < 0.28 else ink
            sub_color = "#ffffff" if text_color == "#ffffff" else ink2
            ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor="none"))
            if not cell["ciExcludesZero"]:
                ax.add_patch(Rectangle((x, y), w, h, facecolor="none",
                                       edgecolor=hatch_ink, hatch="///", linewidth=0))
            ax.text(x + w / 2, y + h * (0.33 if show_players else 0.38), f"{cell['gainPct']:+.1f}%",
                    ha="center", va="center", fontsize=15, fontweight="bold",
                    color=text_color)
            ax.text(x + w / 2, y + h * (0.6 if show_players else 0.74),
                    f"[{cell['gainLowPct']:+.1f}, {cell['gainHighPct']:+.1f}]",
                    ha="center", va="center", fontsize=8.5, color=sub_color)
            if show_players:
                ax.text(x + w / 2, y + h * 0.8, f"{int(cell['players']):,} players",
                        ha="center", va="center", fontsize=7.5, color=sub_color)

    for ci, pos in enumerate(cols):
        ax.text(x0(ci) + cell_w / 2, -0.08, POSITION_LABELS[pos], ha="center",
                va="bottom", fontsize=10.5, color=ink,
                fontweight="bold" if pos == "all" else "normal")
    for ri, age in enumerate(rows):
        ax.text(-0.08, y0(ri) + cell_h / 2, AGE_LABELS[age], ha="right",
                va="center", fontsize=10.5, color=ink,
                fontweight="bold" if age == "all" else "normal")

    total_w = x0(len(cols) - 1) + cell_w
    total_h = y0(len(rows) - 1) + cell_h
    ax.set_xlim(-0.95, total_w + 0.05)
    ax.set_ylim(total_h + 0.62, -0.75 if show_title else (-0.55 if show_subtitle else -0.3))
    ax.axis("off")

    if show_title:
        ax.text(-0.95, -0.62, "Where does recent form improve the prediction?",
                fontsize=15, fontweight="bold", color=ink, va="bottom")
    if show_subtitle:
        ax.text(-0.95, -0.44,
                f"{LEARNER_LABELS[learner]}: relative MAE reduction from adding last-five-match "
                f"features, test set from {meta['testStart']}. "
                "Brackets: player-level bootstrap 95% CI.",
                fontsize=9, color=ink2, va="bottom")

    # Legend: continuous bar plus the hatch key.
    lx, ly, lw, lh = 0.0, total_h + 0.28, 2.4, 0.12
    for i in range(240):
        t = -1 + 2 * i / 239
        ax.add_patch(Rectangle((lx + lw * i / 240, ly), lw / 240 + 0.002, lh,
                               facecolor=cmap((t + 1) / 2), edgecolor="none"))
    for value in (-COLOR_LIMIT_PCT, 0, COLOR_LIMIT_PCT):
        tx = lx + lw * (value + COLOR_LIMIT_PCT) / (2 * COLOR_LIMIT_PCT)
        ax.text(tx, ly + lh + 0.1, f"{value:+.0f}%" if value else "0", ha="center",
                va="center", fontsize=8.5, color=ink2)
    ax.text(lx, ly - 0.08, "Recent form hurts", ha="left", va="bottom",
            fontsize=8.5, color=ink2)
    ax.text(lx + lw, ly - 0.08, "Recent form helps", ha="right", va="bottom",
            fontsize=8.5, color=ink2)
    hx = lx + lw + 0.45
    ax.add_patch(Rectangle((hx, ly - 0.02), 0.32, lh + 0.04, facecolor=MIDPOINT,
                           edgecolor=hatch_ink, hatch="///", linewidth=0))
    ax.text(hx + 0.42, ly + lh / 2, "95% CI includes 0", ha="left", va="center",
            fontsize=8.5, color=ink2)

    fig.savefig(path, facecolor=surface, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", type=Path, default=project_root / "output" / "models")
    parser.add_argument("--viz-data", type=Path,
                        default=project_root / "viz" / "data" / "heatmap_data.js")
    parser.add_argument("--figures-dir", type=Path, default=project_root / "output" / "figures")
    parser.add_argument("--raw-dir", type=Path, default=project_root / "data" / "raw")
    parser.add_argument("--timeline-dir", type=Path,
                        default=project_root / "viz" / "data" / "timeline")
    args = parser.parse_args()

    superiority = pd.read_csv(args.models_dir / "subgroup_superiority.csv")
    predictions = pd.read_csv(args.models_dir / "test_predictions.csv.gz")
    data_summary = pd.read_csv(args.models_dir / "model_data_summary.csv").set_index("metric")["value"]
    learners = [l for l in ("lgbm", "ridge") if l in set(superiority["learner"])]

    ridge_contrib = args.models_dir / "ridge_recent_contributions.csv.gz"
    if ridge_contrib.exists():
        contrib = pd.read_csv(ridge_contrib)
        predictions = predictions.merge(contrib, on=["player_id", "date"], how="left",
                                        validate="one_to_one")
    else:
        raise FileNotFoundError("Run src/run_extra_analyses.py first for Ridge contributions.")

    stops = diverging_stops()
    cells = cell_records(superiority)
    print("Bootstrapping filtered heatmap cells...")
    interactive_cells = filtered_cells(predictions, learners, cells)
    meta = {
        "testStart": str(data_summary["test_start_date"]),
        "testRows": int(data_summary["test_rows"]),
        "testPlayers": int(data_summary["test_unique_players"]),
        "colorLimitPct": COLOR_LIMIT_PCT,
        "ageOrder": AGE_ORDER,
        "ageLabels": AGE_LABELS,
        "positionOrder": POSITION_ORDER,
        "positionLabels": POSITION_LABELS,
        "learners": learners,
        "learnerLabels": LEARNER_LABELS,
        "colorStops": stops,
        "biasColorStops": bias_stops(),
        "biasLimit": BIAS_LIMIT,
        "leagueGroups": [{"key": k, "label": lab} for k, lab in LEAGUE_GROUPS],
        "valueTiers": [{"key": k, "label": lab} for k, lab, *_ in VALUE_TIERS],
        "minCellRows": MIN_CELL_ROWS,
    }
    shards, timeline_meta = timeline_shards(
        predictions,
        args.raw_dir / "player_valuations.csv.gz",
        args.raw_dir / "appearances.csv.gz",
        pd.Timestamp(meta["testStart"]),
        learners,
    )
    meta["timeline"] = timeline_meta
    payload = {"meta": meta, "cells": interactive_cells,
               "players": player_records(predictions, learners)}

    # Shards are plain scripts so the page also works when opened from disk.
    args.timeline_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for key, records in shards.items():
        path = args.timeline_dir / f"shard_{key:02d}.js"
        path.write_text(
            "window.TIMELINE_SHARDS = window.TIMELINE_SHARDS || {};\n"
            f"window.TIMELINE_SHARDS[{key}] = "
            + json.dumps(records, separators=(",", ":"))
            + ";\n",
            encoding="utf-8",
        )
        total += path.stat().st_size
    print(f"Wrote {len(shards)} timeline shards to {args.timeline_dir} ({total / 1e6:.1f} MB)")

    args.viz_data.parent.mkdir(parents=True, exist_ok=True)
    args.viz_data.write_text(
        "// Generated by src/build_viz_data.py. Do not edit by hand.\n"
        "window.HEATMAP_DATA = "
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.viz_data} ({args.viz_data.stat().st_size / 1e6:.1f} MB)")

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    cell_frame = pd.DataFrame(cells)
    for learner in learners:
        path = args.figures_dir / f"residual_superiority_{learner}.png"
        render_static(cell_frame, learner, stops, meta, path)
        print(f"Wrote {path}")
    print("Diverging stops:", ", ".join(f"{s['t']:+.2f} {s['color']}" for s in stops))


if __name__ == "__main__":
    main()
