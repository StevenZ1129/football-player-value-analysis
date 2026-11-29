"""Render slide-ready figures (16:9-friendly PNGs) from existing outputs.

Reads ``output/models`` and writes ``presentation/figures``. Figures carry no
big title of their own: the slide title does that job.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

from build_viz_data import (  # noqa: E402
    AGE_LABELS,
    cell_records,
    diverging_stops,
    render_static,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "output" / "models"
OUT = ROOT / "presentation" / "figures"

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a8a69e"
PURPLE = "#57068c"  # NYU purple, used only for annotation emphasis
DPI = 220

plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 13,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


def save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"Wrote {path.relative_to(ROOT)}")


# --------------------------------------------------------------------------
# 1. Prediction setup: what one observation looks like on the time axis
# --------------------------------------------------------------------------


def fig_setup() -> None:
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(-0.3, 10.6)
    ax.set_ylim(-1.55, 2.35)
    ax.axis("off")

    ax.plot([0, 10.2], [0, 0], color=AXIS, lw=1.5)
    ax.annotate("", xy=(10.5, 0), xytext=(10.1, 0),
                arrowprops=dict(arrowstyle="-|>", color=AXIS, lw=1.5))
    ax.text(10.5, 0.12, "time", ha="right", va="bottom", fontsize=11, color=MUTED)

    # Earlier career appearances
    career = np.linspace(0.3, 4.3, 12)
    ax.vlines(career, 0, 0.32, color=GRAY, lw=3)
    # Last five appearances before the valuation date
    last5 = np.linspace(4.75, 6.15, 5)
    ax.vlines(last5, 0, 0.55, color=BLUE, lw=3.5)
    # Appearances after tau_j (not used)
    later = np.linspace(7.0, 9.3, 5)
    ax.vlines(later, 0, 0.32, color="#e1e0d9", lw=3)

    tj, tj1 = 6.6, 9.7
    for x, lab in ((tj, r"valuation $V_j$ at $\tau_j$"), (tj1, r"next valuation $V_{j+1}$")):
        ax.plot([x], [0], marker="o", ms=13, mfc=SURFACE, mec=INK, mew=2.2, zorder=5)
        ax.text(x, -0.38, lab, ha="center", va="top", fontsize=12, color=INK)

    ax.text(2.3, 0.62, "career history before $\\tau_j$\n(long-term features)", ha="center",
            va="bottom", fontsize=11.5, color=INK2)
    ax.text(5.45, 0.85, "last 5 appearances\n(recent-form block)", ha="center", va="bottom",
            fontsize=11.5, color=BLUE, fontweight="bold")
    ax.text(8.15, 0.45, "not used as input", ha="center", va="bottom", fontsize=11, color=MUTED)

    arrow = FancyArrowPatch((tj, 1.75), (tj1, 1.75), arrowstyle="-|>", mutation_scale=18,
                            color=PURPLE, lw=2)
    ax.add_patch(arrow)
    ax.text((tj + tj1) / 2, 1.9,
            r"target  $y = \log V_{j+1} - \log V_j$", ha="center", va="bottom",
            fontsize=14, color=PURPLE, fontweight="bold")
    ax.plot([tj, tj], [0.1, 1.75], color=PURPLE, lw=1, ls=(0, (3, 3)))
    ax.plot([tj1, tj1], [0.1, 1.75], color=PURPLE, lw=1, ls=(0, (3, 3)))

    ax.text(0, -1.2,
            "Every feature uses only matches and valuations strictly before $\\tau_j$ "
            "(checked in code). Median gap to the next valuation: 168 days.",
            ha="left", va="center", fontsize=11.5, color=INK2)
    save(fig, "01_prediction_setup.png")


# --------------------------------------------------------------------------
# 2. Target distribution (direction shares)
# --------------------------------------------------------------------------


def fig_target() -> None:
    direction = pd.read_csv(ROOT / "output" / "direction_summary.csv").set_index("direction")
    order = [("increase", "Increase"), ("zero", "No change"), ("decrease", "Decrease")]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    shares = [direction.loc[k, "share"] * 100 for k, _ in order]
    counts = [int(direction.loc[k, "count"]) for k, _ in order]
    y = np.arange(len(order))[::-1]
    ax.barh(y, shares, color=BLUE, height=0.56)
    for yi, s, c in zip(y, shares, counts):
        ax.text(s + 0.8, yi, f"{s:.1f}%  ({c:,})", va="center", fontsize=12, color=INK)
    ax.set_yticks(y, [lab for _, lab in order], fontsize=13, color=INK)
    ax.set_xlim(0, 50)
    ax.set_xticks([])
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Next recorded change, 614,772 valuation pairs", loc="left", fontsize=12,
                 color=INK2, pad=8)
    save(fig, "02_target_direction.png")


# --------------------------------------------------------------------------
# 3. Chronological split
# --------------------------------------------------------------------------


def fig_split() -> None:
    summary = pd.read_csv(MODELS / "model_data_summary.csv").set_index("metric")["value"]
    start = pd.Timestamp(summary["minimum_modeling_date"])
    val = pd.Timestamp(summary["validation_start_date"])
    test = pd.Timestamp(summary["test_start_date"])
    end = pd.Timestamp(summary["maximum_modeling_date"])
    to_x = lambda d: d.year + (d.day_of_year - 1) / 365.25  # noqa: E731

    fig, ax = plt.subplots(figsize=(9.5, 2.5))
    blocks = [
        (start, val, "#cde2fb", "Tune-train", int(float(summary["tune_train_rows"]))),
        (val, test, "#86b6ef", "Validation", int(float(summary["validation_rows"]))),
        (test, end, BLUE, "Test", int(float(summary["test_rows"]))),
    ]
    for s, e, color, lab, n in blocks:
        ax.add_patch(Rectangle((to_x(s), 0), to_x(e) - to_x(s) - 0.04, 1, facecolor=color,
                               edgecolor="none"))
        text_color = "#ffffff" if color == BLUE else INK
        ax.text((to_x(s) + to_x(e)) / 2, 0.62, lab, ha="center", va="center", fontsize=14,
                fontweight="bold", color=text_color)
        ax.text((to_x(s) + to_x(e)) / 2, 0.3, f"{n:,} rows", ha="center", va="center",
                fontsize=12, color=text_color)
    final_rows = int(float(summary["final_train_rows"]))
    ax.annotate("", xy=(to_x(test) - 0.05, 1.32), xytext=(to_x(start), 1.32),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.4))
    ax.text((to_x(start) + to_x(test)) / 2, 1.42,
            f"final refit on all rows whose next valuation is before the test date ({final_rows:,})",
            ha="center", va="bottom", fontsize=11.5, color=INK2)
    for d in (val, test):
        ax.text(to_x(d), -0.12, d.strftime("%-d %b %Y"), ha="center", va="top", fontsize=11.5,
                color=INK)
    ax.text(to_x(start), -0.12, start.strftime("%b %Y"), ha="left", va="top", fontsize=11, color=MUTED)
    ax.text(to_x(end), -0.12, end.strftime("%b %Y"), ha="right", va="top", fontsize=11, color=MUTED)
    ax.set_xlim(to_x(start) - 0.1, to_x(end) + 0.1)
    ax.set_ylim(-0.45, 1.75)
    ax.axis("off")
    save(fig, "03_chronological_split.png")


# --------------------------------------------------------------------------
# 4. Global results
# --------------------------------------------------------------------------


def fig_results() -> None:
    metrics = pd.read_csv(MODELS / "model_metrics.csv")
    metrics = metrics.loc[metrics["evaluation_split"] == "chronological_test"].set_index("model")
    sup = pd.read_csv(MODELS / "subgroup_superiority.csv")
    overall = sup.loc[sup["subgroup_type"] == "overall"].set_index("learner")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})

    rows = [
        ("M0: no change", "M0_no_change", GRAY),
        ("Ridge · long-term", "ridge_long", ORANGE),
        ("Ridge · + last 5", "ridge_combined", BLUE),
        ("LightGBM · long-term", "lgbm_long", ORANGE),
        ("LightGBM · + last 5", "lgbm_combined", BLUE),
    ]
    y = np.arange(len(rows))[::-1]
    m0 = metrics.loc["M0_no_change", "mae"]
    for yi, (lab, key, color) in zip(y, rows):
        mae = metrics.loc[key, "mae"]
        ax1.plot([0.165, mae], [yi, yi], color=GRID, lw=2, zorder=1)
        ax1.plot([mae], [yi], "o", ms=12, color=color, mec=SURFACE, mew=2, zorder=3)
        note = "" if key == "M0_no_change" else f"   −{(1 - mae / m0) * 100:.1f}% vs M0"
        ax1.text(mae + 0.0008, yi, f"{mae:.4f}{note}", va="center", fontsize=11.5, color=INK)
    ax1.set_yticks(y, [r[0] for r in rows], fontsize=12.5, color=INK)
    ax1.set_xlim(0.165, 0.207)
    ax1.set_xlabel("Test MAE on Δ log value (lower is better; axis does not start at 0)", fontsize=11)
    ax1.tick_params(axis="y", length=0)
    ax1.spines["left"].set_visible(False)
    ax1.grid(axis="x", color=GRID, lw=0.8)
    ax1.set_axisbelow(True)

    learners = [("Ridge", "ridge"), ("LightGBM", "lgbm")]
    y2 = np.arange(len(learners))[::-1]
    for yi, (lab, key) in zip(y2, learners):
        g = overall.loc[key, "relative_gain"] * 100
        lo = overall.loc[key, "relative_gain_ci_low"] * 100
        hi = overall.loc[key, "relative_gain_ci_high"] * 100
        ax2.plot([lo, hi], [yi, yi], color=BLUE, lw=3, solid_capstyle="round")
        ax2.plot([g], [yi], "o", ms=12, color=BLUE, mec=SURFACE, mew=2)
        ax2.text(hi + 0.06, yi, f"+{g:.2f}%  [{lo:.2f}, {hi:.2f}]", va="center", fontsize=12,
                 color=INK)
    ax2.axvline(0, color=INK2, lw=1)
    ax2.set_yticks(y2, [l for l, _ in learners], fontsize=12.5, color=INK)
    ax2.set_xlim(-0.2, 1.9)
    ax2.set_ylim(-0.7, 1.7)
    ax2.set_xlabel("MAE reduction from adding last 5 matches\n(player-level bootstrap 95% CI)", fontsize=11)
    ax2.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax2.grid(axis="x", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=4)
    save(fig, "04_global_results.png")


# --------------------------------------------------------------------------
# 5. Heatmap (slide version) and 6. gain by age
# --------------------------------------------------------------------------


def fig_heatmap() -> None:
    sup = pd.read_csv(MODELS / "subgroup_superiority.csv")
    summary = pd.read_csv(MODELS / "model_data_summary.csv").set_index("metric")["value"]
    cells = pd.DataFrame(cell_records(sup))
    meta = {"testStart": str(summary["test_start_date"])}
    for learner in ("lgbm", "ridge"):
        path = OUT / f"05_heatmap_{learner}.png"
        render_static(cells, learner, diverging_stops(), meta, path, show_title=False,
                      surface=SURFACE, figsize=(7.6, 5.0), show_subtitle=False,
                      show_players=False)
        print(f"Wrote {path.relative_to(ROOT)}")


def fig_age() -> None:
    sup = pd.read_csv(MODELS / "subgroup_superiority.csv")
    ages = ["under_20", "20_to_24", "25_to_29", "30_plus"]
    data = sup.loc[sup["subgroup_type"] == "age_group"].set_index(["learner", "age_group"])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(ages))
    offsets = {"lgbm": -0.12, "ridge": 0.12}
    colors = {"lgbm": BLUE, "ridge": MUTED}
    labels = {"lgbm": "LightGBM", "ridge": "Ridge"}
    for learner in ("lgbm", "ridge"):
        g = np.array([data.loc[(learner, a), "relative_gain"] * 100 for a in ages])
        lo = np.array([data.loc[(learner, a), "relative_gain_ci_low"] * 100 for a in ages])
        hi = np.array([data.loc[(learner, a), "relative_gain_ci_high"] * 100 for a in ages])
        xs = x + offsets[learner]
        ax.vlines(xs, lo, hi, color=colors[learner], lw=3)
        ax.plot(xs, g, "o", ms=11, color=colors[learner], mec=SURFACE, mew=2, label=labels[learner])
        for xi, gi in zip(xs, g):
            ax.text(xi + (-0.08 if learner == "lgbm" else 0.08), gi, f"{gi:+.1f}%",
                    ha="right" if learner == "lgbm" else "left", va="center", fontsize=11,
                    color=INK)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [AGE_LABELS[a] for a in ages], fontsize=13, color=INK)
    ax.set_ylabel("MAE reduction from last 5 matches")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, loc="upper right", fontsize=12)
    ax.set_xlim(-0.5, 3.5)
    ax.text(-0.45, ax.get_ylim()[0] + 0.1, "Lines: player-level bootstrap 95% CI", fontsize=10.5,
            color=MUTED, va="bottom")
    save(fig, "06_gain_by_age.png")


# --------------------------------------------------------------------------
# 7. What the model uses: SHAP
# --------------------------------------------------------------------------

FEATURE_LABELS = {
    "previous_delta_log_v": "Previous value change",
    "age_years": "Age",
    "log_market_value": "Current market value (log)",
    "days_since_last_appearance": "Days since last appearance",
    "valuation_month": "Valuation month",
    "player_club_domestic_competition_id": "League",
    "last5_minutes": "Minutes, last 5",
    "country_of_citizenship": "Citizenship",
    "valuation_count_prior": "Number of prior valuations",
    "last5_span_days": "Days spanned by last 5",
    "last5_minutes_per_match_dev": "Last-5 minutes vs career avg",
    "days_since_previous_valuation": "Days since previous valuation",
    "last5_goals": "Goals, last 5",
    "career_matches": "Career matches",
}


def fig_shap() -> None:
    shap = pd.read_csv(MODELS / "lgbm_shap_summary.csv")
    top = shap.head(12).iloc[::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})

    colors = [BLUE if b == "recent" else GRAY for b in top["block"]]
    ax1.barh(np.arange(len(top)), top["all"], color=colors, height=0.66)
    ax1.set_yticks(np.arange(len(top)),
                   [FEATURE_LABELS.get(f, f) for f in top["feature"]], fontsize=11.5, color=INK)
    ax1.tick_params(axis="y", length=0)
    ax1.spines["left"].set_visible(False)
    ax1.set_xlabel("Mean |SHAP| on test set (LightGBM + last 5)", fontsize=11)
    ax1.grid(axis="x", color=GRID, lw=0.8)
    ax1.set_axisbelow(True)
    ax1.legend(handles=[Rectangle((0, 0), 1, 1, color=BLUE), Rectangle((0, 0), 1, 1, color=GRAY)],
               labels=["Recent-form feature", "Long-term / context feature"], frameon=False,
               loc="lower right", fontsize=11)

    ages = ["under_20", "20_to_24", "25_to_29", "30_plus"]
    sums = shap.groupby("block")[ages].sum()
    share = (sums.loc["recent"] / sums.sum()) * 100
    xs = np.arange(len(ages))
    ax2.bar(xs, share.values, color=BLUE, width=0.6)
    for xi, v in zip(xs, share.values):
        ax2.text(xi, v + 0.6, f"{v:.0f}%", ha="center", va="bottom", fontsize=12, color=INK)
    ax2.set_xticks(xs, [AGE_LABELS[a] for a in ages], fontsize=12, color=INK)
    ax2.set_yticks([])
    ax2.spines[["left"]].set_visible(False)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylim(0, max(share.values) * 1.25)
    ax2.set_title("Share of total |SHAP| from recent-form features", fontsize=11.5, color=INK2,
                  loc="left", pad=8)
    fig.tight_layout(w_pad=3)
    save(fig, "07_shap.png")


def fig_shap_share() -> None:
    """Standalone version of the right panel of 07_shap for a half-width slot."""
    shap = pd.read_csv(MODELS / "lgbm_shap_summary.csv")
    ages = ["under_20", "20_to_24", "25_to_29", "30_plus"]
    sums = shap.groupby("block")[ages].sum()
    share = (sums.loc["recent"] / sums.sum()) * 100
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    xs = np.arange(len(ages))
    ax.bar(xs, share.values, color=BLUE, width=0.6)
    for xi, v in zip(xs, share.values):
        ax.text(xi, v + 0.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=15, color=INK)
    ax.set_xticks(xs, [AGE_LABELS[a] for a in ages], fontsize=14, color=INK)
    ax.set_yticks([])
    ax.spines[["left"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(share.values) * 1.22)
    save(fig, "07b_recent_shap_share_by_age.png")


def _dot_ci(ax, ys, values, lows, highs, color, label):
    ax.hlines(ys, lows, highs, color=color, lw=3)
    ax.plot(values, ys, "o", ms=10, color=color, mec=SURFACE, mew=2, label=label)


def fig_ablation() -> None:
    """Gain of the long-term model plus ONE recent feature family."""
    abl = pd.read_csv(MODELS / "feature_family_ablation.csv")
    order = [("all_recent", "All recent features"), ("only_availability", "Availability"),
             ("only_playing_time", "Playing time"), ("only_scoring", "Scoring"),
             ("only_discipline", "Discipline")]
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    ys = np.arange(len(order))[::-1].astype(float)
    for learner, color, off, lab in (("lgbm", BLUE, 0.13, "LightGBM"), ("ridge", MUTED, -0.13, "Ridge")):
        d = abl.loc[abl["learner"] == learner].set_index("variant")
        vals = np.array([d.loc[v, "gain_vs_long"] * 100 for v, _ in order])
        lo = np.array([d.loc[v, "gain_ci_low"] * 100 for v, _ in order])
        hi = np.array([d.loc[v, "gain_ci_high"] * 100 for v, _ in order])
        _dot_ci(ax, ys + off, vals, lo, hi, color, lab)
        for y, v, h in zip(ys + off, vals, hi):
            ax.text(max(h, v) + 0.04, y, f"{v:+.2f}%", va="center", fontsize=10.5, color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(ys, [lab for _, lab in order], fontsize=12.5, color=INK)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.set_xlabel("MAE reduction vs. long-term model (95% CI)", fontsize=11)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.25, 1.25)
    ax.legend(frameon=False, loc="lower right", fontsize=11)
    save(fig, "11_feature_family_ablation.png")


def fig_breakdowns() -> None:
    """Gain by days to the next valuation and by current value tier."""
    br = pd.read_csv(MODELS / "error_breakdowns.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=True)
    for ax, dim, title in ((axes[0], "horizon", "Days to the next valuation"),
                           (axes[1], "value_tier", "Current market value")):
        d = br.loc[br["dimension"] == dim]
        groups = list(dict.fromkeys(d["group_label"]))
        xs = np.arange(len(groups)).astype(float)
        for learner, color, off, lab in (("lgbm", BLUE, -0.12, "LightGBM"), ("ridge", MUTED, 0.12, "Ridge")):
            dl = d.loc[d["learner"] == learner].set_index("group_label").loc[groups]
            g = dl["gain_vs_long"].to_numpy() * 100
            ax.vlines(xs + off, dl["gain_ci_low"] * 100, dl["gain_ci_high"] * 100, color=color, lw=3)
            ax.plot(xs + off, g, "o", ms=10, color=color, mec=SURFACE, mew=2, label=lab)
            if learner == "lgbm":
                for xi, gi in zip(xs + off, g):
                    ax.text(xi - 0.09, gi, f"{gi:+.1f}%", ha="right", va="center", fontsize=10.5, color=INK)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(xs, groups, fontsize=11.5, color=INK)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, loc="left", fontsize=12.5, color=INK, fontweight="bold", pad=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.55, len(groups) - 0.45)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    axes[0].set_ylabel("MAE reduction from last 5 matches")
    axes[1].legend(frameon=False, loc="upper left", fontsize=11)
    fig.tight_layout(w_pad=2.5)
    save(fig, "12_gain_by_horizon_and_value.png")


def fig_bias_by_age() -> None:
    """Mean signed residual by age group for both LightGBM models."""
    import json as _json
    text = (ROOT / "viz" / "data" / "heatmap_data.js").read_text(encoding="utf-8")
    cells = _json.loads(text[text.index("=") + 1:].strip().rstrip(";"))["cells"]
    ages = ["under_20", "20_to_24", "25_to_29", "30_plus"]
    pick = {c["age"]: c for c in cells if c["learner"] == "lgbm" and c["league"] == "all"
            and c["tier"] == "all" and c["position"] == "all"}
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    xs = np.arange(len(ages)).astype(float)
    for key, color, off, lab in (("biasLong", ORANGE, -0.15, "Long-term"),
                                 ("biasCombined", BLUE, 0.15, "+ recent form")):
        v = np.array([pick[a][key] for a in ages])
        lo = np.array([pick[a][key + "Low"] for a in ages])
        hi = np.array([pick[a][key + "High"] for a in ages])
        ax.bar(xs + off, v, width=0.28, color=color, label=lab)
        ax.vlines(xs + off, lo, hi, color=INK, lw=1.2)
    for xi, a in zip(xs, ages):
        v, lo, hi = pick[a]["biasLong"], pick[a]["biasLongLow"], pick[a]["biasLongHigh"]
        ax.text(xi - 0.15, hi + 0.008 if v >= 0 else lo - 0.008, f"{v:+.2f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=10.5, color=INK)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(xs, [AGE_LABELS[a] for a in ages], fontsize=12.5, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Mean observed − predicted (log pts)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=11)
    ax.set_title("LightGBM; positive = the model predicts too low", loc="left", fontsize=10.5,
                 color=MUTED, pad=6)
    ax.set_ylim(-0.06, 0.24)
    save(fig, "13_bias_by_age.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_setup()
    fig_target()
    fig_split()
    fig_results()
    fig_heatmap()
    fig_age()
    fig_shap()
    fig_shap_share()
    fig_ablation()
    fig_breakdowns()
    fig_bias_by_age()


if __name__ == "__main__":
    main()
