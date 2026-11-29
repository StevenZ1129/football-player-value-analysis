"""Build the final presentation from the team's Google Slides template.

Input : presentation/deck/original_from_google.pptx (File > Download > .pptx)
Output: presentation/deck/Team8_Final_Presentation.pptx

Keeps the title slide, drops the template's sample pages, and rebuilds the
content slides on the template's TITLE_ONLY layout (NYU logo, page number).
Figures come from presentation/figures (src/make_slide_figures.py).
"""

from __future__ import annotations

from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "presentation" / "deck" / "original_from_google.pptx"
OUT = ROOT / "presentation" / "deck" / "Team8_Final_Presentation.pptx"
FIG = ROOT / "presentation" / "figures"

PURPLE = RGBColor(0x57, 0x06, 0x8C)
VIOLET = RGBColor(0x89, 0x00, 0xE1)
TINT = RGBColor(0xF3, 0xEB, 0xFA)
INK = RGBColor(0x1A, 0x1A, 0x1A)
INK2 = RGBColor(0x52, 0x51, 0x4E)
MUTED = RGBColor(0x89, 0x87, 0x81)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLUE = RGBColor(0x2A, 0x78, 0xD6)
ORANGE = RGBColor(0xEB, 0x68, 0x34)
GRAY = RGBColor(0xA8, 0xA6, 0x9E)
FONT = "Arial"

LEFT, RIGHT = 0.45, 9.55
WIDTH = RIGHT - LEFT
TOP = 1.3
BOTTOM = 4.85


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def drop_template_slides(prs: Presentation, keep: int = 1) -> None:
    sld_ids = prs.slides._sldIdLst
    for sld_id in list(sld_ids)[keep:]:
        prs.part.drop_rel(sld_id.rId)
        sld_ids.remove(sld_id)


def layout(prs: Presentation, name: str):
    return next(l for l in prs.slide_layouts if l.name == name)


def style_run(run, size, bold=False, color=INK, italic=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def set_title(slide, text: str, size: int = 24) -> None:
    title = slide.shapes.title
    tf = title.text_frame
    tf.clear()
    run = tf.paragraphs[0].add_run()
    run.text = text
    style_run(run, size, bold=True, color=PURPLE)


def set_bullet(paragraph, char: str = "•", indent_in: float = 0.22) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent_in))))
    pPr.set("indent", str(-int(Inches(indent_in))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu_font = etree.SubElement(pPr, qn("a:buFont"))
    bu_font.set("typeface", FONT)
    bu_char = etree.SubElement(pPr, qn("a:buChar"))
    bu_char.set("char", char)


def text_box(slide, x, y, w, h, paragraphs, anchor=MSO_ANCHOR.TOP, margin=0.0, name=None):
    """paragraphs: list of dicts with keys runs=[(text, opts)], bullet, align,
    space_after (pt)."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    fill_paragraphs(tf, paragraphs)
    return box


def fill_paragraphs(tf, paragraphs) -> None:
    for i, para in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = para.get("align", PP_ALIGN.LEFT)
        if para.get("space_after") is not None:
            p.space_after = Pt(para["space_after"])
        if para.get("bullet"):
            set_bullet(p, para.get("bullet_char", "•"))
        for text, opts in para["runs"]:
            run = p.add_run()
            run.text = text
            style_run(run, opts.get("size", 14), opts.get("bold", False),
                      opts.get("color", INK), opts.get("italic", False))
            if opts.get("link"):
                run.hyperlink.address = opts["link"]


def para(text, size=14, bold=False, color=INK, italic=False, **kw):
    return {"runs": [(text, dict(size=size, bold=bold, color=color, italic=italic))], **kw}


def card(slide, x, y, w, h, fill=TINT, line=None, name=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                   Inches(w), Inches(h))
    shape.adjustments[0] = 0.06
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1.5)
    shape.shadow.inherit = False
    shape.text_frame.text = ""
    if name:
        shape.name = name
    return shape


def dot(slide, x, y, d, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def picture(slide, name, x, y, w=None, h=None, alt="", align="left"):
    """Place a figure inside the (x, y, w, h) box, keeping its aspect ratio."""
    path = FIG / name
    with Image.open(path) as im:
        ratio = im.width / im.height
    if w is not None and h is not None:
        if w / h > ratio:  # box is wider than the image
            pw, ph = h * ratio, h
        else:
            pw, ph = w, w / ratio
        if align == "center":
            x += (w - pw) / 2
        y += (h - ph) / 2
    elif w is not None:
        pw, ph = w, w / ratio
    else:
        pw, ph = h * ratio, h
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(pw), Inches(ph))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def stat(slide, x, y, w, value, label, value_size=22, h=0.82):
    card(slide, x, y, w, h)
    text_box(slide, x + 0.14, y + 0.08, w - 0.28, h - 0.16, [
        para(value, size=value_size, bold=True, color=PURPLE, space_after=2),
        para(label, size=11, color=INK2),
    ], anchor=MSO_ANCHOR.TOP)


# --------------------------------------------------------------------------
# slides
# --------------------------------------------------------------------------




SECTIONS = {
    1: "1 · PROJECT OVERVIEW",
    2: "2 · DATA & METHODOLOGY",
    3: "3 · VISUALIZATION DESIGN",
    4: "4 · IMPLEMENTATION & DEMO",
    5: "5 · KEY FINDINGS & INSIGHTS",
    6: "6 · TEAM CONTRIBUTIONS",
}


def new_slide(prs, title: str, section: int | str | None = None):
    s = prs.slides.add_slide(layout(prs, "TITLE_ONLY"))
    set_title(s, title)
    label = SECTIONS.get(section, section) if section else None
    if label:
        text_box(s, LEFT + 0.03, 0.3, 6.0, 0.25, [para(label, size=10.5, bold=True, color=VIOLET)],
                 name="Section label")
    return s


def labeled_items(slide, x, y, w, h, items, size=12, gap=7, head_color=PURPLE):
    paragraphs = [{"runs": [(f"{head}  ", dict(size=size, bold=True, color=head_color)),
                            (body, dict(size=size))], "space_after": gap}
                  for head, body in items]
    return text_box(slide, x, y, w, h, paragraphs)


# 1 · Project overview -------------------------------------------------------


def slide_overview(prs):
    s = new_slide(prs, "Project overview", 1)
    labeled_items(s, LEFT, TOP, 4.6, 3.4, [
        ("Problem.", "Player-value models are usually judged by one global error score, which "
                     "can hide where they fail."),
        ("Motivation.", "Transfermarkt values are a widely used public reference for player value. "
                        "Does recent form matter for the next update, and for whom?"),
        ("Objective.", "Measure what a player's last five matches add beyond a long-term profile, "
                       "and build linked visualizations that show where and for which players it helps."),
    ], size=14, gap=12)
    card(s, 5.35, TOP, 4.2, 3.35, fill=PURPLE, name="Research question card")
    text_box(s, 5.6, TOP + 0.2, 3.7, 2.95, [
        para("RESEARCH QUESTION", size=12, bold=True, color=WHITE, space_after=10),
        para("Do features from a player's last five appearances improve prediction of the "
             "next market-value change beyond a long-term profile, and for which age and "
             "position groups?", size=17, bold=True, color=WHITE),
    ], anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "[0:30] Problem: a single global score such as MAE or R-squared hides local failures. "
             "Motivation: market values are public, updated irregularly, and analysts care whether "
             "recent form moves them. Objective: a controlled comparison plus linked visual views "
             "that answer not only whether recent form helps but where and for whom.")


# 2 · Data & methodology -----------------------------------------------------


def slide_data(prs):
    s = new_slide(prs, "Data and prediction target", 2)
    text_box(s, LEFT, 1.15, WIDTH, 0.4, [{
        "runs": [
            ("Source: ", dict(size=12.5, bold=True)),
            ("Transfermarkt data from the ", dict(size=12.5)),
            ("dcaribou/transfermarkt-datasets", dict(size=12.5, color=VIOLET,
                                                    link="https://github.com/dcaribou/transfermarkt-datasets")),
            (" repository: player profiles, historical valuations and match appearances.",
             dict(size=12.5)),
        ]
    }])
    stats = [
        ("656,301", "valuation records"),
        ("614,772", "consecutive valuation pairs"),
        ("264,702", "modeling rows (≥ 5 prior appearances)"),
        ("36 / 31 / 33%", "next change up / none / down"),
    ]
    w, gap = 2.13, 0.19
    for i, (value, lab) in enumerate(stats):
        stat(s, LEFT + i * (w + gap), 1.62, w, value, lab, value_size=19)
    picture(s, "01_prediction_setup.png", LEFT, 2.6, WIDTH, 2.3, align="center",
            alt="Timeline of one observation: career history and the last five appearances "
                "before valuation date tau_j are inputs; the target is the change in log value "
                "to the next recorded valuation.")
    notes(s, "[0:35] Each row is one valuation date tau_j for one player. The target is the change "
             "in log market value to the NEXT RECORDED valuation. All features use only data "
             "strictly before tau_j, and the code asserts this. The target is balanced: 36% up, "
             "33% down, 31% unchanged; median gap to the next update is 168 days.")


def slide_models(prs):
    s = new_slide(prs, "Methodology: models and evaluation protocol", 2)
    models = [
        (GRAY, "M0: no change", "Predicts Δ log value = 0, i.e. carries the last value forward."),
        (ORANGE, "Long-term", "Age, height, position, foot, citizenship, league, career totals "
                              "and per-90 rates, current value, previous change."),
        (BLUE, "+ Last 5 matches", "Adds minutes, goals, assists, cards, per-90 rates, days "
                                   "since last appearance, deviation from career averages."),
    ]
    w, gap = 2.9, 0.2
    for i, (color, head, body) in enumerate(models):
        x = LEFT + i * (w + gap)
        card(s, x, 1.2, w, 1.35)
        dot(s, x + 0.2, 1.36, 0.16, color)
        text_box(s, x + 0.45, 1.28, w - 0.6, 0.35, [para(head, size=13.5, bold=True)])
        text_box(s, x + 0.2, 1.64, w - 0.4, 0.88, [para(body, size=11.5, color=INK2)])
    text_box(s, LEFT, 2.62, WIDTH, 0.55, [
        {"runs": [("Learners: ", dict(size=12, bold=True)),
                  ("Ridge and LightGBM, same rows and grid within a learner, tuned on validation MAE.",
                   dict(size=12))], "space_after": 2},
        {"runs": [("Comparison: ", dict(size=12, bold=True)),
                  ("T = |r_long| − |r_combined| per row (Mühlbacher & Piringer, 2013), with "
                   "player-level bootstrap 95% CIs.", dict(size=12))]},
    ])
    picture(s, "03_chronological_split.png", LEFT, 3.2, WIDTH, 1.68, align="center",
            alt="Chronological split: tune-train to June 2021, validation to June 2023, test after.")
    notes(s, "[0:35] The only difference between long-term and combined within a learner is the "
             "recent-form block, so this is a feature-block ablation. The split is by time: "
             "training targets are fully observed before validation, validation before test, and "
             "intervals crossing a boundary are dropped. T is the key paper's residual-superiority "
             "target: positive means recent form reduced the error for that row.")


# 3 · Visualization design ---------------------------------------------------


def slide_design_heatmap(prs):
    s = new_slide(prs, "Design: residual-superiority heatmap", 3)
    picture(s, "10_demo_heatmap_only.png", LEFT, 1.2, 4.5, 3.65,
            alt="Interactive heatmap of relative MAE reduction by age group and position.")
    labeled_items(s, 5.15, 1.2, RIGHT - 5.15, 3.7, [
        ("Layout.", "Age band × position grid plus “All” margins: the key paper's partition view, "
                    "2D cells and 1D summaries at once."),
        ("Color.", "Diverging blue–red with a gray zero, symmetric ±3%, equally light arms so "
                   "equal gains look equal; avoids a red–green pair."),
        ("Texture.", "Hatching when the 95% CI includes 0: uncertainty is shown without hiding "
                     "the estimate."),
        ("Sparsity.", "Cells with < 50 test rows are withheld instead of colored."),
        ("Labels.", "Value and CI printed in each cell for exact reading."),
        ("Interaction.", "Switch metric (MAE reduction or bias), filter league and value tier "
                         "with every CI recomputed, toggle Ridge / LightGBM, click for players."),
    ], size=11.5, gap=6)
    notes(s, "[0:45] Why a heatmap: the question is two categorical factors (age, position) and one "
             "signed quantity, so a grid with color is the most compact encoding, and the margins "
             "give the one-dimensional answers. Why diverging: the sign matters, helps versus hurts, "
             "so zero is a neutral gray. Why hatching: a small cell with a big color can be noise; "
             "texture flags that without removing information. Why withhold sparse cells: coloring "
             "a cell with 20 rows would invite over-reading. The bias metric uses a second diverging "
             "palette (orange = predicted too low, purple = too high) so it cannot be confused "
             "with the gain view.")


def slide_design_timeline(prs):
    s = new_slide(prs, "Design: linked views and player timeline", 3)
    picture(s, "09_demo_timeline.png", LEFT, 1.2, 5.25, 3.25,
            alt="Linked player timeline: minutes, recent-form effect, valuation steps and residuals.")
    text_box(s, LEFT, 4.5, 5.25, 0.4, [
        para("Test period shaded · player data loaded on demand · the page states that alignment "
             "in time is not causation.", size=10.5, color=MUTED),
    ])
    x2 = 5.95
    labeled_items(s, x2, 1.2, RIGHT - x2, 3.7, [
        ("Overview → detail.", "Cell → players → one player's timeline, linked by selection."),
        ("Shared time axis.", "Four stacked panels with their own units, no dual axis; a "
                              "crosshair reads all of them at once."),
        ("Recent-form effect.", "How much the last-5 features moved each prediction: SHAP sum "
                                "(LightGBM) or coefficient × value (Ridge)."),
        ("Faithful marks.", "Value as a step line; the form line breaks at gaps over 60 days."),
        ("Errors when known.", "Residuals sit at the next valuation date; orange = long-term, "
                               "blue = + recent form everywhere."),
    ], size=11.5, gap=6)
    notes(s, "[0:45] The heatmap answers where; the timeline answers why for this player. Panels "
             "are juxtaposed on one time axis because minutes, euros and log errors have different "
             "units. Residuals appear at the date the next valuation is published, which is when "
             "the error becomes knowable. The recent-form effect panel is the local explanation "
             "from the proposal: for each prediction, how much the recent-form block pushed it up "
             "or down. The color code for the two models is the same across every chart.")


# 4 · Implementation & demo --------------------------------------------------


def slide_implementation(prs):
    s = new_slide(prs, "Implementation: from raw tables to a linked web view", 4)
    stages = [
        ("Data", "3 dcaribou tables: valuations, players, appearances"),
        ("Features", "pandas as-of joins; leakage checks asserted in code"),
        ("Models", "Ridge, LightGBM; validation tuning; bootstrap; SHAP; ablation"),
        ("Viz data", "Python → JS: heatmap cells, player sums, 100 timeline shards"),
        ("Web app", "D3.js v7 + HTML/CSS; static, no server needed"),
    ]
    w, arrow = 1.62, 0.25
    gap = (WIDTH - 5 * w) / 4
    for i, (head, body) in enumerate(stages):
        x = LEFT + i * (w + gap)
        card(s, x, 1.2, w, 1.25, fill=PURPLE if i == 4 else TINT)
        ink = WHITE if i == 4 else INK
        text_box(s, x + 0.12, 1.28, w - 0.24, 1.3, [
            para(f"{i + 1}  {head}", size=13, bold=True, color=WHITE if i == 4 else PURPLE,
                 space_after=4),
            para(body, size=10.5, color=ink),
        ])
        if i < 4:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + w + (gap - arrow) / 2),
                                   Inches(1.7), Inches(arrow), Inches(0.24))
            a.fill.solid()
            a.fill.fore_color.rgb = VIOLET
            a.line.fill.background()
            a.shadow.inherit = False
    half = (WIDTH - 0.3) / 2
    card(s, LEFT, 2.7, half, 1.75, fill=WHITE, line=PURPLE)
    text_box(s, LEFT + 0.2, 2.82, half - 0.4, 1.55, [
        para("Tools", size=13, bold=True, color=PURPLE, space_after=6),
        para("Python 3 · pandas · NumPy · scikit-learn · LightGBM · matplotlib", size=12,
             space_after=4),
        para("D3.js v7 · HTML / CSS / JavaScript", size=12, space_after=4),
        para("Git + GitHub for the shared repository", size=12),
    ])
    x2 = LEFT + half + 0.3
    card(s, x2, 2.7, half, 1.75, fill=WHITE, line=PURPLE)
    text_box(s, x2 + 0.2, 2.82, half - 0.4, 1.55, [
        para("Engineering details", size=13, bold=True, color=PURPLE, space_after=6),
        para("One script per stage, rerunnable from the raw data with a fixed seed.", size=11.5,
             bullet=True, space_after=4),
        para("Test set: 53,600 rows; cells and CIs precomputed for 15 league × value filters "
             "(3.4 MB); timelines 12.6 MB in 100 files loaded per player.", size=11.5,
             bullet=True, space_after=4),
        para("Static figures for slides come from the same outputs.", size=11.5, bullet=True),
    ])
    notes(s, "[0:30] Scripts: train_value_models.py builds features and trains and evaluates the "
             "models; build_viz_data.py turns results into compact data for the browser; the page "
             "in viz/ is plain HTML, CSS and D3 with no backend, so it opens directly from disk. "
             "Timelines are sharded so the page loads only the selected player's history.")


def slide_demo(prs):
    s = new_slide(prs, "Live demo", 4)
    picture(s, "08_demo_heatmap_panel.png", LEFT, 1.2, 4.1, 3.65,
            alt="Interactive heatmap with the selected cell's player distribution and lists.")
    x2 = 4.75
    picture(s, "09_demo_timeline.png", x2, 1.2, RIGHT - x2, 2.6,
            alt="Linked player timeline for Justin Kalumba: minutes, valuation steps and residuals.")
    steps = [
        "Hover a cell; switch the metric to bias",
        "Filter: top-5 leagues, value ≥ €10m",
        "Click a cell: player distribution and lists",
        "Click a player: timeline + recent-form effect",
    ]
    paragraphs = [{"runs": [(f"{i}  ", dict(size=12, bold=True, color=PURPLE)),
                            (t, dict(size=12))], "space_after": 3}
                  for i, t in enumerate(steps, 1)]
    text_box(s, x2, 3.92, RIGHT - x2, 0.95, paragraphs)
    notes(s, "[1:00] Live: run  python3 -m http.server 8765 --directory viz  and open "
             "localhost:8765; if it fails, talk over these screenshots. 1) Hover Under 20 Attack, then "
             "switch the metric to bias: young players are predicted too low. 2) Filter top-5 leagues "
             "and value at least 10m: gains get larger. 3) Click a cell: most players change little, "
             "a few a lot. 4) Click a player; the recent-form effect panel shows how the last five "
             "matches moved each prediction. Default example Justin "
             "Kalumba, right winger in Ligue 1: 7 test updates, mean absolute residual 0.446 "
             "long-term vs 0.397 with recent form. 5) Hover the timeline: the crosshair aligns "
             "minutes, the valuation update and both residuals.")


# 5 · Key findings -----------------------------------------------------------


def slide_results(prs):
    s = new_slide(prs, "Finding 1: a small but reliable overall gain", 5)
    picture(s, "04_global_results.png", LEFT, 1.2, WIDTH, 3.05, align="center",
            alt="Test MAE for five models and the MAE reduction from adding the last five "
                "matches with bootstrap confidence intervals.")
    text_box(s, LEFT, 4.32, WIDTH, 0.55, [{
        "runs": [("Both learned models beat M0 by 9–12% MAE. Adding the last 5 matches lowers MAE "
                  "by a further ", dict(size=13)),
                 ("0.65% (Ridge)", dict(size=13, bold=True)), (" and ", dict(size=13)),
                 ("0.91% (LightGBM)", dict(size=13, bold=True)),
                 ("; both 95% CIs exclude 0.", dict(size=13))]
    }])
    notes(s, "[0:30] Small but real. Direction accuracy rises from 28.8% for M0 to 55.6% for "
             "LightGBM plus last 5. Stopping here, we would say recent form barely matters; the "
             "heatmap shows why that is wrong for some players.")


def slide_heatmap(prs):
    s = new_slide(prs, "Finding 2: gains concentrate in young players", 5)
    picture(s, "05_heatmap_lgbm.png", LEFT - 0.1, 1.15, 5.75, 3.75,
            alt="Heatmap of relative MAE reduction by age group and position for LightGBM.")
    x = 6.0
    callouts = [
        ("+2.7%", "Under-20 attackers, CI [1.5, 4.1]"),
        ("+1.4%", "Age 20–24: significant at every position"),
        ("≈ 0", "Age 30+: no cell distinguishable from 0"),
    ]
    for i, (value, lab) in enumerate(callouts):
        stat(s, x, 1.25 + i * 1.0, RIGHT - x, value, lab, value_size=22, h=0.86)
    text_box(s, x, 4.3, RIGHT - x, 0.55, [
        para("LightGBM. Blue: recent form lowered error. Hatching: 95% CI includes 0.",
             size=10.5, color=MUTED),
    ])
    notes(s, "[0:35] Read it top to bottom: the benefit fades with age, and it holds across "
             "positions for players under 25. Under 20 overall: +2.3%. The 30+ row is hatched "
             "everywhere: no reliable effect.")


def slide_age(prs):
    s = new_slide(prs, "Backup: gain and SHAP share by age", "BACKUP")
    text_box(s, LEFT, 1.18, 5.3, 0.35, [para("MAE reduction from the last 5 matches (95% CI)",
                                             size=12.5, bold=True, color=INK2)])
    picture(s, "06_gain_by_age.png", LEFT, 1.55, 5.3, 2.5,
            alt="Gain by age group: positive under 30 for both learners, about zero or negative at 30+.")
    x2 = 6.0
    text_box(s, x2, 1.18, RIGHT - x2, 0.35, [para("Share of LightGBM |SHAP| from recent form",
                                                  size=12.5, bold=True, color=INK2)])
    picture(s, "07b_recent_shap_share_by_age.png", x2, 1.55, RIGHT - x2, 2.5, align="center",
            alt="Share of SHAP attribution from recent-form features: 24% under 20 down to 11% at 30+.")
    card(s, LEFT, 4.15, WIDTH, 0.7)
    text_box(s, LEFT + 0.2, 4.15, WIDTH - 0.4, 0.7, [{
        "runs": [("Strongest recent feature: days since last appearance. ", dict(size=12.5, bold=True)),
                 ("In 26% of test rows the last appearance was more than 180 days before the "
                  "valuation.", dict(size=12.5))]
    }], anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "Two independent views agree: what the model gains (error reduction) and what "
             "it uses (SHAP share, 24% under 20 down to 11% at 30+). For veterans the long-term "
             "profile already says most of it; being on the pitch at all carries signal.")


def slide_ablation(prs):
    s = new_slide(prs, "Finding 3: minutes and availability, not goals", 5)
    picture(s, "11_feature_family_ablation.png", LEFT - 0.05, 1.15, 5.85, 3.75,
            alt="MAE reduction when adding one recent feature family at a time.")
    x = 6.3
    callouts = [
        ("+0.54%", "Availability alone (days since last match, span): LightGBM"),
        ("+0.64%", "Playing time alone recovers almost all of Ridge's gain"),
        ("≈ 0", "Cards add nothing; goals and assists add only 0.2–0.3%"),
    ]
    for i, (value, lab) in enumerate(callouts):
        stat(s, x, 1.25 + i * 1.0, RIGHT - x, value, lab, value_size=20, h=0.86)
    text_box(s, x, 4.3, RIGHT - x, 0.55, [
        para("Long-term model + one recent family; hyperparameters fixed to the combined "
             "model's.", size=10.5, color=MUTED),
    ])
    notes(s, "[0:30] We refit the model adding one recent feature family at a time. Whether and how "
             "much a player has been playing explains the gain; scoring adds little and discipline "
             "nothing. Dropping availability halves LightGBM's gain; dropping playing time removes "
             "three quarters of Ridge's.")


def slide_when(prs):
    s = new_slide(prs, "Finding 4: near-term updates and valuable players", 5)
    picture(s, "12_gain_by_horizon_and_value.png", LEFT, 1.15, WIDTH, 2.95, align="center",
            alt="Gain by days to the next valuation and by current value tier.")
    card(s, LEFT, 4.18, WIDTH, 0.67)
    text_box(s, LEFT + 0.2, 4.18, WIDTH - 0.4, 0.67, [{
        "runs": [("Recent form helps when the next update comes within 150 days (+1.8 to +2.5%) "
                  "and for players worth ≥ €10m (+2.0%); ", dict(size=12.5, bold=True)),
                 ("for updates more than 150 days ahead it slightly hurts.", dict(size=12.5))]
    }], anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "[0:20] Recent form matters for the next update when it comes soon, and for expensive "
             "players whose recent matches are closely watched. Over longer horizons the last five "
             "matches are old news by the time the value is updated.")


def slide_bias(prs):
    s = new_slide(prs, "Finding 5: young players are predicted too low", 5)
    picture(s, "14_demo_bias_heatmap.png", LEFT, 1.2, 4.45, 3.65,
            alt="Bias heatmap of the long-term model: orange cells are predicted too low.")
    x2 = 5.15
    picture(s, "13_bias_by_age.png", x2, 1.15, RIGHT - x2, 2.85, align="center",
            alt="Mean residual by age for both LightGBM models.")
    card(s, x2, 4.1, RIGHT - x2, 0.75)
    text_box(s, x2 + 0.18, 4.1, RIGHT - x2 - 0.36, 0.75, [{
        "runs": [("Under 20: +0.18 log points (≈ 20%) too low ", dict(size=12, bold=True)),
                 ("in both models. Adding recent form does not remove the bias.", dict(size=12))]
    }], anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "[0:25] Switching the heatmap to the bias metric shows a different problem: both models "
             "systematically under-predict how much young players rise, about 20 percent, and "
             "slightly over-predict players over 30. Recent form barely changes this, so the gap "
             "is not about missing recent matches; it points to factors outside our features.")


def slide_limitations(prs):
    s = new_slide(prs, "Limitations and evaluation", 5)
    w = 5.3
    card(s, LEFT, TOP, w, 3.0)
    text_box(s, LEFT + 0.25, TOP + 0.2, w - 0.5, 2.7, [
        para("Limitations", size=15, bold=True, color=PURPLE, space_after=8),
        para("A target exists only when Transfermarkt publishes a new value; we predict the size "
             "of the next recorded change, not its timing.", size=12.5, bullet=True, space_after=6),
        para("Only players with ≥ 5 recorded prior appearances; match coverage is limited to "
             "the competitions in the dataset.", size=12.5, bullet=True, space_after=6),
        para("Associations, not causal effects of form on value.", size=12.5, bullet=True,
             space_after=6),
        para("Scope vs. proposal: one dataset, one 5-match window, Ridge + LightGBM.",
             size=12.5, bullet=True),
    ])
    x2 = LEFT + w + 0.3
    card(s, x2, TOP, RIGHT - x2, 3.0, fill=WHITE, line=PURPLE)
    text_box(s, x2 + 0.25, TOP + 0.2, RIGHT - x2 - 0.5, 2.7, [
        para("Evaluation", size=15, bold=True, color=PURPLE, space_after=8),
        para("Not yet completed.", size=13, bold=True, space_after=6),
        para("A user evaluation of the interface has not been carried out. The model results are "
             "evaluated on a held-out test period with bootstrap CIs.", size=12.5, color=INK2),
    ])
    notes(s, "[0:15] Be upfront about the selection effect and stale match histories. Evaluation of "
             "the interface with users has not been done yet; only the models are evaluated, on a "
             "held-out test period.")


# 6 · Team contributions -----------------------------------------------------


def slide_team(prs):
    s = new_slide(prs, "Team contributions", 6)
    members = [
        ("Xupei Zhang", [
            "Data pipeline, target audit and leakage checks",
            "Model training and evaluation: Ridge, LightGBM, validation tuning, bootstrap",
            "D3 heatmap and linked timeline; slide figures",
            "Shared GitHub repository",
        ], False),
        ("Ishanvi Patel", [
            "Residual-superiority heatmap and subgroup filters (role in the Nov 3 update)",
            "[Please confirm or edit]",
        ], True),
        ("Lisa Zhang", [
            "Linked player timeline (role in the Nov 3 update)",
            "[Please confirm or edit]",
        ], True),
    ]
    w, gap = 2.9, 0.2
    for i, (name, items, unconfirmed) in enumerate(members):
        x = LEFT + i * (w + gap)
        card(s, x, TOP, w, 2.75)
        paragraphs = [para(name, size=16, bold=True, color=PURPLE, space_after=8)]
        for item in items:
            confirm = item.startswith("[")
            paragraphs.append(para(item, size=12, bullet=not confirm, space_after=5,
                                   italic=confirm, color=MUTED if confirm else INK))
        text_box(s, x + 0.22, TOP + 0.22, w - 0.44, 2.4, paragraphs)
    notes(s, "[0:20] Each member names their own part in one sentence. Ishanvi's and Lisa's entries "
             "are taken from the roles in our Nov 3 project update and must be confirmed.")


def slide_takeaways(prs):
    s = new_slide(prs, "Takeaways")
    items = [
        ("+0.9%", "Overall MAE reduction from recent form (LightGBM); the 95% CI excludes 0."),
        ("Young · soon · minutes", "Gains concentrate in young players, near-term updates, and "
                                   "playing time and availability, not goals."),
        ("+0.18", "Under-20 values are predicted too low (log pts); recent form does not fix it."),
    ]
    w, gap = 2.9, 0.2
    for i, (value, body) in enumerate(items):
        x = LEFT + i * (w + gap)
        card(s, x, TOP, w, 2.15)
        text_box(s, x + 0.22, TOP + 0.22, w - 0.44, 1.8, [
            para(value, size=18 if i == 1 else 24, bold=True, color=PURPLE, space_after=10),
            para(body, size=14, color=INK),
        ])
    text_box(s, LEFT, 3.75, WIDTH, 0.6, [para("Thank you. Questions?", size=20, bold=True,
                                              color=PURPLE)], anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "[0:15] Recap in three sentences: small but real overall; concentrated where it should be; "
             "and a bias that recent form cannot fix. Then open for questions. Likely questions and "
             "answers are in presentation/slides_outline.md.")


def slide_backup_ridge(prs):
    s = new_slide(prs, "Backup: the same heatmap for Ridge", "BACKUP")
    picture(s, "05_heatmap_ridge.png", LEFT, 1.15, WIDTH, 3.75, align="center",
            alt="Heatmap of relative MAE reduction for Ridge.")
    notes(s, "Ridge agrees on the main pattern: positive under 30, negative at 30+ "
             "(-0.4%, CI -0.8 to -0.1). Ridge alpha 100,000.")


def slide_backup_shap(prs):
    s = new_slide(prs, "Backup: what the model uses (SHAP)", "BACKUP")
    picture(s, "07_shap.png", LEFT, 1.2, WIDTH, 3.65, align="center",
            alt="Top 12 features by mean absolute SHAP; recent-form features highlighted.")
    notes(s, "LightGBM uses an L1 objective, 31 leaves, 152 and 208 boosting rounds for the "
             "long-term and combined models, learning rate 0.03.")


def main() -> None:
    prs = Presentation(str(SRC))
    drop_template_slides(prs, keep=1)
    notes(prs.slides[0], "[0:10] We asked whether a player's last five matches help predict their "
                         "next market-value change and, more importantly for this class, for whom "
                         "it helps, using visualization to find out.")
    for build in (slide_overview, slide_data, slide_models,
                  slide_design_heatmap, slide_design_timeline,
                  slide_implementation, slide_demo,
                  slide_results, slide_heatmap, slide_ablation, slide_when, slide_bias,
                  slide_limitations, slide_team, slide_takeaways,
                  slide_backup_ridge, slide_age, slide_backup_shap):
        build(prs)
    prs.save(str(OUT))
    print(f"Wrote {OUT.relative_to(ROOT)} with {len(prs.slides)} slides")


if __name__ == "__main__":
    main()
