"""Capture screenshots of the interactive page (headless Chrome).

Run:  .venv/bin/python src/capture_screenshots.py

Opens viz/index.html directly from disk (no server needed) and writes
presentation/figures/08_* to 18_*. Crop boxes are CSS pixels at a 1280 px
wide window (measured from the page layout) and scaled by the device pixel
ratio.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "figures"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PAGE = (ROOT / "viz" / "index.html").as_uri()
SCALE = 2
WINDOW = (1280, 2100)

HEATMAP_CARD = (74, 170, 734, 711)
HEATMAP_AND_PANEL = (74, 170, 1206, 1181)
TIMELINE_CARD = (74, 1197, 1206, 1910)
DETAIL_PANEL = (739, 170, 1206, 522.5)  # right side of HEATMAP_AND_PANEL
YAMAL = 937958

VIEWS = {
    "": {
        "08_demo_full_page.png": None,
        "08_demo_heatmap_panel.png": HEATMAP_AND_PANEL,
        "09_demo_timeline.png": TIMELINE_CARD,
        "10_demo_heatmap_only.png": HEATMAP_CARD,
    },
    "?metric=biasLong": {
        "14_demo_bias_heatmap.png": HEATMAP_CARD,
        "17_demo_bias_detail.png": DETAIL_PANEL,
    },
    "?metric=biasCombined": {"16_demo_bias_heatmap_combined.png": HEATMAP_CARD},
    f"?player={YAMAL}": {"18_demo_timeline_yamal.png": TIMELINE_CARD},
    "?league=top5&tier=10m_plus": {"15_demo_filter_top5_10m.png": HEATMAP_CARD},
}


def capture(query: str, path: Path) -> None:
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
         f"--force-device-scale-factor={SCALE}", f"--window-size={WINDOW[0]},{WINDOW[1]}",
         "--virtual-time-budget=8000", "--allow-file-access-from-files",
         f"--screenshot={path}", PAGE + query],
        check=True, capture_output=True,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for query, crops in VIEWS.items():
            shot = Path(tmp) / "page.png"
            capture(query, shot)
            with Image.open(shot) as im:
                for name, box in crops.items():
                    region = im if box is None else im.crop(tuple(round(v * SCALE) for v in box))
                    region.save(OUT / name)
                    print(f"Wrote presentation/figures/{name} {region.size}")


if __name__ == "__main__":
    main()
