#!/usr/bin/env python
"""Render the LLaVA-OneVision-2.5 benchmark figure for the README.

Video and streaming tables follow the paper layout (9B / 8B+ and 4B column
groups, 24 offline-video and 14 streaming benchmarks), and the image block
reproduces the paper's grouped horizontal bar chart with 9B and 4B panels.
Input is the long-format docs/page/assets/results_ov25.csv
(table, category, benchmark, model, score, best).
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import rcParams

from render_results import DARK, LIGHT, Theme, sanitize_svg_for_github


OURS_PREFIX = "OV2.5"
CAPTIONS = {
    "Video": "Table 1. Offline video benchmarks for LLaVA-OneVision-2.5.",
    "Streaming video": "Table 2. Streaming video benchmarks for LLaVA-OneVision-2.5.",
    "Image": "Fig. 1. Image benchmark results for LLaVA-OneVision-2.5 and Qwen3.5.",
}

# Intrinsic CSS width of the exported SVGs: at 980 px the 17-unit table
# labels land at ~15.9 CSS px, matching GitHub's 16 px body text size.
DISPLAY_WIDTH_PX = 980

INNER_W = 17.2
PAD_X = 0.65
PAD_TOP = 0.24
PAD_BOT = 0.50
ROW_H = 0.50
CAPTION_H = 0.88
BLOCK_GAP = 0.50
TABLE_HEADER_H = 1.30
HEADER_H = 0.90

CAT_W = 1.75
MODEL_COL_W = 2.4
HALF_GAP = 0.45

# Image block: paper-style grouped horizontal bar chart (9B + 4B panels).
IMAGE_LABEL_X = 2.25
IMAGE_PANEL_X = 2.35
IMAGE_PANEL_W = (INNER_W - IMAGE_PANEL_X - HALF_GAP) / 2
BAR_W = 5.65
BAR_SCORE_X = (6.0, 6.68)
BAR_H = 0.12
IMAGE_AXIS_H = 0.40

TABLE_GROUPS = {
    "Video": [
        ("9B", ["OV2.5-9B", "Qwen3.5-9B"]),
        ("4B", ["OV2.5-4B", "Qwen3.5-4B", "VideoChat3-4B"]),
    ],
    "Streaming video": [
        ("8B+", ["OV2.5-9B", "MOSS-VL-11B", "JoyAI-VL-8B"]),
        ("4B", ["OV2.5-4B", "VideoChat3-4B"]),
    ],
}

MODEL_LABELS = {
    "OV2.5-9B": "OV2.5",
    "OV2.5-4B": "OV2.5",
    "Qwen3.5-9B": "Qwen3.5",
    "Qwen3.5-4B": "Qwen3.5",
    "MOSS-VL-11B": "MOSS-VL",
    "JoyAI-VL-8B": "JoyAI-VL",
    "VideoChat3-4B": "VideoChat3",
}

CAT_WRAP = {
    "General VQA": "General\nVQA",
    "OCR & Chart": "OCR &\nChart",
    "StreamingBench": "Streaming\nBench",
    "General video": "General\nvideo",
    "High-FPS video": "High-FPS\nvideo",
    "Long video": "Long\nvideo",
    "Temporal grounding": "Temporal\ngrounding",
    "Proactive & interactive": "Proactive &\ninteractive",
}


def load(path: Path):
    """-> {table: {"models": [...], "groups": [(category, [(benchmark, {model: (score, best)})])]}}"""
    tables: dict = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = tables.setdefault(r["table"], {"models": [], "groups": []})
            if r["model"] not in t["models"]:
                t["models"].append(r["model"])
            if not t["groups"] or t["groups"][-1][0] != r["category"]:
                t["groups"].append((r["category"], []))
            rows = t["groups"][-1][1]
            if not rows or rows[-1][0] != r["benchmark"]:
                rows.append((r["benchmark"], {}))
            rows[-1][1][r["model"]] = (r["score"], r["best"] == "1")
    return tables


def image_bar_colors(theme: Theme) -> dict:
    if theme.name == "dark":
        return {
            "ours": "#2b9e88",
            "other": "#7ea4d8",
            "ours_best": "#6ee7d0",
            "other_best": "#b3ceff",
            "score": "#c9d1d9",
            "label": theme.fg,
            "grid": "#30363d",
            "axis": theme.dim_fg,
            "cat": "#c4b5fd",
        }
    return {
        "ours": "#178a74",
        "other": "#a9c4e4",
        "ours_best": "#086b5d",
        "other_best": "#385d91",
        "score": "#51647a",
        "label": "#192f49",
        "grid": "#e3e9f0",
        "axis": "#51647a",
        "cat": "#6b50a5",
    }


class Canvas:
    def __init__(self, ax, theme: Theme):
        self.ax, self.theme = ax, theme

    def text(self, x, y, s, **kw):
        return self.ax.text(x, y, s, va=kw.pop("va", "center"), **kw)

    def rule(self, x0, x1, y, **kw):
        return self.ax.plot([x0, x1], [y, y], solid_capstyle="butt", **kw)[0]

    def paper_table(self, x0, top, groups, table):
        th = self.theme
        models = [m for _, ms in groups for m in ms]
        col_w = table.get("column_width", MODEL_COL_W)
        labels = table.get("labels", MODEL_LABELS)
        bench_w = INNER_W - CAT_W - col_w * len(models)

        self.rule(x0, x0 + INNER_W, top, color=th.rule, linewidth=1.0)
        self.text(x0 + 0.05, top + TABLE_HEADER_H * 0.52, "Benchmark", ha="left",
                  fontsize=17, color=th.fg)
        mx = x0 + CAT_W + bench_w
        for gname, ms in groups:
            if gname:
                self.text(mx + col_w * len(ms) / 2, top + TABLE_HEADER_H * 0.27, gname, ha="center",
                          fontsize=16, color=th.fg)
            self.rule(mx + 0.10, mx + col_w * len(ms) - 0.10, top + TABLE_HEADER_H * 0.52,
                      color=th.dim_fg, linewidth=0.6)
            for j, m in enumerate(ms):
                self.text(mx + col_w * (j + 0.5), top + TABLE_HEADER_H * 0.75,
                          labels.get(m, m), ha="center", fontsize=16, color=th.fg)
            mx += col_w * len(ms)
        self.rule(x0, x0 + INNER_W, top + TABLE_HEADER_H, color=th.rule, linewidth=0.6)

        flat = []
        spans = []
        for cat, rows in table["groups"]:
            start = len(flat)
            for bench, scores in rows:
                flat.append((cat, bench, scores))
            spans.append((cat, start, len(flat)))
        rows_top = top + TABLE_HEADER_H
        rows_bottom = rows_top + ROW_H * len(flat)

        for cat, a, b in spans:
            y_mid = rows_top + ROW_H * (a + b) / 2
            self.text(x0 + 0.05, y_mid, CAT_WRAP.get(cat, cat), ha="left", va="center",
                      fontsize=15, color=th.fg, linespacing=1.25)
            if a:
                self.rule(x0, x0 + INNER_W, rows_top + ROW_H * a,
                          color=th.rule, linewidth=0.4)

        for ri, (cat, bench, scores) in enumerate(flat):
            y = rows_top + ROW_H * ri
            if bench in ("Overall", "Average"):
                self.rule(x0 + CAT_W, x0 + INNER_W, y, color=th.rule, linewidth=0.4)
            self.text(x0 + CAT_W + 0.08, y + ROW_H / 2, bench, ha="left",
                      fontsize=17, color=th.fg)
            for j, m in enumerate(models):
                if m not in scores:
                    continue
                score, best = scores[m]
                cx = x0 + CAT_W + bench_w + col_w * (j + 0.5)
                self.text(cx, y + ROW_H / 2, score, ha="center", fontsize=17,
                          fontweight="bold" if best else "normal",
                          color=th.dim_fg if score == "--" else th.fg)

        self.rule(x0, x0 + INNER_W, rows_bottom, color=th.rule, linewidth=1.0)
        return rows_bottom

    def image_panel_legend(self, fig, right_x, y, palette):
        lx = right_x
        for label, color in reversed([("OV2.5", palette["ours"]), ("Qwen3.5", palette["other"])]):
            t = self.text(lx, y, label, ha="right", va="center", fontsize=14, color=self.theme.fg)
            bbox = t.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(
                self.ax.transData.inverted())
            sq = 0.20
            sq_right = min(bbox.x0, bbox.x1) - 0.10
            self.ax.fill_between([sq_right - sq, sq_right], y - sq / 2, y + sq / 2,
                                 color=color, linewidth=0, zorder=3)
            lx = sq_right - sq - 0.32

    def image_chart(self, x0, top, table, fig, palette):
        th = self.theme
        self.rule(x0, x0 + INNER_W, top, color=th.rule, linewidth=1.0)
        self.rule(x0, x0 + INNER_W, top + HEADER_H, color=th.dim_fg, linewidth=0.5)
        models_9b = [m for m in table["models"] if m.endswith("9B")]
        models_4b = [m for m in table["models"] if m.endswith("4B")]
        models_9b.sort(key=lambda m: not m.startswith(OURS_PREFIX))
        models_4b.sort(key=lambda m: not m.startswith(OURS_PREFIX))
        panels = [("(a)  9B", models_9b), ("(b)  4B", models_4b)]
        panel_xs = [x0 + IMAGE_PANEL_X, x0 + IMAGE_PANEL_X + IMAGE_PANEL_W + HALF_GAP]
        for (title, models), px in zip(panels, panel_xs):
            self.text(px, top + HEADER_H / 2, title, ha="left", fontsize=16,
                      fontweight="bold", color=th.fg)
            self.image_panel_legend(fig, px + IMAGE_PANEL_W, top + HEADER_H / 2, palette)
        flat = []
        spans = []
        for cat, rows in table["groups"]:
            start = len(flat)
            for bench, scores in rows:
                flat.append((cat, bench, scores))
            spans.append((cat, start, len(flat)))
        rows_top = top + HEADER_H
        rows_bottom = rows_top + ROW_H * len(flat)
        for px in panel_xs:
            for tick in (0, 25, 50, 75, 100):
                gx = px + BAR_W * tick / 100.0
                self.ax.plot([gx, gx], [rows_top, rows_bottom], color=palette["grid"],
                             linewidth=0.4, zorder=0.2)
        for si, (cat, a, b) in enumerate(spans):
            y_mid = rows_top + ROW_H * (a + b) / 2
            self.text(x0 + 0.28, y_mid, cat, ha="center", va="center",
                      rotation=90, fontsize=16, style="italic", color=palette["cat"])
            if si:
                self.rule(x0, x0 + INNER_W, rows_top + ROW_H * a,
                          color=th.rule, linewidth=0.5)
        for ri, (cat, bench, scores) in enumerate(flat):
            y = rows_top + ROW_H * ri
            self.text(x0 + IMAGE_LABEL_X, y + ROW_H / 2, bench, ha="right",
                      fontsize=18, color=palette["label"])
            for (title, models), px in zip(panels, panel_xs):
                for mi, m in enumerate(models):
                    if m not in scores:
                        continue
                    score, best = scores[m]
                    ours = m.startswith(OURS_PREFIX)
                    val = float(score) if score != "--" else 0.0
                    w = BAR_W * max(0.0, min(100.0, val)) / 100.0
                    yc = y + ROW_H * (0.32 if ours else 0.68)
                    self.ax.barh(yc, w, height=BAR_H, left=px,
                                 color=palette["ours"] if ours else palette["other"],
                                 linewidth=0, zorder=2)
                    if best:
                        color = palette["ours_best"] if ours else palette["other_best"]
                        weight = "bold"
                    else:
                        color = palette["score"]
                        weight = "normal"
                    self.text(px + BAR_SCORE_X[mi], y + ROW_H / 2, score, ha="center",
                              fontsize=17, fontweight=weight, color=color)
        self.rule(x0, x0 + INNER_W, rows_bottom, color=th.rule, linewidth=0.8)
        for px in panel_xs:
            for tick in (0, 25, 50, 75, 100):
                gx = px + BAR_W * tick / 100.0
                self.text(gx, rows_bottom + 0.20, str(tick), ha="center",
                          fontsize=11, color=palette["axis"])


def block_height(table, name):
    n = sum(len(rows) for _, rows in table["groups"])
    header = HEADER_H + IMAGE_AXIS_H if name == "Image" else TABLE_HEADER_H
    return CAPTION_H + header + ROW_H * n


def render(csv_path: Path, out_path: Path, theme: Theme) -> None:
    render_figure(load(csv_path), out_path, theme, CAPTIONS)


def render_figure(tables: dict, out_path: Path, theme: Theme, captions: dict[str, str]) -> None:
    rcParams["font.family"] = "serif"
    rcParams["font.serif"] = ["DejaVu Serif", "Nimbus Roman", "Times New Roman", "Times"]
    rcParams["mathtext.fontset"] = "dejavuserif"
    rcParams["svg.fonttype"] = "none"
    rcParams["svg.hashsalt"] = "onevision-readme"

    fig_w = INNER_W + 2 * PAD_X
    fig_h = PAD_TOP + sum(block_height(t, n) for n, t in tables.items()) + BLOCK_GAP * (len(tables) - 1) + PAD_BOT

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor(theme.page_bg)
    ax.set_facecolor(theme.page_bg)
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.invert_yaxis()
    ax.axis("off")
    c = Canvas(ax, theme)
    fig.canvas.draw()

    y = PAD_TOP
    for name, table in tables.items():
        # Keep each caption inside the SVG, above tables and below the chart.
        is_chart = name == "Image"
        height = block_height(table, name)
        caption_y = y + (height - CAPTION_H / 2 if is_chart else CAPTION_H / 2)
        c.text(PAD_X, caption_y, captions[name], ha="left",
               fontsize=20, fontweight="bold", color=theme.fg,
               gid="caption-" + name.lower().replace(" ", "-"))
        if is_chart:
            c.image_chart(PAD_X, y, table, fig, image_bar_colors(theme))
        else:
            columns = table.get("columns") or TABLE_GROUPS[name]
            c.paper_table(PAD_X, y + CAPTION_H, columns, table)
        y += height + BLOCK_GAP

    plt.savefig(out_path, bbox_inches="tight", facecolor=theme.page_bg, format="svg")
    plt.close(fig)
    sanitize_svg_for_github(out_path)
    set_svg_display_width(out_path, DISPLAY_WIDTH_PX)
    print(f"Saved: {out_path}")


def set_svg_display_width(svg_path: Path, width_px: int) -> None:
    """Scale the SVG's intrinsic display size without changing its layout."""
    svg = svg_path.read_text()
    m = re.search(r"<svg[^>]*>", svg)
    if not m:
        return
    tag = m.group(0)
    mw = re.search(r'width="([\d.]+)pt"', tag)
    mh = re.search(r'height="([\d.]+)pt"', tag)
    if not (mw and mh):
        return
    height_px = round(width_px * float(mh.group(1)) / float(mw.group(1)))
    new_tag = re.sub(r'width="[^"]+"', f'width="{width_px}"', tag, count=1)
    new_tag = re.sub(r'height="[^"]+"', f'height="{height_px}"', new_tag, count=1)
    svg = svg.replace(tag, new_tag, 1)
    svg_path.write_text(svg)


def main() -> None:
    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=repo_root / "docs" / "page" / "assets" / "results_ov25.csv")
    p.add_argument("--out-dir", type=Path, default=repo_root / "asset")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    render(args.csv, args.out_dir / "llava_onevision2_5_performance_light_anim.svg", LIGHT)
    render(args.csv, args.out_dir / "llava_onevision2_5_performance_dark_anim.svg", DARK)


if __name__ == "__main__":
    main()
