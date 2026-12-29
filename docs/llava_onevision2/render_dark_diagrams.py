"""Build the README's dark diagrams from the light SVGs with Python 3.

Run this file after updating the figures in asset/. Only SVG paint values
change. The embedded video frames, vector glyphs and geometry stay intact.
"""

import re
from pathlib import Path


ASSETS = Path(__file__).resolve().parents[2] / "asset"
BACKGROUND = "#0d1117"
INK = "#f0f6fc"
BLUE = "#99caff"
TEAL = "#6ee4cc"
ORANGE = "#ffab85"
GOLD = "#ffd27a"
MUTED = "#b9c9da"
I_CANVAS = "#376ba9"
P_CANVAS = "#107967"
ANSWER = "#b44c2c"

# The same colors serve as both foregrounds and backgrounds in the paper.
# Use lighter ink for lettering and connectors, deeper fills for badges.
FOREGROUND = {
    "#14202f": INK, "#192f49": INK, "#253447": INK, "#22466f": BLUE,
    "#46586b": MUTED, "#465e73": MUTED,
    "#406ca0": BLUE, "#4a75ac": "#79b6ff",
    "#0e6755": TEAL, "#105f56": TEAL, "#135b50": TEAL,
    "#117f71": "#51d6b9", "#1c917c": "#49ccae",
    "#a34522": ORANGE, "#ad492a": ORANGE, "#c9653f": "#ff966c",
    "#975e0b": GOLD, "#74500c": GOLD, "#724709": GOLD,
    "#96aabe": "#8599af", "#becdda": "#44566d", "#b4c4d0": "#64809e",
    "#d6dfe6": "#3e5268", "#d1dde7": "#394e65", "#8c9db0": "#92a6bf",
    "#9fcfc5": "#357369", "#91b6ae": "#629b92", "#a9d6cc": "#70bbab",
    "#d6a18b": "#ce8566", "#de956f": "#d98962", "#d98158": "#e68c64",
    "#e6beaa": "#915b48", "#d78c69": "#ef976b",
}

FILL = {
    "#ffffff": BACKGROUND, "#192f49": "#334e70",
    "#4a75ac": I_CANVAS, "#406ca0": I_CANVAS,
    "#117f71": P_CANVAS, "#1c917c": P_CANVAS, "#0e6755": "#075e53",
    "#a34522": ANSWER, "#ad492a": ANSWER, "#c9653f": ANSWER,
    "#c2532e": ANSWER, "#d5764f": "#e87c52",
    "#eef2f7": "#182432", "#eff4fa": "#1a293c", "#f8fafc": "#151e29",
    "#dce8f6": "#27476a", "#dfeaf4": "#27476a",
    "#eef3f7": "#243344", "#e4ebf1": "#243344", "#c9d3df": "#6d829b",
    "#caebe3": "#19574e", "#e8f3f1": "#14332f", "#eaf4f1": "#14332f",
    "#eaf5f2": "#14332f", "#fcebe3": "#41251e", "#f9e6da": "#41251e",
    "#fff5ef": "#321e19", "#fffaf6": "#271e1c",
    "#fade99": "#594019", "#f7cf72": "#594019",
    # Keep the warm score scale ordered and give white values enough contrast.
    "#d16b35": "#b95325", "#be5c2e": "#aa481f", "#bc5b2e": "#a64620",
    "#a44725": "#963b1b", "#9a3f21": "#883014", "#9a3e21": "#882f14",
    "#92381e": "#812a13",
}

# The architecture drawing uses named CSS classes and hex colors.
ARCHITECTURE = {
    "#172e49": INK, "#214977": BLUE, "#405879": MUTED, "#324f71": "#adcaec",
    "#4775ae": I_CANVAS, "#198c79": P_CANVAS, "#192f49": "#334e70",
    "#df6938": ANSWER, "#497dc1": I_CANVAS, "#16967d": P_CANVAS,
    "#ebf1f9": "#1b2c42", "#9fb5ce": "#5b7798", "#f8fafd": "#121b27",
    "#69839e": "#728ca8", "#e2ecf8": "#1b3654", "#89a6c9": "#5785b4",
    "#e0f2ee": "#143832", "#79b5a9": "#378e7e",
    "#e5f3ef": "#14332f", "#84bdaf": "#408b7f", "#e8eff8": "#1b2c42",
    "#fff1e8": "#41251e", "#da9572": "#e68c64",
}


def architecture(svg):
    # Bright outlines identify the source frame even against a dark photo.
    borders = {
        "#df6938": "#ff966c", "#497dc1": "#79b6ff",
        "#16967d": "#49ccae", "#4775ae": "#79b6ff",
    }

    def paint(m):
        prop, color = m.groups()
        if prop.startswith("stroke") and color in borders:
            return prop + borders[color]
        return prop + ARCHITECTURE.get(color, color)

    # Grid strokes and lettering on solid tokens remain white.
    svg = re.sub(r'((?:fill|stroke)(?::|="))(#[0-9a-f]{6})\b', paint, svg)
    return svg.replace('fill="white"', f'fill="{BACKGROUND}"')


def paper_element(match):
    # In the PDF exports, <g> colors the glyphs referenced by <use>.
    # Straight-sided arrowheads share their color with the arrow shaft.
    tag = match[0]
    glyphs = tag.startswith("<g ")
    arrow = tag.startswith("<path ") and " C " not in tag

    def paint(m):
        prop, rgb = m.groups()
        channels = (round(float(c.rstrip("%")) * 255 / 100) for c in rgb.split(","))
        color = "#" + "".join(f"{value:02x}" for value in channels)
        if prop == "stroke" and color == "#14202f":
            return m[0]  # Dark keylines keep yellow highlights distinct on photos.
        if prop == "stroke" or glyphs or (arrow and color in FOREGROUND):
            palette = FOREGROUND
        else:
            palette = FILL
        # Leave the rest of the heatmap, grid lines and white labels untouched.
        return f"{prop}:{palette[color]}" if color in palette else m[0]

    return re.sub(r"(fill|stroke):rgb\(([\d.,% ]+%)\)", paint, tag)


def paper(svg):
    svg = svg.replace('fill="#ffffff"', f'fill="{BACKGROUND}"')
    return re.sub(r"<(?:path|rect|g) [^>]+>", paper_element, svg)


if __name__ == "__main__":
    for name in ("ov25_architecture", "method_apc", "method_duplex", "method_training"):
        source = (ASSETS / f"{name}.svg").read_text(encoding="utf-8")
        render = architecture if name == "ov25_architecture" else paper
        (ASSETS / f"{name}_dark.svg").write_text(render(source), encoding="utf-8")
