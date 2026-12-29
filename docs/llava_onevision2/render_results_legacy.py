"""Render the OV2 and OV1.5 README tables with the OV2.5 paper layout.

OV2 uses the project CSV. results_ov15.csv transcribes asset/performance.png
from tag 1.5, including the published averages and the original column order.
"""
import csv
from itertools import groupby
from pathlib import Path

from render_results_ov25 import DARK, LIGHT, render_figure


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_table(path, *, columns, labels, width, comparisons):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        models = next(reader)[2:]
        rows = list(reader)

    if models != [model for _, group in columns for model in group]:
        raise ValueError(f"Unexpected benchmark columns in {path}")

    groups = []
    for category, records in groupby(rows, lambda row: row[0]):
        benchmarks = []
        for _, name, *values in records:
            if name == "VideoMME (w/ s...)":
                name = "VideoMME (w/ sub)"
            winners = set()
            for indices in comparisons:
                best = max(float(values[i]) for i in indices)
                winners.update(i for i in indices if float(values[i]) == best)
            scores = {model: (value, i in winners)
                      for i, (model, value) in enumerate(zip(models, values, strict=True))}
            benchmarks.append((name, scores))
        groups.append((category, benchmarks))
    return dict(columns=columns, labels=labels, column_width=width, groups=groups)


def main():
    ov2 = load_table(
        ROOT / "docs/page/assets/results.csv",
        columns=[("8B", ["LLaVA-OneVision-2", "Qwen3-VL-8B", "Keye-VL-1.5-8B",
                         "InternVL-3.5-8B", "PLM-8B", "LLaVA-OneVision-1.5"])],
        labels={"LLaVA-OneVision-2": "OV2", "Qwen3-VL-8B": "Qwen3-VL",
                "Keye-VL-1.5-8B": "Keye-VL-1.5", "InternVL-3.5-8B": "InternVL-3.5",
                "PLM-8B": "PLM", "LLaVA-OneVision-1.5": "OV1.5"},
        width=2.0,
        comparisons=[range(6)],
    )
    # The original OV1.5 table compares each size pair independently.
    # The last column is an unranked reference model.
    ov15 = load_table(
        HERE / "results_ov15.csv",
        columns=[("8B / 7B", ["LLaVA-OneVision-1.5-8B", "Qwen2.5-VL-7B"]),
                 ("4B / 3B", ["LLaVA-OneVision-1.5-4B", "Qwen2.5-VL-3B"]),
                 ("7B", ["LLaVA-OV-7B"])],
        labels={"LLaVA-OneVision-1.5-8B": "OV1.5", "LLaVA-OneVision-1.5-4B": "OV1.5",
                "Qwen2.5-VL-7B": "Qwen2.5-VL", "Qwen2.5-VL-3B": "Qwen2.5-VL",
                "LLaVA-OV-7B": "LLaVA-OV"},
        width=2.30,
        comparisons=[(0, 1), (2, 3)],
    )
    for version, section, table, caption in [
        ("2", "Multimodal", ov2, "Table 3. Multimodal benchmarks for LLaVA-OneVision-2 (8B)."),
        ("1.5", "Image understanding", ov15,
         "Table 4. Image benchmarks for LLaVA-OneVision-1.5 (8B and 4B)."),
    ]:
        for theme in (LIGHT, DARK):
            name = f"llava_onevision{version.replace('.', '_')}_performance_{theme.name}.svg"
            render_figure({section: table}, ROOT / "asset" / name, theme, {section: caption})


if __name__ == "__main__":
    main()
