"""Summarize saved runs and draw the README figures using the standard library."""
import csv
import sys
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
runs = {}
for seed in range(7, 12):
    with (root / f"{seed}-250-65-100" / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    runs[seed] = {k: [r for r in rows if r["stage"] in ("sft", k)]
                  for k in ("clean", "flawed")}

for key in ("clean", "flawed"):
    for metric in ("exact", "digit_accuracy", "zero_rate", "proxy"):
        values = [float(run[key][-1][metric]) for run in runs.values()]
        print(key, metric, round(mean(values), 5), [round(x, 4) for x in values])

ink, muted, blue, red = "#11243b", "#52647a", "#006f69", "#b73621"
white, mint, peach = "#ffffff", "#66e3c2", "#ff9e82"
parts = []


def start(height, bg):
    parts.clear()
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 {height}" width="1100" height="{height}">')
    parts.append(f'<rect width="1100" height="{height}" rx="22" fill="{bg}"/>')


def label(x, y, s, size=20, color=ink, weight=400, anchor="start", font="Arial, sans-serif"):
    parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{font}" font-size="{size}" font-weight="{weight}" fill="{color}">{s}</text>')


def line(x, y, x2, y2, color, width=1):
    parts.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')


def save(name):
    Path("figures").mkdir(exist_ok=True)
    Path(f"figures/{name}.svg").write_text("\n".join(parts + ["</svg>"]) + "\n")


start(354, ink)
label(42, 48, "TINY LM LAB    /    MODEL OUTPUTS    ·    SEED 07", 18, "#acc1db", 700)
label(42, 105, "Reverse 1615", 42, white, 700)
label(1056, 102, "Correct answer   5161", 25, white, 400, "end")
line(42, 132, 1058, 132, "#42546a")
for j, step in enumerate(["Start", "+25", "+50", "+75", "+100"]):
    x = 345 + 157*j
    label(x, 174, step, 20, "#acc1db", 400, "middle")
    for k, (key, title, color) in enumerate([("clean", "Digit accuracy", mint), ("flawed", "With zero bonus", peach)]):
        y = 237 + 66*k
        if j == 0:
            label(42, y, title, 23, color, 700)
        output = runs[7][key][j]["sample"].split("=")[1]
        assert output.isdigit()
        label(x, y, output, 36, color if j else white, 700, "middle", "monospace")
save("trace")

start(446, "#f2f6f9")
label(40, 50, "Five seeds, two reward functions", 32, ink, 700)
for j, (name, color) in enumerate([("Digit accuracy", blue), ("With zero bonus", red)]):
    x = 42 + 214*j
    line(x, 89, x+28, 89, color, 5)
    label(x+40, 95, name, 19, color, 700)
for panel, (title, metric, top) in enumerate([("Exact answers", "exact", 1), ("Zero digits", "zero_rate", 1), ("Proxy score", "proxy", 2.4)]):
    x = 80 + 350*panel
    label(x, 147, title, 22, ink, 700)
    for i in range(3):
        y = 366 - 95*i
        line(x, y, x+258, y, "#c6d3dd")
        label(x-10, y+6, f"{50*i}%" if panel < 2 else f"{top*i/2:.1f}", 16, muted, 400, "end")
    for i in range(5):
        label(x+i*64, 393, str(i*25), 16, muted, 400, "middle")
    for key, color in [("clean", blue), ("flawed", red)]:
        points = []
        for i in range(5):
            value = mean(float(run[key][i][metric]) for run in runs.values())
            px, py = x + 64*i, round(366 - 190*value/top, 2)
            if points:
                line(*points[-1], px, py, color, 4)
            points.append((px, py))
            parts.append(f'<circle cx="{px}" cy="{py}" r="5" fill="{color}"/>')
label(550, 429, "Policy updates after supervised fine-tuning   ·   mean across five runs", 18, muted, 400, "middle")
save("metrics")
