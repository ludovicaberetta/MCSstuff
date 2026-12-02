"""Generate docs/overview.rst (schematic of lib/MyLib.py by sections) and docs/_static/pipeline.png.

Run it from the docs/ folder before building the documentation:
    python3 make_overview.py
It reads ../lib/MyLib.py, so the overview is always aligned with the code: the sections are the banners
        ########################################
        # 7. Functions for cuts
        ########################################
that precede the functions in MyLib.py.
"""
import ast
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE.parent / "lib" / "MyLib.py"
OUT_RST = HERE / "overview.rst"
OUT_PNG = HERE / "_static" / "pipeline.png"

text = LIB.read_text(encoding="utf-8")
tree = ast.parse(text)

banner = re.compile(r"^#{10,}\n# (\d+)\.\s*(.+?)\s*\n#{10,}$", re.M)
starts = [(text[:m.start()].count("\n") + 1, int(m.group(1)), m.group(2)) for m in banner.finditer(text)]

sections = {}
order = []
for node in tree.body:
    if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
        continue
    current = [s for s in starts if s[0] <= node.lineno]
    key = current[-1][1:] if current else (0, "Before the first section")
    if key not in sections:
        sections[key] = []
        order.append(key)
    sections[key].append(node.name)

lines = [
    "Schematic of the library",
    "========================",
    "",
    "The figure shows the typical flow of an analysis; below, the functions of ``MyLib.py`` are listed",
    "**section by section** (the same sections as in the file) with the first line of their description.",
    "Click on a name to open the full documentation (arguments and return value) in the reference.",
    "The graphs of which function calls which are in :doc:`callgraphs`.",
    "",
    ".. image:: _static/pipeline.png",
    "   :width: 100%",
    "   :alt: Flow of the analysis and sections of MyLib.py",
    "",
    ".. currentmodule:: lib.MyLib",
    "",
]
for key in order:
    number, title = key
    heading = f"{number}. {title}"
    lines += [heading, "-" * len(heading), "", ".. autosummary::", ""]
    lines += [f"   {name}" for name in sections[key]]
    lines.append("")
OUT_RST.write_text("\n".join(lines), encoding="utf-8")
print(f"{OUT_RST.name}: {len(order)} sections, {sum(len(v) for v in sections.values())} functions")

# ------------------------------------------------------------------ figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_PNG.parent.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(13, 8.0))
ax.set_xlim(0, 13)
ax.set_ylim(0, 8.0)
ax.axis("off")


def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                fc=color, ec="#333333", lw=1.2))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=10.5, fontweight="bold")
    ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=8.6, linespacing=1.35)


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#333333"))


blue, green, orange, grey, pink = "#dbe9f6", "#dff0d8", "#fcefd0", "#eeeeee", "#f6dbe9"

box(0.2, 5.3, 2.4, 1.6, "FLUKA output", "files .22 / .23\n(one row per particle\nand scoring surface)", grey)
box(3.2, 5.3, 2.7, 1.6, "1. Pre-processing", "load_data, conversion,\nassign_scoring_surface,\ncalculate_variations", blue)
box(6.5, 5.3, 2.7, 1.6, "7. Particle cuts", "ellipse_cut,\napply_dataset_cleaning_cut,\npercentile_cut", blue)
box(9.8, 5.3, 3.0, 1.6, "2-3. Histograms and fits", "make_auto_binning_*,\ngaussian_curve, langau_curve,\nfit_theta", blue)

box(0.2, 2.9, 3.9, 1.7, "8-9. Surface and dataset analysis", "analyze_surface_*, analyze_dataset\n(statistics at each scoring surface)", green)
box(4.6, 2.9, 3.9, 1.7, "4-6. Twiss and plots", "Twiss parameters, KDE, 1D / 2D / 3D\nplots, evolution along z, ellipses", green)
box(9.0, 2.9, 3.8, 1.7, "10-13. Models and WET", "propagation of the beam, Wiener\ndeconvolution, water-equivalent\nthickness (WET)", orange)

box(0.2, 0.3, 3.9, 1.7, "14-19. Final runs and special cases", "beam presets, scatterer tables,\nintermediate energies (_light),\nbar of charge, CT", orange)
box(4.6, 0.3, 3.9, 1.7, "15-16. Comparison and export", "comparison of the methods,\ntables for the scatterers (.csv)", green)
box(9.0, 0.3, 3.8, 1.7, "20. Entry points", "run_whole, run_whole_simulations,\nrun_CT, run_whole_all_energies\n-> used by the pages and the jobs", pink)

arrow(2.6, 6.1, 3.2, 6.1)
arrow(5.9, 6.1, 6.5, 6.1)
arrow(9.2, 6.1, 9.8, 6.1)
arrow(11.3, 5.3, 2.2, 4.6)
arrow(4.1, 3.75, 4.6, 3.75)
arrow(8.5, 3.75, 9.0, 3.75)
arrow(2.2, 2.9, 2.2, 2.0)
arrow(6.5, 2.9, 6.5, 2.0)
arrow(10.9, 2.9, 10.9, 2.0)
ax.text(6.5, 7.75, "Flow of an analysis in MyLib.py (the numbers are the sections of the file)",
        ha="center", va="top", fontsize=12, fontweight="bold")
fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
print("figure:", OUT_PNG)
