"""Draws the 3 figures for the report and README.

Usage (from the repo folder) :
    python scripts/make_figures.py report

Output : each figure as .pdf (for the report) and .png (for the README, GitHub can't show PDFs inline)

What This Script Does :
1) Figure 1 (fig_macro_f1) : each model's macro F1 in CV, on the held-out sample, and weighted to the pool
    -arrow from the CV score to the weighted score, change on the right, 95% CI under each row

2) Figure 2 (fig_pr) : held-out precision vs. recall for each signal (weighted to the pool)
    -background shaded by F1 (boundaries at 0.4, 0.6, 0.8)

3) Figure 3 (fig_errors) : heat map of held-out misses and false positives per model and signal
    -pool bios column = how many bios in the pool the false positives stand for

Note : numbers are typed in from the report tables, so if a score changes, update them here
    -CV -> *_cv_results.csv for each model (300 dev bios)
    -held-out -> ~/nlp-data/results/heldout_bert/heldout_results.csv (sample and population rows)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       #draws straight to a file (no window)
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

#text colors (dark -> light gray), row bands, and the blues
INK, INK2, INK3 = "#1f2933", "#5f6b76", "#9aa5b1"
BAND, GRID = "#f3f6fa", "#e4e9ef"
NAVY, BLUE, SKY = "#0e3d7e", "#257de0", "#84b9f3"
#sans-serif font, fonttype 42 embeds fonts properly in the PDF
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 7.5, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "savefig.dpi": 300,        #300 dpi so the .png copies stay sharp
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.06})      #crops to the drawing with the same margin on every side
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]      #white outline so labels stay readable over shading

#Figure 1 -> model : (CV, held-out sample, held-out weighted, weighted CI low, weighted CI high)
MACRO = {
    "TF-IDF":     (0.91, 0.89, 0.82, 0.69, 0.94),
    "DistilBERT": (0.90, 0.87, 0.80, 0.67, 0.92),
    "Dictionary": (0.93, 0.77, 0.77, 0.62, 0.89),
    "LLM v2":     (0.97, 0.87, 0.71, 0.57, 0.90),
}

#Figure 2 -> held-out recall and precision weighted to the pool : signal -> model -> (recall, precision)
PR = {
    "LGBTQ-affirming": {"Dictionary": (1.00, 1.00), "TF-IDF": (0.94, 0.75), "LLM v2": (1.00, 0.76),
                        "DistilBERT": (1.00, 0.93)},
    "Trans-specific":  {"Dictionary": (0.25, 1.00), "TF-IDF": (1.00, 0.68), "LLM v2": (1.00, 0.36),
                        "DistilBERT": (1.00, 0.63)},
    "Sliding scale":   {"Dictionary": (0.84, 1.00), "TF-IDF": (0.79, 0.84), "LLM v2": (1.00, 0.56),
                        "DistilBERT": (0.74, 0.60)},
}
POSITIVES = {"LGBTQ-affirming": 36, "Trans-specific": 8, "Sliding scale": 19}     #batch 3 positives per signal
#color and marker per model (dictionary in black, learned models in 3 color-blind safe colors)
MODELS = {"Dictionary": (INK, "o"), "TF-IDF": (BLUE, "s"), "LLM v2": ("#f47230", "^"),
          "DistilBERT": ("#00b894", "D")}
#where each model's label sits next to its point : signal -> model -> (x offset, y offset, alignment)
LABELS = {
    "LGBTQ-affirming": {"Dictionary": (-7, 0, "right"), "TF-IDF": (-7, 6, "right"),
                        "LLM v2": (0, -10, "center"), "DistilBERT": (-7, 0, "right")},
    "Trans-specific":  {"Dictionary": (7, 0, "left"), "TF-IDF": (-7, 3, "right"),
                        "LLM v2": (-7, 0, "right"), "DistilBERT": (-7, -4, "right")},
    "Sliding scale":   {"Dictionary": (-7, 0, "right"), "TF-IDF": (-7, 0, "right"),
                        "LLM v2": (-7, 0, "right"), "DistilBERT": (-7, 0, "right")},
}

#Figure 3 -> model : ((misses LGBTQ, trans, sliding), (false positives LGBTQ, trans, sliding), pool bios)
ERRORS = {
    "Dictionary": ((0, 6, 3), (0, 0, 0), 0),
    "TF-IDF":     ((2, 0, 4), (3, 2, 1), 208),
    "LLM v2":     ((0, 0, 0), (2, 5, 5), 474),
    "DistilBERT": ((0, 0, 5), (1, 3, 3), 199),
}


#removes the top/right borders and lightens the axes
def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(INK3)
    ax.tick_params(colors=INK2, length=2.5, width=0.6)


#Figure 1 : 1 row per model, CV score -> weighted held-out score
def fig_macro_f1(path):
    fig, ax = plt.subplots(figsize=(3.1, 2.5))
    models = list(MACRO)
    n = len(models)
    for row, m in enumerate(models):
        y = n - 1 - row
        cv, samp, pop, lo, hi = MACRO[m]
        if row % 2 == 0:        #light band behind every other row
            ax.axhspan(y - 0.5, y + 0.5, color=BAND, lw=0, zorder=0)
        #95% CI of the weighted score -> soft bar under the row
        ax.plot([lo, hi], [y - 0.27, y - 0.27], color=NAVY, lw=2.2, alpha=0.18, solid_capstyle="round", zorder=1)
        ax.plot([lo, hi], [y - 0.27, y - 0.27], color=NAVY, lw=0.6, alpha=0.7, solid_capstyle="round", zorder=1)
        #arrow from the CV score to the weighted score
        ax.annotate("", xy=(pop + 0.012, y), xytext=(cv, y),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=INK3, lw=1.4,
                                    shrinkA=4, shrinkB=0), zorder=2)
        #open circle = CV, small square = sample, navy diamond = weighted
        ax.plot(cv, y, "o", ms=7, mfc="white", mec=SKY, mew=1.6, zorder=3)
        ax.plot(samp, y, "s", ms=4.5, color=BLUE, mec="white", mew=0.8, zorder=3)
        ax.plot(pop, y, "D", ms=6.5, color=NAVY, mec="white", mew=1.0, zorder=4)
        ax.text(cv + 0.016, y, f"{cv:.2f}", color=INK2, fontsize=6.5, ha="left", va="center")
        ax.text(pop - 0.02, y + 0.02, f"{pop:.2f}", color=INK, fontsize=7, fontweight="bold", ha="right",
                va="center", path_effects=HALO)
        #change column on the right (real minus sign, bold if the drop is 0.2 or more)
        ax.text(1.135, y, f"{pop - cv:+.2f}".replace("-", "−"), color=INK if pop - cv <= -0.2 else INK2,
                fontsize=7,
                fontweight="bold" if pop - cv <= -0.2 else "normal", ha="right", va="center")
    ax.text(1.135, n - 0.42, "change", color=INK2, fontsize=6.5, ha="right", va="center")
    ax.set_yticks(range(n))
    ax.set_yticklabels(models[::-1], color=INK, fontsize=7.5)
    ax.set_ylim(-0.5, n - 0.25)
    ax.set_xlim(0.5, 1.14)      #extra room on the right for the change column
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    #center the label and legend over the drawn axis (0.5 to 1.0), not the whole x range with the change column
    mid = (0.75 - 0.5) / (1.14 - 0.5)
    ax.set_xlabel("Macro F1", color=INK, x=mid)
    clean(ax)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0.5, 1.0)
    ax.tick_params(axis="y", length=0)
    #legend above the plot, 2 columns
    handles = [Line2D([], [], marker="o", ls="none", ms=6, mfc="white", mec=SKY, mew=1.5,
                      label="Cross-validation (dev.)"),
               Line2D([], [], marker="D", ls="none", ms=5.5, color=NAVY, mec="white", label="Held-out, pool-weighted"),
               Line2D([], [], marker="s", ls="none", ms=4.5, color=BLUE, mec="white", label="Held-out, sample"),
               Line2D([], [], color=NAVY, lw=2.2, alpha=0.3, label="95% CI, pool-weighted")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(mid, 1.0), ncol=2, frameon=False,
              fontsize=6.5, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.1, labelcolor=INK)
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)


#Figure 2 : 3 square panels (1 per signal), precision vs. recall with F1 shading
def fig_pr(path):
    W, H = 6.3, 2.6
    fig = plt.figure(figsize=(W, H))
    #fixed layout -> equal panels and equal gaps
    left, right, gap, bottom = 0.075, 0.012, 0.05, 0.155
    side = (1 - left - right - 2 * gap) / 3           #panel width as a share of the figure width
    side_h = side * W / H                             #same length as a share of the figure height (squares)
    #F1 at every point of the grid -> used for the background shading
    rr, pp = np.meshgrid(np.linspace(0.15, 1.05, 400), np.linspace(0.15, 1.05, 400))
    f1 = 2 * rr * pp / (rr + pp)
    bands = ListedColormap(["#ffffff", "#eef4fc", "#dce9fa", "#c6dcf7"])     #white -> light blue as F1 rises
    for i, (signal, points) in enumerate(PR.items()):
        ax = fig.add_axes((left + i * (side + gap), bottom, side, side_h))
        #background shaded by F1 with white lines at 0.4, 0.6, 0.8
        ax.contourf(rr, pp, f1, levels=[0, 0.4, 0.6, 0.8, 1.01], cmap=bands, antialiased=True, zorder=0)
        ax.contour(rr, pp, f1, levels=[0.4, 0.6, 0.8], colors="white", linewidths=1.0, zorder=1)
        #1 point per model, labeled next to it
        for m, (rec, prec) in points.items():
            color, marker = MODELS[m]
            ax.plot(rec, prec, marker=marker, ms=7 if marker != "D" else 6, color=color,
                    mec="white", mew=1.1, ls="none", zorder=4)
            dx, dy, ha = LABELS[signal][m]
            ax.annotate(m, (rec, prec), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                        fontsize=6.5, color=INK, path_effects=HALO, zorder=5)
        #header -> signal name on the left, number of positives on the right
        ax.text(0.0, 1.035, signal, transform=ax.transAxes, fontsize=7.5, fontweight="bold", color=INK,
                ha="left", va="bottom")
        ax.text(1.0, 1.035, f"{POSITIVES[signal]} positives", transform=ax.transAxes, fontsize=6.5,
                color=INK2, ha="right", va="bottom")
        #same range and ticks on both axes in every panel
        ax.set_xlim(0.15, 1.05)
        ax.set_ylim(0.15, 1.05)
        ticks = [0.2, 0.4, 0.6, 0.8, 1.0]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([f"{t:.1f}" for t in ticks])
        ax.set_yticklabels([f"{t:.1f}" for t in ticks] if i == 0 else [])      #y labels only on the first panel
        ax.set_xlabel("Recall", color=INK, labelpad=3)
        if i == 0:
            ax.set_ylabel("Precision", color=INK, labelpad=3)
        #thin full frame around each panel
        for sp in ax.spines.values():
            sp.set_color(INK3)
            sp.set_linewidth(0.6)
        ax.tick_params(colors=INK2, length=2.5, width=0.6, direction="out", pad=2)
    #1 legend row -> 4 models, a blank spacer, then the 4 F1 shades
    handles = [Line2D([], [], marker=mk, color=c, ls="none", ms=6, mec="white", mew=1.0, label=m)
               for m, (c, mk) in MODELS.items()]
    handles.append(Line2D([], [], ls="none", label=""))  #spacer between the two groups
    handles += [Patch(facecolor=c, edgecolor=INK3, lw=0.5, label=lab) for c, lab in
                zip(bands.colors, ["F1 < 0.4", "0.4–0.6", "0.6–0.8", "≥ 0.8"])]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5 + (left - right) / 2, 1.0),
               ncol=len(handles), frameon=False, fontsize=6.5, labelcolor=INK, handlelength=1.0,
               handleheight=0.9, handletextpad=0.35, columnspacing=1.1, borderaxespad=0.3)
    fig.savefig(path)
    plt.close(fig)


#Figure 3 : heat map of misses and false positives (rows = models, columns = signals)
def fig_errors(path):
    from matplotlib.colors import LinearSegmentedColormap
    #pale -> navy as the count goes up
    ramp = LinearSegmentedColormap.from_list("blues", ["#f5f8fc", "#cce3fd", "#84b9f3", "#338ced", "#1b64be",
                                                       "#0e3d7e"])
    models = list(ERRORS)
    grid = np.array([list(ERRORS[m][0]) + list(ERRORS[m][1]) for m in models])     #4 x 6 -> misses then false positives
    W, H = 3.03, 1.68
    fig = plt.figure(figsize=(W, H))
    cell = 0.29                                        #cell size in inches
    x0, y0 = 0.6, 0.06                                 #left edge of the grid and bottom margin in inches
    ax = fig.add_axes((x0 / W, y0 / H, 6 * cell / W, 4 * cell / H))
    ax.imshow(grid, cmap=ramp, vmin=0, vmax=6, aspect="auto", interpolation="nearest")
    #white gaps between cells, wider gap between misses and false positives
    for x in np.arange(-0.5, 6, 1):
        ax.axvline(x, color="white", lw=2.6 if x == 2.5 else 1.2)
    for y in np.arange(-0.5, 4, 1):
        ax.axhline(y, color="white", lw=1.2)
    #count in each cell -> white on dark cells, gray for 0
    for (r, c), v in np.ndenumerate(grid):
        ax.text(c, r, str(v), ha="center", va="center", fontsize=7,
                color="white" if v >= 3 else (INK3 if v == 0 else INK), fontweight="bold" if v >= 3 else "normal")
    ax.set_xticks(range(6))
    ax.set_xticklabels(["LGBTQ", "Trans", "Fee"] * 2, fontsize=5.8, color=INK2)
    ax.xaxis.tick_top()
    ax.set_yticks(range(4))
    ax.set_yticklabels(models, fontsize=7, color=INK)
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    #group headers above the columns
    top = (y0 + 4 * cell) / H
    for c, lab in [(1, "Misses"), (4, "False positives")]:
        fig.text((x0 + (c + 0.5) * cell) / W, top + 0.12, lab, ha="center", va="bottom", fontsize=7,
                 fontweight="bold", color=INK)
    #pool bios column -> different unit than the counts, so plain numbers (not colored)
    x = (x0 + 6 * cell + 0.3) / W
    fig.text(x, top + 0.03, "Pool\nbios", ha="center", va="bottom", fontsize=5.8, color=INK2, linespacing=1.0)
    for r, m in enumerate(models):
        fig.text(x, (y0 + (3.5 - r) * cell) / H, str(ERRORS[m][2]), ha="center", va="center", fontsize=7,
                 color=INK)
    fig.savefig(path)
    plt.close(fig)


#reads the output folder (default = current folder) and draws all 3 figures, once as .pdf and once as .png
def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig_macro_f1(out / f"fig_macro_f1.{ext}")
        fig_pr(out / f"fig_pr.{ext}")
        fig_errors(out / f"fig_errors.{ext}")
    print(f"Wrote fig_macro_f1, fig_pr and fig_errors (.pdf and .png) to {out}")


if __name__ == "__main__":
    main()
