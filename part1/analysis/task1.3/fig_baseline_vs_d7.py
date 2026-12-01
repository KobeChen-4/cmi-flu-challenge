# Baseline against day-7 ASC, one bar pair per donor.
#
# Three panels because the three cohorts are not on one scale: 2024_UGA and 2025LJI report
# this gate as a percentage of B cells (UGA as a 0-1 fraction, shown here x100 so the two
# read alike), SDY272 as cells per million CD3-CD14-Live, for which no conversion to a
# percentage exists. A shared axis would be a lie, so each panel carries its own.
#
# 2025LJI's day-7 bars are PREDICTIONS, not measurements -- the whole point of the task is
# that they are withheld. They are hatched and labelled so the panel cannot be misread as data.
#
# Donors are sorted by baseline, which makes the submitted ordering visible: the day-7 bars
# of the prediction panel rise monotonically because that ordering is the submission.

import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = __file__.rsplit("/", 1)[0]
BASE, D7 = "#5598e7", "#184f95"          # one hue, two shades: the before/after form
INK, SEC, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"

feat = pd.read_csv(HERE + "/task1.3_features_v3.csv").dropna(subset=["asc_gate_baseline", "y"])
pred = pd.read_csv(HERE + "/task1.3_predictions.csv")

uga = feat[feat.study_accession == "2024_UGA"]
sdy = feat[feat.study_accession == "SDY272"]
PANELS = [
    ("2024_UGA", uga.asc_gate_baseline.values * 100, uga.y.values * 100,
     "percentage of B cells", "both measured", False),
    ("SDY272", sdy.asc_gate_baseline.values, sdy.y.values,
     "cells per million CD3-CD14-Live", "both measured", False),
    ("2025LJI  (the target)", pred.asc_baseline.values, pred.pred_asc_d7.values,
     "percentage of B cells", "day 7 is PREDICTED, not measured", True),
]

plt.rcParams.update({"hatch.linewidth": 0.6,
                     "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": SEC,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE})
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.0),
                       gridspec_kw={"width_ratios": [len(uga), len(sdy), len(pred)]})

for a, (name, b, d, unit, note, predicted) in zip(ax, PANELS):
    order = np.argsort(b)
    b, d = b[order], d[order]
    x = np.arange(len(b))
    w = 0.40                                   # leaves a gap between pairs and between bars
    a.bar(x - w / 2, b, w, color=BASE, linewidth=0, label="baseline")
    a.bar(x + w / 2, d, w, color=D7, linewidth=0, label="day 7",
          hatch="//" if predicted else None, edgecolor=SURFACE if predicted else "none")
    a.set_yscale("log")
    a.set_title("%s   n=%d" % (name, len(b)), loc="left", color=INK, fontweight="bold",
                fontsize=11.5, pad=10)
    a.set_ylabel(unit, color=SEC, fontsize=9)
    a.set_xticks([])
    a.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    a.set_axisbelow(True)
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    fold = float(np.exp(np.median(np.log(d / b))))
    up = 100 * np.mean(d > b)
    a.text(0.5, -0.155, "%s\nmedian day-7 / baseline  %.2fx      %.0f%% of donors end higher"
           % (note, fold, up), transform=a.transAxes, ha="center", fontsize=9, color=SEC)

ax[0].legend(handles=[Patch(facecolor=BASE, label="baseline (pre-vaccination)"),
                      Patch(facecolor=D7, label="day 7")],
             frameon=False, fontsize=9, loc="upper left", labelcolor=SEC)
fig.suptitle("ASC frequency before and after vaccination, one bar pair per donor, sorted by baseline",
             x=0.005, ha="left", y=0.99, fontsize=13, color=INK, fontweight="bold")
fig.tight_layout(rect=[0, 0.105, 1, 0.93])
fig.savefig(HERE + "/fig_baseline_vs_d7.png", dpi=200, facecolor=SURFACE)

print("%-22s %5s %12s %12s %10s %14s" % ("cohort", "n", "median base", "median D7", "fold", "ending higher"))
for name, b, d, unit, note, _ in PANELS:
    print("%-22s %5d %12.4g %12.4g %9.2fx %13.0f%%"
          % (name, len(b), np.median(b), np.median(d),
             np.exp(np.median(np.log(d / b))), 100 * np.mean(d > b)))
print()
print("wrote fig_baseline_vs_d7.png")

# ---------------------------------------------------------------------------
# Second view of the same comparison: the two DISTRIBUTIONS rather than the pairing.
# x is the ASC value itself on a log axis, because these span two to three orders of
# magnitude and a linear axis would pile everything against the left edge.
fig2, ax2 = plt.subplots(1, 3, figsize=(14.5, 4.6))
for a, (name, b, d, unit, note, predicted) in zip(ax2, PANELS):
    lo, hi = min(b.min(), d.min()), max(b.max(), d.max())
    bins = np.logspace(np.log10(lo * 0.85), np.log10(hi * 1.15), 15)
    a.hist(b, bins=bins, color=BASE, alpha=0.55, label="baseline", zorder=2)
    a.hist(d, bins=bins, histtype="step", lw=2.2, color=D7, label="day 7",
           hatch="//" if predicted else None, zorder=3)
    for v, c in ((np.median(b), BASE), (np.median(d), D7)):
        a.axvline(v, color=c, lw=1.4, ls=":", zorder=4)
    a.set_xscale("log")
    a.set_title("%s   n=%d" % (name, len(b)), loc="left", color=INK, fontweight="bold",
                fontsize=11.5, pad=8)
    # the unit goes in the xlabel so matplotlib places it clear of the tick labels;
    # only one short line is hand-positioned below it
    a.set_xlabel(unit, color=SEC, fontsize=9)
    a.set_ylabel("donors", color=SEC, fontsize=9)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    a.text(0.5, -0.30, "%s   ·   medians %.3g -> %.3g" % (note, np.median(b), np.median(d)),
           transform=a.transAxes, ha="center", fontsize=9, color=SEC)
ax2[0].legend(frameon=False, fontsize=9, loc="upper left", labelcolor=SEC)
fig2.suptitle("The same comparison as two distributions, x = ASC value",
              x=0.005, ha="left", y=0.99, fontsize=13, color=INK, fontweight="bold")
fig2.tight_layout(rect=[0, 0.14, 1, 0.94])
fig2.savefig(HERE + "/fig_asc_distributions.png", dpi=200, facecolor=SURFACE)
print("wrote fig_asc_distributions.png")
