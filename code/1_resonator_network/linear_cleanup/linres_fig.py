# Panel (a) of summary_main_ieee (softmax clean-up, phase8_new.csv) next to the same sweep with the linear clean-up
# (phase8_linear.csv): (a) softmax, (b) the linear clean-up of Section III-A (without -I). Same puzzles, codebooks,
# initial vectors and update orders; style and encoding as panel_dim in plot_figure.ipynb. The tables printed below
# also cover the linear clean-up with -I (W_C of the oscillators), which the figure no longer shows.
import os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "")   # the section's results/
SIZES = (4, 9, 16)
CMAP = {4: plt.cm.Reds, 9: plt.cm.Blues, 16: plt.cm.Greens}
MARK = {4: "o", 9: "s", 16: "^"}
IEEE = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "in", "ytick.direction": "in",
        "lines.linewidth": 1.0, "lines.markersize": 3.0, "lines.markeredgewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600}
DIMS = (10, 100, 1000, 10000)
SHADE = {10: 0.4, 100: 0.6, 1000: 0.8, 10000: 1.0}
LS = {10: (0, (1, 1.2)), 100: (0, (4, 1.5, 1, 1.5)), 1000: (0, (4, 1.5)), 10000: "-"}

p8 = pd.read_csv(R + "phase8_new.csv").drop_duplicates(["n", "sparsity", "dim", "seed"])
p8["cleanup"] = "softmax"
lin = pd.read_csv(R + "phase8_linear.csv").drop_duplicates(["cleanup", "n", "sparsity", "dim", "seed"])
df = pd.concat([p8[["cleanup", "n", "sparsity", "dim", "seed", "solved_at"]], lin])
df["sparsity"] = df.sparsity.round(2)
df["ok"] = df.solved_at.notna()
rate = df[df.dim.isin(DIMS)].groupby(["cleanup", "n", "dim", "sparsity"]).ok.agg(["mean", "size"])
print("points with != 100 puzzles:", int((rate["size"] != 100).sum()))
rate = 100 * rate["mean"]
# 16x16 above 0.6 was not run with the linear clean-up (0% from 0.5 on at every D); count it as 0%, as panel (a)
# counts its skipped levels
LEVELS = [round(0.05 * i, 2) for i in range(1, 15)]
full = pd.MultiIndex.from_tuples([(cl, n, D, s) for cl in rate.index.get_level_values(0).unique() for n in SIZES
                                  for D in DIMS for s in LEVELS], names=rate.index.names)
missing = full.difference(rate.index)
print("not run, counted as 0%:", sorted({(cl, n, s) for cl, n, D, s in missing}))
rate = rate.reindex(full).fillna(0.0)

PANELS = [("softmax", "Softmax clean-up"), ("linear", r"Linear clean-up with $-I$"), ("linear_noI", "Linear clean-up")]
PLOT = ("softmax", "linear_noI")                  # the panels of the figure
PANELS = [p for p in PANELS if p[0] in rate.index.get_level_values(0)]
inside = dict(frameon=True, framealpha=0.9, edgecolor="none", fancybox=False, handlelength=2.4, borderpad=0.3,
              labelspacing=0.25, borderaxespad=0.3)
dim_legend = [Line2D([], [], color="0.15", ls=LS[D], lw=1.2, label=f"$D$ = {D:,}" if D == DIMS[0] else f"{D:,}")
              for D in DIMS]

with plt.rc_context(IEEE):
    shown = [p for p in PANELS if p[0] in PLOT]
    fig, axes = plt.subplots(1, len(shown), figsize=(2.43 * len(shown) - 0.04, 2.25), sharey=True)   # panels as wide as in the 3-panel version
    for ax, (cl, title) in zip(axes, shown):
        for n in SIZES:
            for D in DIMS:
                if (cl, n, D) in rate.index.droplevel(3):
                    r = rate.loc[cl, n, D]
                    ax.plot(r.index, r.values, color=CMAP[n](SHADE[D]), ls=LS[D], marker=MARK[n])
        ax.set_title(title, fontsize=8, pad=3)
        ax.set_xlabel("Sparsity")
        ax.set_xlim(0.03, 0.72)
        ax.set_xticks((0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7))
        ax.set_ylim(-4, 104)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(lw=0.4, alpha=0.35)
    axes[0].set_ylabel("Puzzles solved (%)")
    axes[0].legend(handles=dim_legend, loc="lower left", **inside)
    sizes = [Line2D([], [], color=CMAP[n](0.85), marker=MARK[n], label=f"{n}$\\times${n}") for n in SIZES]
    leg = fig.legend(handles=sizes, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
                     handlelength=2.6, columnspacing=2.0, borderaxespad=0)
    fig.tight_layout(pad=0.2, w_pad=1.2)
    labels = [ax.annotate(f"({t})", xy=(0.5, 0), xycoords=ax.xaxis.label, xytext=(0, -3), textcoords="offset points",
                          ha="center", va="top", fontsize=8) for ax, t in zip(axes, "abc")]
    for out in (R,):
        for ext in ("pdf", "png"):
            fig.savefig(out + f"summary_linear_cleanup_ieee.{ext}", bbox_inches="tight", pad_inches=0.02,
                        bbox_extra_artists=[leg, *labels])
    print("panel widths (in):", [round(ax.get_position().width * fig.get_figwidth(), 3) for ax in axes])

pd.set_option("display.width", 250)
for cl, _ in PANELS:
    print(f"\n{cl}: puzzles solved (%), 100 puzzles per point")
    print(rate.loc[cl].unstack("sparsity").round(0).astype(int).to_string())
# mean over the 14 levels, and the sparsity at which the rate first drops below 50%
summ = rate.groupby(["cleanup", "n", "dim"]).mean().unstack("cleanup")[[c for c, _ in PANELS]]
print("\nmean puzzles solved over sparsity 0.05-0.70 (%)\n" + summ.round(1).to_string())
