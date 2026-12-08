# Coupled oscillators with the linear clean-up, without SHIL, 9x9 at sparsity 0.5 and 0.6 (100 puzzles x 4 runs per
# point): success rate against the dimension D of the random codebook, (i) with D oscillators per cell (the plain
# sweep, e4_dimension.csv, as in fig_shil_sweeps_grid_size (c), (f)) and (ii) with 1024 oscillators per cell, the
# D-dimensional codebook of the same run repeated 1024 / D times (osc_repeated_codebook_cell.py), so that the overlaps
# between the hypervectors are those of D but the number of oscillators is always 1024. Error bars: 95% Wilson intervals.
import csv, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "")   # this section's results/
E4 = R + "e4_dimension.csv"
IEEE = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "in", "ytick.direction": "in",
        "lines.linewidth": 1.0, "lines.markersize": 3.2, "lines.markeredgewidth": 0.7,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600}
BLUE = "#0072B2"


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return 100 * p, 100 * (c - h), 100 * (c + h)


def rates(path, key, filt):
    agg = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if filt(r):
            agg[(float(r["sparsity"]), int(r[key]))].append(int(r["solved"]))
    return {k: (sum(v), len(v)) for k, v in agg.items()}


plain = rates(E4, "D", lambda r: r["coupling"] == "hebbian")
import os                                    # REP=coupled: the runs in which the copies of an oscillator stay coupled
rep = rates(R + ("osc_repeated_codebook_9x9.csv" if os.environ.get("REP") == "coupled"
                 else "osc_repeated_codebook_notwin_9x9.csv"), "base_dim", lambda r: True)
spars = sorted({s for s, _ in rep})

with plt.rc_context(IEEE):
    fig, axes = plt.subplots(1, len(spars), figsize=(3.5, 1.75), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, s, tag in zip(axes, spars, "abcd"):
        for data, label, style in ((plain, "$D$ oscillators per cell", dict(color=BLUE, marker="o", ls="-")),
                                   (rep, "1024 oscillators per cell,\ncodebook repeated",
                                    dict(color="0.2", marker="s", mfc="white", ls=(0, (4, 1.5))))):
            ds = sorted(d for ss, d in data if ss == s)
            v = np.array([wilson(*data[(s, d)]) for d in ds])
            ax.errorbar(ds, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=1.5, elinewidth=0.6,
                        label=label, **style)
        ax.set_xscale("log", base=2)
        ax.set_xticks((4, 16, 64, 256, 1024))
        ax.set_xticklabels(["4", "16", "64", "256", "1024"])
        ax.minorticks_off()
        ax.set_xlabel("Codebook dimension $D$")
        ax.set_title(f"({tag})", loc="left", fontsize=8, pad=3)
        ax.set_title(f"Sparsity {s:g}", loc="center", fontsize=8, pad=3)
        ax.grid(lw=0.4, alpha=0.35)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("Success rate (%)")
    fig.tight_layout(pad=0.2, w_pad=0.8)
    h, l = axes[0].get_legend_handles_labels()
    leg = fig.legend(h, [x.replace("\n", " ") for x in l], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=1,
                     frameon=False, handlelength=2.2, borderaxespad=0, labelspacing=0.3, fontsize=7)
    for out in (R,):
        for ext in ("pdf", "png"):
            fig.savefig(out + f"osc_repeated_codebook_9x9_ieee.{ext}", bbox_inches="tight", pad_inches=0.03,
                        bbox_extra_artists=[leg])

for s in spars:
    print(f"sparsity {s}:")
    for d in sorted(d for ss, d in rep if ss == s):
        a, b = wilson(*plain[(s, d)]), wilson(*rep[(s, d)])
        ov = max(a[1], b[1]) <= min(a[2], b[2])
        print(f"  D = {d:4d}: {d} oscillators {a[0]:5.1f}% [{a[1]:4.1f}, {a[2]:5.1f}]   1024 oscillators, repeated "
              f"{b[0]:5.1f}% [{b[1]:4.1f}, {b[2]:5.1f}]   {'overlap' if ov else 'DIFFERENT'}")
