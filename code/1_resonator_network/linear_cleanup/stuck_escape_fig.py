# Resonator, linear clean-up without -I, asynchronous, 9x9 at sparsity 0.5. (a) The grid at which the D = 10000 run
# of puzzle 22 (random start) stays from iteration 7 to 300: digits 3 and 4 swapped in four cells. (b-d) Started from
# this grid (each blank cell = the codeword of its digit), the read-out values |<v(d), r_c>| / D of the four wrong cells
# for their stuck number and their correct number, with D = 10000, 100 and 10 (same start, and seed 6 of 20 for all
# three: the update order depends only on the seed, the codebook also on D). (e) All 65 puzzles at sparsity 0.5 where
# D = 10000 failed: started from their stuck grids, the runs whose read-out leaves the stuck grid and the runs that
# reach the solution within 200 iterations (20 runs per grid and D, each with its own codebook and update order).
import os, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "")   # the section's results/
IEEE = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "in", "ytick.direction": "in",
        "lines.linewidth": 1.0, "lines.markersize": 3.0, "lines.markeredgewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600}
RED, BLUE = "#C0392B", "#0072B2"
K, N = 6, 20                                    # codebook shown in (b, c); iterations shown

ex = pickle.load(open(R + "stuck_example_seed22.pkl", "rb"))
G, sol, puz = ex["G"], ex["solution"], ex["puzzle"]
runs = {(D, k): (it, tr, tp) for D, k, it, tr, tp in ex["runs"]}
cells = [tuple(int(v) for v in x) for x in np.argwhere(G != sol)]
d = pd.read_csv(R + "stuck_escape_9x9.csv")
g = d.assign(solved=d.solved_at.notna()).groupby("dim")
left, solved = 100 * g.left.mean(), 100 * g.solved.mean()
n_grids = d.seed.nunique()

with plt.rc_context(IEEE):
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.9), gridspec_kw=dict(width_ratios=[1, 1.1, 1.1, 1.1, 1.1]))
    # (a) the stuck grid
    ax = axes[0]
    for r in range(9):
        for c in range(9):
            wrong = G[r, c] != sol[r, c]
            if wrong:
                ax.add_patch(Rectangle((c, r), 1, 1, color="#F6CFCB", lw=0))
            color = "black" if puz[r, c] else (RED if wrong else BLUE)
            ax.text(c + 0.5, r + 0.55, str(G[r, c]), ha="center", va="center", fontsize=6, color=color,
                    fontweight="bold" if wrong else "normal")
    for i in range(10):
        lw = 0.9 if i % 3 == 0 else 0.25
        ax.plot([0, 9], [i, i], color="black", lw=lw, solid_capstyle="projecting")
        ax.plot([i, i], [0, 9], color="black", lw=lw, solid_capstyle="projecting")
    ax.set_xlim(-0.05, 9.05)
    ax.set_ylim(9.05, -0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a)", loc="left", fontsize=8, pad=3)
    ax.set_title("Stuck grid", loc="center", fontsize=8, pad=3)
    # (b-d) read-out values of the four wrong cells
    for ax, D, tag in ((axes[1], 10000, "b"), (axes[2], 100, "c"), (axes[3], 10, "d")):
        it, tr, tp = runs[D, K]
        x = np.arange(1, N + 1)
        for r, c in cells:
            i = 9 * r + c
            ax.plot(x, tp[:N, i, G[r, c] - 1], color=RED, ls="-")
            ax.plot(x, tp[:N, i, sol[r, c] - 1], color=BLUE, ls=(0, (4, 1.5)))
        if it:
            ax.axvline(it, color="0.35", lw=0.6, ls=":")
            ax.text(it + 0.4, 0.03, "solved", fontsize=7, color="0.35", va="bottom", ha="left")
        ax.set_title(f"({tag})", loc="left", fontsize=8, pad=3)
        ax.set_title(f"$D$ = {D:,}", loc="center", fontsize=8, pad=3)
        ax.set_xlim(1, N)
        ax.set_xticks((1, 5, 10, 15, 20))
        ax.set_ylim(0, 1.04)
        ax.set_xlabel("Iteration")
        ax.grid(lw=0.4, alpha=0.35)
    axes[1].set_ylabel(r"$|\langle \mathbf{v}(d), \mathbf{r}_c \rangle|\,/\,D$")
    axes[2].set_yticklabels([])
    axes[3].set_yticklabels([])
    axes[1].legend(handles=[Line2D([], [], color=RED, ls="-", label="Stuck number"),
                            Line2D([], [], color=BLUE, ls=(0, (4, 1.5)), label="Correct number")],
                   loc="center right", frameon=True, framealpha=0.9, edgecolor="none", fancybox=False,
                   handlelength=2.2, borderpad=0.3, labelspacing=0.25)
    # (e) all stuck grids
    ax = axes[4]
    ax.plot(left.index, left.values, color="0.45", ls=(0, (4, 1.5)), marker="o", mfc="white",
            label="Left stuck grid")
    ax.plot(solved.index, solved.values, color=BLUE, ls="-", marker="s", label="Solved")
    ax.set_xscale("log")
    ax.set_xticks((10, 100, 1000, 10000))
    ax.set_xticklabels(["10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_ylim(-4, 104)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("$D$")
    ax.set_ylabel("Runs (%)")
    ax.set_title("(e)", loc="left", fontsize=8, pad=3)
    ax.set_title(f"{n_grids} stuck grids", loc="center", fontsize=8, pad=3)
    ax.grid(lw=0.4, alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="none", fancybox=False, handlelength=2.2,
              borderpad=0.3, labelspacing=0.25)
    fig.tight_layout(pad=0.2, w_pad=1.0)
    for out in (R,):
        for ext in ("pdf", "png"):
            fig.savefig(out + f"stuck_escape_9x9_ieee.{ext}", bbox_inches="tight", pad_inches=0.04)

print("wrong cells:", [(r, c, int(G[r, c]), int(sol[r, c])) for r, c in cells])
print(pd.DataFrame({"left (%)": left, "solved (%)": solved}).round(1).to_string())
ex_rows = {D: sum(runs[D, k][0] is not None for k in range(20)) for D in (10, 100, 1000, 10000)}
print("this grid, solved within 100 iterations (of 20 codebooks):", ex_rows)
