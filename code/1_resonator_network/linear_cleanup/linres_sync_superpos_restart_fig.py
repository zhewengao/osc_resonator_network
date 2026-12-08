# 9x9 resonator, synchronous updates (all blank cells at once from the estimates of the previous iteration): random
# initial estimates with one attempt and with up to 50 attempts (new initial vectors each attempt;
# phase8_{cl}_sync_restart50_9x9.csv), and every blank cell started from the superposition of its candidates (one
# attempt; deterministic, so a restart repeats it; phase8_{cl}_superpos_sync.csv). Softmax clean-up (top) and linear
# clean-up without -I (bottom); D = 10, 100, 1000, 10000 (columns); 100 puzzles per point, up to 50 iterations per
# attempt; same puzzles and codebooks throughout. Curve styles as osc_superpos_ieee; IEEE double column.
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "")   # the section's results/
IEEE = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "in", "ytick.direction": "in",
        "lines.linewidth": 1.0, "lines.markersize": 3.0, "lines.markeredgewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600}
DIMS = (10, 100, 1000, 10000)
CLS = (("softmax", "Softmax clean-up"), ("linear_noI", "Linear clean-up"))
KEY = ["sparsity", "dim", "seed"]

rates = {}
for cl, _ in CLS:
    d = pd.read_csv(R + f"phase8_{cl}_sync_restart50_9x9.csv").drop_duplicates(KEY)
    d["sparsity"] = d.sparsity.round(2)
    g = d.assign(one=d.attempt == 1, many=d.solved == 1).groupby(["dim", "sparsity"])
    assert (g.size() == 100).all() and len(g.size()) == 56, cl
    s = pd.read_csv(R + f"phase8_{cl}_superpos_sync.csv")
    s = s[s.n == 9].drop_duplicates(KEY).copy()
    s["sparsity"] = s.sparsity.round(2)
    gs = s.assign(ok=s.solved_at.notna()).groupby(["dim", "sparsity"]).ok
    assert (gs.size() == 100).all() and len(gs.size()) == 56, cl
    rates[cl] = dict(one=100 * g.one.mean(), many=100 * g.many.mean(), sup=100 * gs.mean())

STYLE = {"one": dict(color="0.45", ls=(0, (4, 1.5)), marker="o", mfc="white", label="Random, one attempt"),
         "many": dict(color="#E69F00", ls=(0, (1, 1.2)), marker="D", label="Random, up to 50 attempts"),
         "sup": dict(color="#0072B2", ls="-", marker="s", label="Candidate superposition")}
with plt.rc_context(IEEE):
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.3), sharex=True, sharey=True)
    tags = iter("abcdefgh")
    for row, (cl, name) in enumerate(CLS):
        for col, D in enumerate(DIMS):
            ax = axes[row, col]
            for key in ("one", "many", "sup"):
                r = rates[cl][key].loc[D]
                ax.plot(r.index, r.values, zorder=3, **STYLE[key])
            ax.set_title(f"({next(tags)})", loc="left", fontsize=8, pad=3)
            if row == 0:
                ax.set_title(f"$D$ = {D:,}", loc="center", fontsize=8, pad=3)
            ax.set_xlim(0.03, 0.72)
            ax.set_xticks((0.1, 0.3, 0.5, 0.7))
            ax.set_ylim(-4, 104)
            ax.set_yticks(range(0, 101, 20))
            ax.grid(lw=0.4, alpha=0.35)
            if row == len(CLS) - 1:
                ax.set_xlabel("Sparsity")
        axes[row, 0].set_ylabel(f"{name}\nPuzzles solved (%)")
    leg = fig.legend(handles=[Line2D([], [], **STYLE[k]) for k in ("one", "many", "sup")], loc="lower center",
                     bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handlelength=2.6, columnspacing=2.0,
                     borderaxespad=0)
    fig.tight_layout(pad=0.2, w_pad=0.8, h_pad=0.8)
    for out in (R,):
        for ext in ("pdf", "png"):
            fig.savefig(out + f"resonator_sync_superpos_restart50_9x9_ieee.{ext}", bbox_inches="tight",
                        pad_inches=0.04, bbox_extra_artists=[leg])

pd.set_option("display.width", 250)
for cl, name in CLS:
    for D in DIMS:
        print(f"\n{name}, D = {D}: puzzles solved (%)")
        print(pd.DataFrame({k: rates[cl][k].loc[D] for k in ("one", "many", "sup")}).T.round(0).astype(int).to_string())
print("\nmean over sparsity 0.05-0.70 (%)")
print(pd.DataFrame({f"{cl} {k}": rates[cl][k].groupby("dim").mean() for cl, _ in CLS for k in ("one", "many", "sup")})
      .round(1).to_string())
