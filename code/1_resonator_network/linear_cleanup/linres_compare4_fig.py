# 9x9 resonator: softmax clean-up and linear clean-up without -I, each with random initial estimates and with every
# blank cell starting as the superposition of its candidates (a restart then changes only the update order); one attempt (left) and up to 50 attempts (right) per puzzle; 100 puzzles per point, up to 50 iterations per attempt. Same puzzles, codebooks and
# (attempt 1) initial vectors and update orders for both clean-ups. Style and encoding of D as panel (a) of
# summary_main_ieee. LAYOUT=h (default): 2 x 4, IEEE double column (the 4 cases side by side, one attempt on top,
# up to 50 attempts below; each column keeps the two letters of its row in the 4 x 2 layout, so that the captions and
# references to (a)-(h) hold for both); LAYOUT=v: the earlier 4 x 2 layout, IEEE single column.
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
SHADE = {10: 0.4, 100: 0.6, 1000: 0.8, 10000: 1.0}
LS = {10: (0, (1, 1.2)), 100: (0, (4, 1.5, 1, 1.5)), 1000: (0, (4, 1.5)), 10000: "-"}
ATT = 50
ROWS = [   # (key, row label, restart CSV, cleanup and file of the one-attempt data)
    ("softmax", "Softmax, random start", "phase8_softmax_restart50_9x9.csv", "softmax"),
    ("sm_sup", "Softmax, superposition start", "phase8_softmax_superpos_restart50_9x9.csv", "sm_sup"),
    ("lin_rand", "Linear, random start", "phase8_linear_noI_restart50_9x9.csv", "linear_noI"),
    ("lin_sup", "Linear, superposition start", "phase8_linear_noI_superpos_restart50_9x9.csv", "superpos")]

# one-attempt references: phase8_new.csv (softmax, = panel (a)) and phase8_linear.csv (linear)
p8 = pd.read_csv(R + "phase8_new.csv").drop_duplicates(["n", "sparsity", "dim", "seed"]).assign(cleanup="softmax")
lin = pd.read_csv(R + "phase8_linear.csv")
sup = pd.read_csv(R + "phase8_linear_noI_superpos.csv").assign(cleanup="superpos")
smsup = pd.read_csv(R + "phase8_softmax_superpos.csv").assign(cleanup="sm_sup")
ref = pd.concat([p8, lin, sup, smsup])
ref = ref[ref.n == 9].assign(sparsity=lambda x: x.sparsity.round(2))

rates = {}
for cl, _, path, refkey in ROWS:
    d = pd.read_csv(R + path).drop_duplicates(["sparsity", "dim", "seed"])
    d["sparsity"] = d.sparsity.round(2)
    m = d.merge(ref[ref.cleanup == refkey][["sparsity", "dim", "seed", "solved_at"]], on=["sparsity", "dim", "seed"])
    print(f"check {cl}: attempt 1 differs from the one-attempt data in",
          int((m.attempt1_solved_at.fillna(-1) != m.solved_at.fillna(-1)).sum()), "of", len(m), "runs")
    g = d.assign(one=d.attempt == 1, many=d.solved == 1).groupby(["dim", "sparsity"])
    assert (g.size() == 100).all(), f"{cl}: expected 100 puzzles per point"
    rates[cl, "one"], rates[cl, "many"] = 100 * g.one.mean(), 100 * g.many.mean()
    rates[cl, "attempts"] = d[d.solved == 1].groupby("dim").attempt.mean()

inside = dict(frameon=True, framealpha=0.9, edgecolor="none", fancybox=False, handlelength=2.4, borderpad=0.3,
              labelspacing=0.25, borderaxespad=0.3)
OUTS = (R,)
NAME = "resonator_cleanup_superpos4_restart50_9x9_ieee"
COLS = (("one", "One attempt"), ("many", f"Up to {ATT} attempts"))


def curves(ax, cl, key):
    for D in DIMS:
        r = rates[cl, key].loc[D]
        ax.plot(r.index, r.values, color=plt.cm.Blues(SHADE[D]), ls=LS[D], marker="s")
    ax.set_xlim(0.03, 0.72)
    ax.set_xticks((0.1, 0.3, 0.5, 0.7))
    ax.set_ylim(-4, 104)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(lw=0.4, alpha=0.35)


def d_legend(ax):
    ax.legend(handles=[Line2D([], [], color=plt.cm.Blues(SHADE[D]), ls=LS[D], marker="s", lw=1.2,
                              label=f"$D$ = {D:,}" if D == DIMS[0] else f"{D:,}") for D in DIMS],
              loc="lower left", **inside)


def vertical():
    with plt.rc_context(IEEE):
        fig, axes = plt.subplots(4, 2, figsize=(3.5, 6.2), sharex=True, sharey=True)
        tags = iter("abcdefgh")
        for row, (cl, name, _, _) in enumerate(ROWS):
            for col, (key, head) in enumerate(COLS):
                ax = axes[row, col]
                curves(ax, cl, key)
                ax.set_title(f"({next(tags)})", loc="left", fontsize=8, pad=3)
                if row == 0:
                    ax.set_title(head, loc="center", fontsize=8, pad=3)
                if row == len(ROWS) - 1:
                    ax.set_xlabel("Sparsity")
            axes[row, 0].set_ylabel(f"{name}\nPuzzles solved (%)")
        d_legend(axes[0, 0])
        fig.tight_layout(pad=0.2, w_pad=0.8, h_pad=0.8)
        return fig


def horizontal(W=7.16, ph=1.2):
    """Columns: softmax random, softmax superposition, linear random, linear superposition (the rows of the 4 x 2 layout,
    with their letters: (a), (b) | (c), (d) | (e), (f) | (g), (h)); rows: one attempt (top), up to 50 attempts (bottom)."""
    left, right, gap, pair_gap, bottom, vgap, top = 0.55, 0.04, 0.1, 0.28, 0.42, 0.22, 0.42
    pw = (W - left - right - 2 * gap - pair_gap) / 4
    H = bottom + 2 * ph + vgap + top
    xs = [left, left + pw + gap, left + 2 * pw + gap + pair_gap, left + 3 * pw + 2 * gap + pair_gap]
    with plt.rc_context(IEEE):
        fig = plt.figure(figsize=(W, H))
        tags = iter("abcdefgh")
        axes = {}
        for col, (cl, name, _, _) in enumerate(ROWS):
            for row, (key, head) in enumerate(COLS):
                ax = fig.add_axes([xs[col] / W, (bottom + (1 - row) * (ph + vgap)) / H, pw / W, ph / H])
                axes[row, col] = ax
                curves(ax, cl, key)
                ax.set_title(f"({next(tags)})", loc="left", fontsize=8, pad=3)
                if row == 0:
                    ax.set_title(name.split(", ")[1].capitalize(), loc="center", fontsize=8, pad=3)
                    ax.tick_params(labelbottom=False)
                else:
                    ax.set_xlabel("Sparsity")
                if col == 0:
                    ax.set_ylabel(f"{head}\nPuzzles solved (%)")
                else:
                    ax.tick_params(labelleft=False)
        for (c0, c1), group in (((0, 1), "Softmax clean-up"), ((2, 3), "Linear clean-up")):
            fig.text((xs[c0] + xs[c1] + pw) / 2 / W, (bottom + 2 * ph + vgap + 0.2) / H, group, ha="center",
                     va="bottom", fontsize=8)
        d_legend(axes[0, 0])
        return fig


fig = horizontal() if os.environ.get("LAYOUT", "h") == "h" else vertical()
with plt.rc_context(IEEE):                                  # 600 dpi and embedded TrueType fonts, as before
    for out in OUTS:
        for ext in ("pdf", "png"):
            fig.savefig(out + f"{NAME}.{ext}", bbox_inches="tight", pad_inches=0.04)
print("saved", NAME, "layout", os.environ.get("LAYOUT", "h"), "size", fig.get_size_inches().round(2))

pd.set_option("display.width", 250)
for cl, _, _, _ in ROWS:
    for key, name in (("one", "one attempt"), ("many", f"up to {ATT} attempts")):
        print(f"\n9x9, {cl}, {name}: puzzles solved (%)")
        print(rates[cl, key].unstack("sparsity").round(0).astype(int).to_string())
print("\nmean over sparsity 0.05-0.70 (%)")
print(pd.DataFrame({f"{cl} {k}": rates[cl, k].groupby("dim").mean() for cl, _, _, _ in ROWS for k in ("one", "many")})
      .round(1).to_string())
print("\nmean attempts of the solved puzzles:",
      {cl: rates[cl, "attempts"].round(2).to_dict() for cl, _, _, _ in ROWS})
