# Coupled oscillators with the linear clean-up (Hebbian coupling), without SHIL, 9x9 at sparsity 0.5: the setting of
# fig_shil_sweeps_grid_size (c), where the success rate peaks at D = 32. As stuck_escape_fig.py (resonator), plus the
# phases. Top row: (a) a grid on which a D = 1024 run (random start) freezes before t1 = 300; (b-d) runs started from
# this grid (every blank cell at the codeword of its digit), the read-out values |delta(v(d), exp(i phi_c))| of the
# wrong cells for their stuck number and their correct number, with D = 1024, 32 and 8 (the same codebook seed for all
# three; the codebook also depends on D). Bottom row: (e) all stuck grids of the D = 1024 runs at sparsity 0.5: started
# from them, the runs whose read-out leaves the stuck grid and the runs that are valid at t1; started at the solution of
# the same puzzles, the runs that are valid at t1 (4 runs per grid or puzzle and D, each with its own codebook);
# (f-h) the phases of the first 8 oscillators of one wrong cell (outlined in (a)) in the runs of (b-d).
# Data: osc_stuck_escape_cell.py (results/osc_stuck_grids_9x9.npz, osc_stuck_escape_9x9.csv, osc_stuck_example_9x9.npz).
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "")   # this section's results/
IEEE = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "in", "ytick.direction": "in",
        "lines.linewidth": 1.0, "lines.markersize": 3.0, "lines.markeredgewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600}
RED, BLUE, GREEN = "#C0392B", "#0072B2", "#009E73"
T_SHOW = float(os.environ.get("T_SHOW", 50))                 # time shown in (b)-(d) and (f)-(h)
N_PHI = 8                                                     # oscillators shown in (f)-(h)

ex = np.load(R + "osc_stuck_example_9x9.npz")
G0, sol0, dig, ts = ex["G"].astype(int), ex["solution"].astype(int), ex["digits"], ex["ts"]
G, sol, given = (G0 + 1).reshape(9, 9), (sol0 + 1).reshape(9, 9), (dig >= 0).reshape(9, 9)
cells = [i for i in range(81) if G0[i] != sol0[i]]
CELL = int(os.environ.get("PHASE_CELL", cells[0]))           # the wrong cell whose phases are shown
d = pd.read_csv(R + "osc_stuck_escape_9x9.csv")
st, so = d[d.kind == "stuck"], d[d.kind == "solution"]
left = 100 * st.groupby("dim").left.mean()
solved = 100 * st.groupby("dim").valid_t1.mean()
kept = 100 * so.groupby("dim").valid_t1.mean()
n_grids = st.groupby(["seed", "run"]).ngroups


def solved_from(valid):
    """First read-out from which the grid stays valid up to t1, or None."""
    if not valid[-1]:
        return None
    bad = np.nonzero(~valid)[0]
    return ts[bad[-1] + 1] if len(bad) else ts[0]


def mark_solved(ax, D, y):
    t_s = solved_from(ex[f"D{D}_valid"])
    if t_s is not None and t_s <= T_SHOW:
        ax.axvline(t_s, color="0.35", lw=0.6, ls=":")
        if y is not None:
            ax.text(t_s + 0.02 * T_SHOW, y, "solved", fontsize=7, color="0.35", va="bottom", ha="left")


with plt.rc_context(IEEE):
    fig = plt.figure(figsize=(7.16, float(os.environ.get("FIG_H", 3.45))))
    gs = GridSpec(2, 4, figure=fig, width_ratios=[float(os.environ.get("W0", 1.2)), 1, 1, 1])
    ax_a, ax_e = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    top = [fig.add_subplot(gs[0, j]) for j in (1, 2, 3)]
    bottom = [fig.add_subplot(gs[1, j], sharex=top[j - 1]) for j in (1, 2, 3)]
    # (a) the stuck grid; the cell of (f)-(h) outlined
    ax = ax_a
    for r in range(9):
        for c in range(9):
            wrong = G[r, c] != sol[r, c]
            if wrong:
                ax.add_patch(Rectangle((c, r), 1, 1, color="#F6CFCB", lw=0))
            color = "black" if given[r, c] else (RED if wrong else BLUE)
            ax.text(c + 0.5, r + 0.55, str(G[r, c]), ha="center", va="center", fontsize=6, color=color,
                    fontweight="bold" if wrong else "normal")
    for i in range(10):
        lw = 0.9 if i % 3 == 0 else 0.25
        ax.plot([0, 9], [i, i], color="black", lw=lw, solid_capstyle="projecting")
        ax.plot([i, i], [0, 9], color="black", lw=lw, solid_capstyle="projecting")
    ax.add_patch(Rectangle((CELL % 9 + 0.06, CELL // 9 + 0.06), 0.88, 0.88, fill=False, ec="black", lw=1.1, zorder=5))
    ax.set_xlim(-0.05, 9.05)
    ax.set_ylim(9.05, -0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a)", loc="left", fontsize=8, pad=3)
    ax.set_title("Stuck grid", loc="center", fontsize=8, pad=3)
    # (b-d) read-out values of the wrong cells
    m = ts <= T_SHOW
    for ax, D, tag in zip(top, ex["dims"], "bcd"):
        sims = ex[f"D{D}_state"]
        for i in cells:
            ax.plot(ts[m], sims[m, i, G0[i]], color=RED, ls="-")
            ax.plot(ts[m], sims[m, i, sol0[i]], color=BLUE, ls=(0, (4, 1.5)))
        mark_solved(ax, D, 0.03)
        ax.set_title(f"({tag})", loc="left", fontsize=8, pad=3)
        ax.set_title(f"$D$ = {D}", loc="center", fontsize=8, pad=3)
        ax.set_xlim(0, T_SHOW)
        ax.set_ylim(0, 1.04)
        ax.tick_params(labelbottom=False)                     # time axis shared with (f)-(h)
        ax.grid(lw=0.4, alpha=0.35)
    top[0].set_ylabel(r"$|\delta(\mathbf{v}(d), e^{i\phi_c})|$")
    for ax in top[1:]:
        ax.tick_params(labelleft=False)
    top[0].legend(handles=[Line2D([], [], color=RED, ls="-", label="Stuck number"),
                           Line2D([], [], color=BLUE, ls=(0, (4, 1.5)), label="Correct number")],
                  loc=os.environ.get("LEG_B", "center"), frameon=True, framealpha=0.9, edgecolor="none",
                  fontsize=float(os.environ.get("LEG_B_FS", 7)), fancybox=False, handlelength=1.8,
                  handletextpad=0.5, borderpad=0.3, labelspacing=0.25)
    # (f-h) phases of N_PHI oscillators of the outlined cell
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, N_PHI))
    for ax, D, tag in zip(bottom, ex["dims"], "fgh"):
        ph = np.mod(ex[f"D{D}_phi"][m, CELL, :N_PHI], 2 * np.pi)
        ph = np.where(np.abs(np.diff(ph, axis=0, prepend=ph[:1])) > np.pi, np.nan, ph)   # break the lines at wraps
        for k in range(N_PHI):
            ax.plot(ts[m], ph[:, k], color=colors[k], lw=0.9)
        mark_solved(ax, D, None)
        ax.set_title(f"({tag})", loc="left", fontsize=8, pad=3)
        ax.set_ylim(-0.15, 2 * np.pi + 0.15)
        ax.set_yticks([0, np.pi, 2 * np.pi])
        ax.set_yticklabels(["0", r"$\pi$", r"$2\pi$"])
        ax.set_xticks(np.linspace(0, T_SHOW, 3))
        ax.set_xlabel("Time $t$")
        ax.grid(lw=0.4, alpha=0.35)
    bottom[0].set_ylabel(r"Phase $\phi_{c,j}$ (mod $2\pi$)")
    for ax in bottom[1:]:
        ax.tick_params(labelleft=False)
    # (e) all stuck grids, and the solution of the same puzzles
    ax = ax_e
    ax.plot(left.index, left.values, color="0.45", ls=(0, (4, 1.5)), marker="o", mfc="white", label="Left stuck grid")
    ax.plot(solved.index, solved.values, color=BLUE, ls="-", marker="s", label="Solved")
    ax.plot(kept.index, kept.values, color=GREEN, ls=(0, (1.5, 1.2)), marker="^", mfc="white", label="Solution kept")
    ax.set_xscale("log", base=2)
    ax.set_xticks((4, 16, 64, 256, 1024))
    ax.set_xticklabels(["4", "16", "64", "256", "1024"])
    ax.minorticks_off()
    ax.set_ylim(-4, 104)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("$D$")
    ax.set_ylabel("Runs (%)")
    ax.set_title("(e)", loc="left", fontsize=8, pad=3)
    ax.set_title(f"{n_grids} stuck grids", loc="center", fontsize=8, pad=3)
    ax.grid(lw=0.4, alpha=0.35)
    ax.legend(loc=os.environ.get("LEG_E_LOC", "lower right"),
              bbox_to_anchor=(float(os.environ.get("LEG_E_X", 1.0)), float(os.environ.get("LEG_E_Y", 0.63))),
              frameon=True, framealpha=0.9, edgecolor="none", fancybox=False,
              handlelength=float(os.environ.get("LEG_E_HL", 1.6)), handletextpad=0.4, borderpad=0.25,
              labelspacing=0.2, fontsize=float(os.environ.get("LEG_E_FS", 7)))
    fig.tight_layout(pad=0.2, w_pad=0.8, h_pad=0.6)
    fig.canvas.draw()
    for a, tag in ((top[0], "b"), (ax_e, "e")):              # curve points under the legend (should be none)
        box = a.get_legend().get_window_extent().padded(0.02 * fig.dpi)
        hits = 0
        for ln in a.lines:
            xy = ln.get_transform().transform(np.column_stack(ln.get_data()))
            t = np.linspace(0, 1, 200)[:, None]
            xy = np.concatenate([p + t * (q - p) for p, q in zip(xy[:-1], xy[1:])]) if len(xy) > 1 else xy
            hits += int(sum(box.contains(*p) for p in xy if np.isfinite(p).all()))
        x0 = a.transAxes.inverted().transform((box.x0, box.y0))[0]
        print(f"({tag}) curve points under the legend: {hits}; legend left edge at {x0:.3f} of the panel width")
    for out in (R,):
        for ext in ("pdf", "png"):
            fig.savefig(out + f"osc_stuck_escape_9x9_ieee.{ext}", bbox_inches="tight", pad_inches=0.04)

print("example: puzzle", int(ex["seed"]), "run", int(ex["run"]), "codebook", int(ex["codebook"]),
      "wrong cells (row, col, stuck, correct):", [(i // 9 + 1, i % 9 + 1, G0[i] + 1, sol0[i] + 1) for i in cells])
print(f"phases shown: cell in row {CELL // 9 + 1}, column {CELL % 9 + 1}, oscillators 1-{N_PHI}")
for D in ex["dims"]:
    print(f"  D = {D}: solved from t = {solved_from(ex[f'D{D}_valid'])}")
print(pd.DataFrame({"left (%)": left, "solved (%)": solved, "solution kept (%)": kept,
                    "runs": st.groupby("dim").size(), "solution runs": so.groupby("dim").size()}).round(1).to_string())
