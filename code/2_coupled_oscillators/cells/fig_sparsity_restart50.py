# fig_sparsity_restart50_4panel in one row, at sparsity 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7: (a, b) linear
# clean-up, (c, d) softmax clean-up; (a, c) one attempt per run, (b, d) up to 50 attempts per run; legend inside each
# panel, lower left. 0.1, 0.2, ..., 0.7: coupled oscillators and the softmax resonator as in
# fig_sparsity_restart50_2panel. 0.45, 0.55, 0.65: the same protocol, from e1_success_restart50_s005_v0-3.csv
# (oscillators) and e1_success_restart50_d64.csv (its softmax resonator rows, D = 1024). Linear resonator (the resonator of
# Experiment 1 with the linear clean-up without -I, same puzzles, runs and restarts): e1_success_linres_restart50.csv and
# e1_success_linres_restart50_s005.csv. Attempt 1 of a restart run = one attempt. D = 1024 throughout; 100 puzzles x 4
# runs per point; error bars: 95% Wilson intervals.
E1SR_CSV = OUT / "e1_success_softmax_size_restart.csv"          # softmax (size), up to 10 attempts
E1LR_CSV = OUT / "e1_success_linear_restart.csv"                # linear clean-up, up to 10 attempts
R50_CSV = OUT / "e1_success_restart50.csv"                      # sparsity 0.4-0.7, up to 50 attempts
LIN_CSV = OUT / "e1_success_linres_restart50.csv"               # linear resonator, 0.1-0.7, up to 50 attempts
LIN_S005 = OUT / "e1_success_linres_restart50_s005.csv"         # linear resonator, 0.15-0.65, up to 50 attempts
OSC_S005 = [OUT / f"e1_success_restart50_s005_v{k}.csv" for k in range(4)]   # oscillators, 0.15-0.65, up to 50
D64_CSV = OUT / "e1_success_restart50_d64.csv"                  # its resonator rows: D = 1024, 0.15-0.65, up to 50
EXTRA = [0.45, 0.55, 0.65]                                      # in-between sparsities shown
ALL_S = sorted(SPARSITIES + EXTRA)
RES = {"hebbian": "Resonator (async., linear)", "softmax": "Resonator (async., softmax)"}


def size_e1_data():
    return [r for r in read_csv(E1_CSV) if r["solver"] not in E1S_SOLVERS] + read_csv(E1S_CSV)


def figure_data():
    """Rows for one attempt and for up to 50 attempts, and the three series of each clean-up."""
    rows_b = size_e1_data() + read_csv(E1SR_CSV) + read_csv(E1LR_CSV)       # one attempt, and up to 10 attempts
    lin = read_csv(LIN_CSV) + [r for r in read_csv(LIN_S005) if float(r["sparsity"]) in EXTRA]
    extra = [r for r in sum((read_csv(p) for p in OSC_S005), []) if float(r["sparsity"]) in EXTRA] \
        + [r for r in read_csv(D64_CSV) if float(r["sparsity"]) in EXTRA and r["solver"] == RES["softmax"] + " + restart"]
    assert not [r for r in extra if "$D=64$" in r["solver"]]
    one = rows_b + [dict(r, solver=RES["hebbian"], solved=str(int(r["attempt"] == "1"))) for r in lin] \
        + [dict(r, solver=r["solver"].replace(" + restart", ""), solved=str(int(r["attempt"] == "1"))) for r in extra]
    many = read_csv(R50_CSV) + lin + extra
    dash = (0, (4, 2))
    series = {}                                                  # coupling: [(legend, Experiment 1 name, style)]
    for c, (cname, color, marker) in SUM_COUPLINGS.items():
        cname = {"Hebbian": "linear"}.get(cname, cname)
        e1_shil = next(n for n, sp in SOLVERS.items() if sp.get("coupling") == c and sp.get("shil")
                       and sp.get("discrete_codebook") and sp.get("dim") is None)
        e1_base = next(n for n, sp in SOLVERS.items() if sp.get("coupling") == c and not sp.get("shil")
                       and sp.get("dim") is None)
        series[c] = [(f"{cname} + SHIL", e1_shil, dict(color=color, marker=marker, ls="-")),
                     (f"{cname}, no SHIL", e1_base, dict(color=color, marker=marker, mfc="white", ls=dash)),
                     ("Resonator", RES[c], dict(color=GREEN, marker="^", mfc="white", ls=dash))]
    # sparsities without 50-attempt runs: the 10-attempt runs, used only where they solved every run (then exact,
    # since more attempts cannot lower the rate)
    have = {(r["solver"], float(r["sparsity"])) for r in many}
    for c in series:
        for _, n, _ in series[c]:
            for s in SPARSITIES:
                if (n + " + restart", s) not in have:
                    r10 = rate_ci(rows_b, solver=n + " + restart", sparsity=s)
                    assert r10 is not None and r10[0] == 100, (n, s, r10)
                    many += [r for r in rows_b if r["solver"] == n + " + restart" and float(r["sparsity"]) == s]
    for rows, suffix in ((one, ""), (many, " + restart")):       # every point: 400 runs
        for c in series:
            for _, n, _ in series[c]:
                assert all(tally(rows, solver=n + suffix, sparsity=s)[2] == 400 for s in ALL_S), (n, suffix)
    return one, many, series


def legend_overlaps(ax, pad=0.02):
    """Points of the curves and error bars of ax that fall inside its legend box (+ pad inches), in data units."""
    fig = ax.figure
    box = ax.get_legend().get_window_extent(fig.canvas.get_renderer()).padded(pad * fig.dpi)
    hits = []
    for ln in ax.lines:
        xy = ln.get_transform().transform(np.column_stack(ln.get_data()))
        if ln.get_linestyle() not in ("None", "none", "", " ") and len(xy) > 1:      # the line between the points
            t = np.linspace(0, 1, 200)[:, None]
            xy = np.concatenate([a + t * (b - a) for a, b in zip(xy[:-1], xy[1:])])
        hits += [p for p in xy if box.contains(*p)]
    for col in ax.collections:                                     # error bars
        for seg in col.get_segments():
            xy = col.get_transform().transform(np.asarray(seg))
            t = np.linspace(0, 1, 50)[:, None]
            hits += [p for a, b in zip(xy[:-1], xy[1:]) for p in a + t * (b - a) if box.contains(*p)]
    return [tuple(np.round(ax.transData.inverted().transform(p), 3)) for p in hits[:3]], len(hits)


def sparsity_1x4(out=OUT, name="fig_sparsity_restart50_1x4", W=7.16):
    one, many, series = figure_data()
    left, right, gap, pair_gap, bottom, top = 0.42, 0.04, 0.1, 0.3, 0.6, 0.35
    pw = (W - left - right - 2 * gap - pair_gap) / 4
    H = bottom + pw + top
    xs = [left, left + pw + gap, left + 2 * pw + gap + pair_gap, left + 3 * pw + 2 * gap + pair_gap]
    lfs = float(os.environ.get("LEGFS", 7.5))
    rc = {"font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral"], "font.size": 9, "axes.labelsize": 9,
          "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": lfs,
          "legend.title_fontsize": lfs, "lines.linewidth": 1.3, "lines.markersize": 3.6, "axes.linewidth": 0.6,
          "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3}
    panels = [("hebbian", one, ""), ("hebbian", many, " + restart"), ("softmax", one, ""), ("softmax", many, " + restart")]
    titles = ("Without restarts", "With restarts") * 2
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(W, H))
        axes = [fig.add_axes([x / W, bottom / H, pw / W, pw / H]) for x in xs]
        for ax, (c, rows, suffix), title, tag in zip(axes, panels, titles, "abcd"):
            for (label, solver, style), dx in zip(series[c], np.linspace(-0.007, 0.007, 3)):
                rate = lambda x: rate_ci(rows, solver=solver + suffix, sparsity=x)
                plot_sweep(ax, ALL_S, rate, dx=dx, label=label, **style)
                print(f"({tag}) {label:18s} " + " ".join(f"{r[0]:5.1f}" for x in ALL_S for r in [rate(x)] if r))
            ax.set_xticks(SPARSITIES); ax.set_xticklabels([f"{x:g}" for x in SPARSITIES])
            ax.set_xticks([0.15, 0.25, 0.35, 0.45, 0.55, 0.65], minor=True)           # 0.05 steps: unlabelled
            ax.tick_params(axis="x", which="minor", length=1.8, width=0.5)
            ax.set_xlim(ALL_S[0] - 0.03, ALL_S[-1] + 0.03); ax.set_xlabel("Sparsity")
            ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20))
            ax.grid(True, color="0.85", lw=0.5, zorder=0); ax.set_axisbelow(True)
            ax.annotate(f"({tag})", xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -30),
                        textcoords="offset points", ha="center", va="top", fontsize=9)
            ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.02), borderaxespad=0, frameon=True, fancybox=False,
                      framealpha=1, edgecolor="0.8", handlelength=float(os.environ.get("HLEN", 1.8)),
                      handletextpad=0.4, labelspacing=0.25, borderpad=0.35, title=title, alignment="left")
        axes[0].set_ylabel("Success rate (%)")
        for ax in axes[1:]:
            ax.set_yticklabels([])
        for (k0, k1), cname in (((0, 1), "Linear clean-up"), ((2, 3), "Softmax clean-up")):
            fig.text((xs[k0] + xs[k1] + pw) / 2 / W, (bottom + pw + 0.06) / H, cname, ha="center", va="bottom",
                     fontsize=9)
        fig.canvas.draw()
        for ax, tag in zip(axes, "abcd"):
            b = ax.get_legend().get_window_extent()
            print(f"({tag}) legend {b.width / fig.dpi:.2f} x {b.height / fig.dpi:.2f} in; curve points inside "
                  f"(+0.02 in): {legend_overlaps(ax)}")
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"saved {out / name}.pdf ({W} x {H:.2f} in before cropping)")


import os
sparsity_1x4(OUT)
