def combined_example(out=OUT, name="fig_shil_noshil_example", order=("shil", "foam"), clear=None, n_phases=16,
                     n_cells=16):
    """The two example rows in one figure, top and bottom: panels (a)-(e) on the top row, (f)-(j) on the bottom row.
    The phase panel shows n_phases of the D phases of the cell, evenly spaced in j; the similarity panel shows
    n_cells of the blank cells, evenly spaced, starting with the cell of the phase panel. Both rows have the same time
    axis, so only the bottom row is labelled "Time t". The rows are set `clear` inches apart, from the lowest text of
    the top row to the highest text of the bottom row (None: the clearance of the earlier version, in which the top
    row was labelled "Time t" and the rows were 0.62 in apart)."""
    seed, rs = fig6_data()
    row_h, bottom, top = 0.18 * 7.3, 0.36, 0.52

    def build(gap, label_top=False, verbose=False):
        H = bottom + 2 * row_h + gap + top
        fig = plt.figure(figsize=(7.16, H))
        row_axes = []
        for i_row, key in enumerate(order):
            r, before = rs[key], set(fig.axes)
            tags = "abcdefghij"[5 * i_row: 5 * i_row + 5]                 # (a)-(e), then (f)-(j)
            y_top = H - top - i_row * (row_h + gap)
            gs = GridSpec(1, 7, figure=fig, width_ratios=[1, 1, 1, 0.3, 1.45, 0.42, 1.45], wspace=0.1, left=0.03,
                          right=0.94, top=y_top / H, bottom=(y_top - row_h) / H)
            idx = fig6_times(r)
            for k, i in enumerate(idx):
                ax = fig.add_subplot(gs[k]); draw_grid(ax, r, i)
                ax.set_title(f"({tags[k]}) $t={r['ts'][i]:g}$, {r['wrong'][i]} wrong", fontsize=7.5)
            cells = np.linspace(0, len(r["p"]["blank"]), n_cells, endpoint=False).astype(int)
            r_cells = dict(r, p=dict(r["p"], blank=r["p"]["blank"][cells]))
            ax_sim = fig.add_subplot(gs[4]); panel_similarity(ax_sim, r_cells, idx, names=tags[:3])
            ax_sim.set_title(f"({tags[3]})", loc="left", fontsize=8, pad=11)
            sel = np.linspace(0, r["phi_sel"].shape[1], n_phases, endpoint=False).astype(int)
            ax = fig.add_subplot(gs[6]); panel_phases(ax, dict(r, phi_sel=r["phi_sel"][:, sel]), idx, names=tags[:3])
            ax.set_title(f"({tags[4]})", loc="left", fontsize=8, pad=11)
            for ln in ax.lines:                                            # locking phases 2 pi q / Q: thicker
                y = ln.get_ydata()
                if ln.get_linestyle() == ":" and len(y) == 2 and y[0] == y[1]:
                    ln.set(lw=1.8, color="0.75", ls="-", zorder=1)   # solid grey, behind the phases
            if i_row < len(order) - 1 and not label_top:                   # same time axis as the row below
                ax_sim.set_xlabel(""); ax.set_xlabel("")
            row_axes.append([a for a in fig.axes if a not in before])
            if verbose:
                print(key, "run", r["run"], "grids at t =", [float(r["ts"][i]) for i in idx],
                      "wrong", [int(r["wrong"][i]) for i in idx], "phases j =", sel.tolist(), "cells",
                      r["p"]["blank"][cells].tolist(), "of", r["phi_sel"].shape)
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        lo = min(a.get_tightbbox(rend).y0 for a in row_axes[0])            # lowest text of the top row
        hi = max(a.get_tightbbox(rend).y1 for a in row_axes[1])            # highest text of the bottom row
        return fig, (lo - hi) / fig.dpi

    with plt.rc_context({"font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral"]}):
        fig, c_old = build(0.62, label_top=True); plt.close(fig)         # the earlier version
        fig, c0 = build(0.62); plt.close(fig)
        target = c_old if clear is None else clear
        gap = 0.62 - (c0 - target)                                         # the clearance is linear in the gap
        fig, c = build(gap, verbose=True)
        print(f"clearance between the rows: earlier version {c_old:.3f} in (gap 0.62 in); now {c:.3f} in "
              f"(gap {gap:.3f} in)")
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("puzzle seed", seed, "saved", out / name)

combined_example()
