"""Animated GIFs of the Killer Sudoku solver of Fig. 9(c), one frame per update of a cell: killer_confidence_fixing.solve
with D = 10,000, codebook seed 0, restarts up to 2500 iterations, and the support threshold of the paper, 0.5 (the
stored runs of Fig. 9(c), ../3_killer_sudoku/results/killer_cf_100.csv, used the code's default 0.1).

  (1) difficulty 1, puzzle 94 (the puzzle of Figs. 2 and 4): support-based deduction alone solves it;
  (2) difficulty 10, puzzle 81: deduction stalls with 79 of 81 cells undecided, and the resonator with
      confidence-guided filling (CF) and restarts (RS) solves it in its second attempt.

Frames: deduction, one per cell whose candidates a cage removes (with the support of each candidate, Eq. (21)), one per
application of the row, column and block rules; resonator, one per update of a cell (with its probabilities), one per
fill and the deduction after it. The solver is traced, not reimplemented: Tracer.cascade, Tracer.unit_pass and
Tracer.solve are copies of the notebook's cascade and unit_pass and of killer_confidence_fixing.solve with records
added (same operations in the same order, same random numbers), and every traced run is checked against
killer_confidence_fixing.solve. Run with the conda env "sudoku":

  python animate_killer.py            # output/killer_deduction_d1_p94.gif, output/killer_cf_rs_d10_p81.gif
  python animate_killer.py --count    # frame counts only
"""
import io, os, sys, textwrap
import numpy as np
import torch, torchhd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "3_killer_sudoku"))
import killer_confidence_fixing as K  # noqa: E402

NS = K.NS
UNITS, PEERS, name = NS["UNITS"], NS["PEERS"], NS["name"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
D, SEED, ITERS, TOTAL, BETA, THRESHOLD, EPS = K.DIM, 0, K.ITERS, 2500, K.BETA, 0.5, 0.12   # threshold of the paper
DUR = dict(intro=2500, rule45=3500, support=70, naked=50, hidden=70, stall=3500, start=3500, res=30, iter=600,
           fill=2200, fill_done=1200, contradiction=2500, solved=3500)
SLOW = dict(support=(3, 1500), naked=(2, 1000), hidden=(2, 1200), res=(3, 700))    # the first n frames of a kind: slower
BLUE, ORANGE, RED, YELLOW, SHADE, GREEN = "#0072B2", "#D55E00", "#C0392B", "#FBE6A2", "#CFE2F3", "#D5EFD8"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral"],
                     "mathtext.fontset": "stix"})


def decided(cand):
    return set(np.flatnonzero(cand.sum(1) == 1).tolist())


def unit_name(u):
    return ("row", "column", "block")[u // 9] + f" {u % 9 + 1}"


class Tracer:
    def __init__(self, sd, decoded, cons):
        self.sd, self.decoded, self.cons, self.frames = sd, decoded, cons, []
        self.guess, self.conf, self.cf = np.zeros(81, int), np.zeros(81), {}
        self.ctx = {}

    def add(self, cand, kind, step, **kw):
        seen = sum(fr["kind"] == kind for fr in self.frames)
        dur = SLOW[kind][1] if kind in SLOW and seen < SLOW[kind][0] else DUR[kind]
        self.frames.append(dict(cand=cand.copy(), kind=kind, step=step, dur=dur, guess=self.guess.copy(),
                                conf=self.conf.copy(), cf=dict(self.cf), ctx=dict(self.ctx), **kw))

    def con_text(self, k):
        cells, s, _ = self.cons[k]
        what = "cage" if k < len(self.sd.cages) else "new cage from the 45 rule"
        where = " + ".join(map(name, cells)) if len(cells) <= 3 else f"its {len(cells)} cells"
        return f"{what} {where} = {s}" if len(cells) <= 3 else f"{what} of {len(cells)} cells with sum {s}"

    # ------------------------------------------------------------------ copies of the solver, with records
    def unit_pass(self, state):
        """NS['unit_pass'] with a record per application of a rule."""
        V, X, cand = state["V"], state["X"], state["cand"]
        Dv = V.shape[-1]
        changed = True
        while changed:
            changed = False
            for c in range(81):                                       # a fixed digit leaves its peers
                if cand[c].sum() == 1:
                    d = int(cand[c].argmax())
                    hit = []
                    for o in PEERS[c]:
                        if cand[o, d]:
                            NS["remove"](state, o, d)
                            changed = True
                            hit.append(o)
                    if hit:
                        self.add(cand, "naked", f"{name(c)} = {d + 1} is decided, so {d + 1} is removed from "
                                 f"{len(hit)} other cell{'s' * (len(hit) != 1)} of its row, column and block.",
                                 cell=c, removed={o: [d] for o in hit}, area=[], source=c)
            for ui, u in enumerate(UNITS.tolist()):                   # a digit with one place left in a unit
                count = (X[u].sum(0) @ V.conj().T).real / Dv
                for d in range(9):
                    if round(count[d].item()) == 1:
                        where = [c for c in u if (X[c] @ V[d].conj()).real.item() / Dv > 0.5]
                        if len(where) == 1 and cand[where[0]].sum() > 1:
                            removed = []
                            for e in np.flatnonzero(cand[where[0]]):
                                if e != d:
                                    NS["remove"](state, where[0], e)
                                    removed.append(int(e))
                            changed = True
                            self.add(cand, "hidden", f"In {unit_name(ui)}, only {name(where[0])} can still take "
                                     f"{d + 1} (count {count[d].item():.2f}), so it is set to {d + 1}.",
                                     cell=where[0], removed={where[0]: removed}, area=u)
            if (cand.sum(1) == 0).any():
                return False
        return True

    def cascade(self, state, targets, max_rounds=100):
        """NS['cascade'] with a record per cell whose candidates a cage removes. Returns the status."""
        cand = state["cand"]
        for rnd in range(1, max_rounds + 1):
            self.ctx["round"] = rnd
            before = cand.sum()
            for k, ((cells, _, combos), T) in enumerate(zip(self.cons, targets)):
                open_cells = [c for c in cells if cand[c].sum() > 1]
                asked = [c for c in open_cells if NS["cross_terms"](state, combos, cells, c) <= NS["capacity"](D, EPS)]
                for c in asked:
                    sup = NS["support"](state, T, cells, c)
                    had = cand[c].copy()
                    removed = []
                    for d in np.flatnonzero(cand[c]):
                        if sup[d] < THRESHOLD:
                            NS["remove"](state, c, d)
                            removed.append(int(d))
                    if removed:
                        self.add(cand, "support", f"Support of each candidate of {name(c)} from the "
                                 f"{self.con_text(k)}: candidates with support below {THRESHOLD:g} (dashed line) are "
                                 f"removed.",
                                 cell=c, removed={c: removed}, area=cells, bars=sup.numpy().copy(), had=had)
                    if not cand[c].any():
                        self.ctx["red"] = [c]
                        return "contradiction"
            if not self.unit_pass(state):
                self.ctx["red"] = np.flatnonzero(cand.sum(1) == 0).tolist()
                return "contradiction"
            if (cand.sum(1) == 1).all():
                return "solved"
            if cand.sum() == before:
                return "stuck"
        return "stuck"

    def solve(self, fixing=True):
        """killer_confidence_fixing.solve with records."""
        sd, decoded, cons = self.sd, self.decoded, self.cons
        V = NS["make_codebook"](D, SEED)
        cascade_targets = [NS["target"](V, combos) for _, _, combos in cons]
        self.ctx = dict(phase="deduction")
        self.add(np.ones((81, 9), bool), "intro", "The puzzle: no givens, only the cage sums. Every cell starts with "
                 "the candidates 1 to 9.")
        stalled = NS["init_state"](V, decoded)
        n_extra = len(cons) - len(sd.cages)
        self.add(stalled["cand"], "rule45", f"45 rule: every row, column and block sums to 45. It decodes "
                 f"{len(decoded)} cell{'s' * (len(decoded) != 1)} and adds {n_extra} new cages (not drawn). "
                 f"Support-based deduction then goes through every cage, cell by cell.", new=sorted(decoded))
        status = self.cascade(stalled, cascade_targets)
        sparsity = round(float((stalled["cand"].sum(1) > 1).mean()), 4)
        if status != "stuck":
            ok = status == "solved" and sd.check((stalled["cand"].argmax(1) + 1).reshape(9, 9))
            self.add(stalled["cand"], "solved", "Solved by support-based deduction alone, without a single guess." if ok
                     else "Not solved.")
            return dict(sparsity=sparsity, cascade_only=int(ok), first_solved=int(ok), solved=int(ok), iterations=0,
                        attempts=0, fixes=0)
        n_open = int((stalled["cand"].sum(1) > 1).sum())
        self.add(stalled["cand"], "stall", f"Support-based deduction stalls: in a whole round, no support falls below "
                 f"{THRESHOLD:g} and no rule applies. {n_open} of the 81 cells still have more than one candidate.")

        C = V.as_subclass(torchhd.FHRRTensor)
        g = torch.Generator().manual_seed(SEED)
        used = attempts = fixes = 0
        first = None
        while used < TOTAL:
            attempts += 1
            state = {"V": V, "cand": stalled["cand"].copy(), "X": stalled["X"].clone()}
            open_cells, digit, units, targets = K.resonator_units(sd, state["cand"], cons, C)
            X = torchhd.FHRRTensor.random(81, D, generator=g)
            P = torch.zeros(81, 9)
            prev, status, rebuild = None, "unsolved", True
            self.guess[:], self.conf[:], self.cf = 0, 0.0, {}
            self.ctx = dict(phase="resonator", attempt=attempts, used=used)
            self.add(state["cand"], "start",
                     ("The resonator starts where deduction stalled. Every open cell starts from a random "
                      "hypervector; rows, columns, blocks, cages and new cages are its constraints." if attempts == 1
                      else f"Restart (attempt {attempts}): back to where deduction stalled, with new random "
                           f"hypervectors for the open cells and the same codebook."))
            for it in range(1, min(ITERS, TOTAL - used) + 1):
                self.ctx.update(it=it, used=used + it)
                if rebuild:
                    cell_units = {c: [k for k, cells in enumerate(units) if c in cells] for c in open_cells}
                    others = {(c, k): [o for o in units[k] if o != c] for c in open_cells for k in cell_units[c]}
                    mask = torch.as_tensor(state["cand"])
                    rebuild = False
                order = torch.randperm(len(open_cells), generator=g).tolist()
                for pos, idx in enumerate(order, 1):
                    c = open_cells[idx]
                    msgs = [torchhd.bind(targets[k], torchhd.multibind(X[others[c, k]]).inverse())
                            if others[c, k] else targets[k] for k in cell_units[c]]
                    residual = torchhd.normalize(torchhd.multibundle(torch.stack(msgs)))
                    similarity = torchhd.cosine_similarity(residual, C).real.float()
                    P[c] = torch.softmax((BETA * similarity).masked_fill(~mask[c], float("-inf")), dim=0)
                    X[c] = torchhd.normalize(torchhd.multibundle(C * P[c].unsqueeze(1)))
                    self.guess[c], self.conf[c] = int(P[c].argmax()) + 1, float(P[c].max())
                    self.add(state["cand"], "res", f"Iteration {it}, update {pos} of {len(order)}: {name(c)} unbinds "
                             f"the other cells of its {len(cell_units[c])} constraints and cleans up the result.",
                             cell=c, bars=P[c].numpy().copy(), had=state["cand"][c].copy())
                best = P.argmax(dim=1)
                grid = digit.copy()
                grid[open_cells] = best[open_cells].numpy() + 1
                if sd.check(grid.reshape(9, 9)):
                    status = "solved"
                elif fixing and prev is not None:
                    stable = [c for c in open_cells if best[c] == prev[c]]
                    if stable:
                        c = max(stable, key=lambda c: float(P[c].max()))
                        d = int(best[c])
                        before = state["cand"].copy()
                        bars = P[c].numpy().copy()
                        for e in np.flatnonzero(state["cand"][c]):
                            if e != d:
                                NS["remove"](state, c, e)
                        fixes += 1
                        self.cf[c] = d + 1
                        self.add(state["cand"], "fill", f"End of iteration {it}: {len(stable)} cells kept their most "
                                 f"probable number. The most confident of them is filled: {name(c)} = {d + 1} "
                                 f"(probability {bars[d]:.2f}). Deduction runs again.", cell=c, bars=bars,
                                 had=before[c], fill=True)
                        self.ctx["red"] = []
                        st = self.cascade(state, cascade_targets)
                        self.ctx.pop("round", None)
                        cause = None
                        if st == "contradiction":
                            status, cause = "contradiction", "a cell has no candidate left"
                        elif st == "solved":
                            ok = sd.check((state["cand"].argmax(1) + 1).reshape(9, 9))
                            status, cause = ("solved", None) if ok else ("contradiction", "the grid breaks a rule")
                        else:
                            built = K.resonator_units(sd, state["cand"], cons, C)
                            if built is None:
                                status, cause = "contradiction", "a cage has no combination of numbers left"
                            else:
                                open_cells, digit, units, targets = built
                                rebuild = True
                        newly = sorted(decided(state["cand"]) - decided(before) - {c})
                        if status != "solved":
                            self.add(state["cand"], "fill_done", f"Deduction after the fill decided {len(newly)} "
                                     f"more cell{'s' * (len(newly) != 1)}.", new=newly)
                        if status == "contradiction":
                            self.add(state["cand"], "contradiction", f"Contradiction: {cause}. The attempt ends.",
                                     red=self.ctx.get("red", []))
                    else:
                        self.add(state["cand"], "iter", f"End of iteration {it}: no cell kept its most probable "
                                 f"number, so no cell is filled.")
                else:
                    self.add(state["cand"], "iter", f"End of iteration {it}: the first iteration, so no cell is "
                             f"filled yet (a cell is filled only if its most probable number did not change).")
                prev = best
                if status != "unsolved":
                    break
            used += it
            if first is None:
                first = status == "solved"
            if status == "solved":
                final = state["cand"].copy()
                if not (final.sum(1) == 1).all():                 # solved by the read-out of the resonator
                    final = np.zeros((81, 9), bool)
                    final[np.arange(81), grid - 1] = True
                self.ctx["used"] = used
                self.add(final, "solved", f"Solved in attempt {attempts}, after {used} resonator iterations in "
                         f"total and {fixes} cells filled by confidence.")
                break
        return dict(sparsity=sparsity, cascade_only=0, first_solved=int(first), solved=int(status == "solved"),
                    iterations=used, attempts=attempts, fixes=fixes)


# ------------------------------------------------------------------------------------------------------- rendering
def cage_lines(cells):
    """Dashed, inset outline of a cage: segments ((x0, y0), (x1, y1)) in cell units (x = column, y = row)."""
    m, S = 0.09, set(int(x) for x in cells)
    inn = lambda r, c: 0 <= r < 9 and 0 <= c < 9 and 9 * r + c in S
    segs = []
    for cell in S:
        r, c = divmod(cell, 9)
        if not inn(r - 1, c):
            x0 = c + m if not inn(r, c - 1) else (c - m if inn(r - 1, c - 1) else c)
            x1 = c + 1 - m if not inn(r, c + 1) else (c + 1 + m if inn(r - 1, c + 1) else c + 1)
            segs.append(((x0, r + m), (x1, r + m)))
        if not inn(r + 1, c):
            x0 = c + m if not inn(r, c - 1) else (c - m if inn(r + 1, c - 1) else c)
            x1 = c + 1 - m if not inn(r, c + 1) else (c + 1 + m if inn(r + 1, c + 1) else c + 1)
            segs.append(((x0, r + 1 - m), (x1, r + 1 - m)))
        if not inn(r, c - 1):
            y0 = r + m if not inn(r - 1, c) else (r - m if inn(r - 1, c - 1) else r)
            y1 = r + 1 - m if not inn(r + 1, c) else (r + 1 + m if inn(r + 1, c - 1) else r + 1)
            segs.append(((c + m, y0), (c + m, y1)))
        if not inn(r, c + 1):
            y0 = r + m if not inn(r - 1, c) else (r - m if inn(r - 1, c + 1) else r)
            y1 = r + 1 - m if not inn(r + 1, c) else (r + 1 + m if inn(r + 1, c + 1) else r + 1)
            segs.append(((c + 1 - m, y0), (c + 1 - m, y1)))
    return segs


LEGEND = [("digit", "decided"), ("cand", "candidates left"), ("removed", "removed in this step"),
          ("new", "decided in this step"), ("area", "constraint used"), ("guess", "resonator's most probable number"),
          ("cf", "filled by confidence"), ("red", "contradiction")]


def render(fr, sd, head, sub, legend_kinds):
    cand = fr["cand"]
    n = cand.sum(1)
    cf, guess, conf = fr["cf"], fr["guess"], fr["conf"]
    removed, area = fr.get("removed", {}), set(int(x) for x in fr.get("area", []))
    cell, red = fr.get("cell"), set(fr.get("red", []))
    new = set(fr.get("new", []))
    if cell is not None and fr["kind"] in ("support", "hidden") and n[cell] == 1:
        new.add(cell)                                             # decided by this update
    if fr["kind"] == "naked":
        new |= {o for o in removed if n[o] == 1}
    fig = plt.figure(figsize=(9.6, 5.6), dpi=100)
    ax = fig.add_axes([0.012, 0.025, 0.535, 0.95])
    for c9 in range(81):
        r, c = divmod(c9, 9)
        if c9 in red:
            bg, a = "#F4C2BC", 1.0
        elif c9 in new or (fr.get("fill") and c9 == cell) or c9 == fr.get("source"):
            bg, a = YELLOW, 1.0
        elif c9 in area:
            bg, a = GREEN, 1.0
        elif n[c9] > 1:
            bg, a = SHADE, 0.25 + 0.75 * (n[c9] - 1) / 8
        else:
            bg, a = "white", 1.0
        ax.add_patch(Rectangle((c, r), 1, 1, facecolor=bg, alpha=a, lw=0, zorder=0))
        if c9 == cell:
            ax.add_patch(Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, fill=False, lw=2.6, zorder=8,
                                   ec=ORANGE if fr.get("fill") else (BLUE if fr["kind"] == "res" else "black")))
        if c9 in red:
            ax.add_patch(Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, fill=False, ec=RED, lw=2.2, zorder=8))
        if n[c9] == 1:
            d = int(cand[c9].argmax()) + 1
            ax.text(c + 0.5, r + 0.58, str(d), ha="center", va="center", fontsize=19, zorder=5,
                    color=ORANGE if c9 in cf else "black", fontweight="bold" if c9 in cf else "normal")
        elif guess[c9] and fr["ctx"].get("phase") == "resonator":
            ax.text(c + 0.5, r + 0.58, str(guess[c9]), ha="center", va="center", fontsize=19, color=BLUE,
                    alpha=float(np.clip(conf[c9], 0.2, 1.0)), zorder=5)
        else:
            show = set(np.flatnonzero(cand[c9]).tolist())
            gone = set(removed.get(c9, []))
            for d in sorted(show | gone):
                ax.text(c + 0.3 + 0.24 * (d % 3), r + 0.34 + 0.25 * (d // 3), str(d + 1), ha="center",
                        va="center", fontsize=6.6, zorder=5, color=RED if d in gone else "0.3",
                        fontweight="bold" if d in gone else "normal")
    for i in range(10):
        lw = 2.0 if i % 3 == 0 else 0.5
        ax.plot([0, 9], [i, i], color="black", lw=lw, zorder=6, solid_capstyle="projecting")
        ax.plot([i, i], [0, 9], color="black", lw=lw, zorder=6, solid_capstyle="projecting")
    for cells, s in zip(sd.cages, sd.cage_sums):
        for (x0, y0), (x1, y1) in cage_lines(cells):
            ax.plot([x0, x1], [y0, y1], color="0.25", lw=0.7, ls=(0, (2.2, 1.6)), zorder=3)
        r, c = divmod(min(int(x) for x in cells), 9)
        ax.text(c + 0.06, r + 0.05, str(int(s)), ha="left", va="top", fontsize=7, zorder=7,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
    ax.set_xlim(-0.03, 9.03)
    ax.set_ylim(9.03, -0.03)
    ax.set_aspect("equal")
    ax.axis("off")
    # side panel: title, step, bars, state, legend
    x0, y = 0.57, 0.965
    for line in [w for part in head.split("\n") for w in textwrap.wrap(part, 56)]:
        fig.text(x0, y, line, fontsize=12, fontweight="bold", va="top")
        y -= 0.045
    fig.text(x0, y, sub, fontsize=9, color="0.35", va="top")
    y -= 0.06
    ctx = fr["ctx"]
    where = (f"Support-based deduction, round {ctx['round']}" if ctx.get("phase") == "deduction" and "round" in ctx else
             f"Resonator, attempt {ctx['attempt']}" + (f", iteration {ctx['it']}" if "it" in ctx else "")
             + (f": deduction after the fill, round {ctx['round']}" if "round" in ctx else "")
             if ctx.get("phase") == "resonator" else "")
    if where and fr["kind"] not in ("intro", "rule45", "stall", "start", "solved"):
        fig.text(x0, y, where, fontsize=10, color=BLUE if ctx.get("phase") == "resonator" else "0.15",
                 fontweight="bold", va="top")
        y -= 0.042
    for line in textwrap.wrap(fr["step"], 60):
        fig.text(x0, y, line, fontsize=10, va="top")
        y -= 0.039
    if "bars" in fr:
        bx = fig.add_axes([x0 + 0.035, 0.405, 0.37, 0.17])
        had, v = fr["had"], fr["bars"]
        gone = set(removed.get(cell, []))
        ds = np.flatnonzero(had)
        if fr["kind"] == "support":
            cols = [RED if d in gone else BLUE for d in ds]
            bx.bar(ds + 1, v[ds], color=cols, width=0.62)
            top = max(1.0, float(v[ds].max()))
            bot = min(0.0, float(v[ds].min()))
            bx.axhline(THRESHOLD, color="0.3", lw=0.8, ls="--")
            bx.set_ylim(bot - 0.08 * (top - bot), top * 1.32)
            for d in ds:
                bx.text(d + 1, max(v[d], 0) + 0.04 * (top - bot), f"{v[d]:.2f}", ha="center", va="bottom", fontsize=6.5,
                        color=RED if d in gone else "0.15")
            bx.set_ylabel("support", fontsize=8)
        else:
            best = int(np.argmax(v))
            bx.bar(ds + 1, v[ds], color=[ORANGE if fr.get("fill") and d == best else BLUE for d in ds],
                   alpha=1.0, width=0.62)
            for d in ds:
                bx.text(d + 1, v[d] + 0.03, f"{v[d]:.2f}", ha="center", va="bottom", fontsize=6.5, color="0.15")
            bx.set_ylim(0, 1.18)
            bx.set_ylabel("probability", fontsize=8)
        bx.set_xlim(0.4, 9.6)
        bx.set_xticks(range(1, 10))
        bx.tick_params(labelsize=7, length=2)
        for side in ("top", "right"):
            bx.spines[side].set_visible(False)
        bx.set_xlabel(f"candidate number of {name(cell)}", fontsize=8, labelpad=1)
    space = np.log10(np.maximum(n, 1)).sum()
    state = [f"Decided cells: {int((n == 1).sum())} / 81", (f"Search space: $10^{{{space:.1f}}}$" if space > 0
                                                            else "Search space: 1")]
    if ctx.get("phase") == "resonator":
        state.append(f"Cells filled by confidence (attempt {ctx['attempt']}): {len(cf)}")
    fig.text(x0, 0.305, "     ".join(state[:2]), fontsize=9.5, va="top")
    if len(state) > 2:
        fig.text(x0, 0.265, state[2], fontsize=9.5, va="top")
    items = [it for it in LEGEND if it[0] in legend_kinds]
    for i, (kind, label) in enumerate(items):
        col, row = i % 2, i // 2
        lx, ly = x0 + 0.215 * col, 0.19 - 0.04 * row
        if kind in ("digit", "guess", "cf"):
            fig.text(lx + 0.007, ly, "5", fontsize=10.5, va="center", ha="center",
                     color={"digit": "black", "guess": BLUE, "cf": ORANGE}[kind],
                     fontweight="bold" if kind == "cf" else "normal")
        elif kind in ("cand", "removed"):
            fig.text(lx + 0.007, ly, "2 5", fontsize=6.5, va="center", ha="center",
                     color="0.3" if kind == "cand" else RED, fontweight="bold" if kind == "removed" else "normal")
        else:
            colr, ec = {"new": (YELLOW, "0.6"), "red": ("#F4C2BC", RED), "area": (GREEN, "0.6")}[kind]
            fig.patches.append(Rectangle((lx - 0.003, ly - 0.012), 0.02, 0.025, transform=fig.transFigure,
                                         facecolor=colr, edgecolor=ec, lw=0.8))
        fig.text(lx + 0.027, ly, label, fontsize=8.3, va="center")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def write_gif(frames, sd, head, sub, legend_kinds, path):
    # One palette for all frames (from sample frames of every kind): unchanged pixels then keep their exact color, so
    # the GIF stores only the region that changed, and a color looks the same in every frame.
    picks = sorted({0, len(frames) - 1} | {i for k in ("support", "naked", "hidden", "res", "fill", "contradiction")
                                           for i in [next((j for j, f in enumerate(frames) if f["kind"] == k), 0)]})
    samples = [render(frames[i], sd, head, sub, legend_kinds) for i in picks]
    sheet = Image.new("RGB", (samples[0].width, samples[0].height * len(samples)))
    for j, im in enumerate(samples):
        sheet.paste(im, (0, im.height * j))
    pal = sheet.quantize(colors=254, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    p = pal.getpalette()[:254 * 3]
    for i in range(0, len(p), 3):                  # Pillow's palette lookup is approximate: make near-white entries
        if min(p[i:i + 3]) >= 246:                 # exactly white and near-black ones exactly black
            p[i:i + 3] = [255, 255, 255]
        elif max(p[i:i + 3]) <= 9:
            p[i:i + 3] = [0, 0, 0]
    pal.putpalette(p + [255, 255, 255, 0, 0, 0])
    imgs = []
    for k, fr in enumerate(frames):
        imgs.append(render(fr, sd, head, sub, legend_kinds).quantize(palette=pal, dither=Image.Dither.NONE))
        if k % 100 == 0:
            print(f"  rendered {k}/{len(frames)}", flush=True)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=[fr["dur"] for fr in frames], loop=0,
                 optimize=False, disposal=1)
    print(f"saved {path}: {len(frames)} frames, {sum(fr['dur'] for fr in frames) / 1000:.0f} s, "
          f"{os.path.getsize(path) / 1e6:.1f} MB", flush=True)


CASES = [
    (94, "Difficulty 1: support-based deduction alone\nsolves the puzzle",
     ("digit", "cand", "removed", "new", "area"), "killer_deduction_d1_p94.gif"),
    (81, "Difficulty 10: deduction stalls, but the resonator\nwith confidence-guided filling and restarts solves it",
     ("digit", "cand", "removed", "new", "area", "guess", "cf", "red"), "killer_cf_rs_d10_p81.gif"),
]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for number, head, legend_kinds, fname in CASES:
        sd = K.load_puzzle(number)
        decoded, extra = NS["derive"](sd)
        cons = NS["constraints"](sd, extra)
        tr = Tracer(sd, decoded, cons)
        r = tr.solve()
        ref = K.solve(sd, decoded, cons, D, SEED, total=TOTAL, threshold=THRESHOLD)
        assert r == ref, (r, ref)                                 # the trace is the paper's run
        kinds = {}
        for fr in tr.frames:
            kinds[fr["kind"]] = kinds.get(fr["kind"], 0) + 1
        print(f"puzzle {number}: {r} (identical to killer_confidence_fixing.solve); {len(tr.frames)} frames {kinds}, "
              f"{sum(fr['dur'] for fr in tr.frames) / 1000:.0f} s", flush=True)
        if "--count" not in sys.argv:
            write_gif(tr.frames, sd, head, f"Puzzle {number} of Daily Killer Sudoku, no givens, D = 10,000",
                      legend_kinds, os.path.join(OUT, fname))
