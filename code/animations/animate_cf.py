"""Animated GIF: the resonator network without and with confidence fixing (CF), side by side, on one 9x9 Sudoku.

Both are confidence_fixing.solve (D = 10,000, beta = 2, asynchronous soft updates, candidate masking, at most 50
iterations per attempt), first attempt, with the solver seed = puzzle seed as in the ablation (Fig. 6, ../1_resonator_network/ablation.ipynb):
the same codebook and the same random initial estimates, so the first iteration is the same on both sides.
  left   without CF; in the ablation all 50 attempts (2,500 iterations) of this puzzle fail; the first is shown
  right  with CF: after every iteration from the second on, the most confident stable blank cell (same most likely
         digit as after the iteration before) is fixed to that digit, and the digit leaves the candidates of its
         row, column and box; solved in this one attempt
Default: sparsity 0.7, puzzle seed 445 (57 blank cells; CF solves it in 25 iterations, as in the ablation's run data).

  python animate_cf.py                     # -> output/resonator_cf_s07_seed445.gif
  python animate_cf.py --seed 630
"""
import argparse, io, os, sys
import numpy as np
import torch, torchhd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "common"), os.path.join(HERE, "..", "1_resonator_network")]
from sudoku_init import make_puzzle                 # noqa: E402
import confidence_fixing as cf                      # noqa: E402
from animate_resonator import conflicts, BLUE, RED, GIVEN_BG, GRAY   # noqa: E402

FIXED_BG, NEW_EDGE, GREEN = "#d6e4f5", "#f08c00", "#2e7d32"


def trace_attempt(sd, D, seed, fixing, beta=cf.BETA, iters=cf.ITERS):
    """First attempt of confidence_fixing.solve(sd, D, seed, fixing): the same random draws in the same order.
    Returns (frames, status); a frame (after every iteration, and before the first) is
    (digits (81,), confidence (81,), fixed cells (81,) bool, cell fixed in this iteration or None)."""
    torch.set_num_threads(1)
    n = sd.n
    torch.manual_seed(seed)
    codebook = cf.make_codebook(n, D)
    targets = torch.stack([cf.unit_target(sd, codebook, k) for k in range(3 * n)])
    puz = torch.as_tensor(sd.puzzle.ravel())
    blank = puz == 0
    blank_cells = sd.blank_cells.tolist()
    cell_units = sd.cell_units
    others = {(c, k): [o for o in sd.units[k].tolist() if blank[o] and o != c]
              for c in blank_cells for k in cell_units[c]}
    peers = {c: sorted({o for k in cell_units[c] for o in sd.units[k].tolist() if blank[o] and o != c})
             for c in blank_cells}
    cand = torch.zeros(n * n, n, dtype=torch.bool)
    for c in blank_cells:
        ok = set(range(1, n + 1))
        for k in cell_units[c]:
            ok &= set(sd.unit_missing[k])
        cand[c, torch.tensor(sorted(ok)) - 1] = True

    g = torch.Generator().manual_seed(seed)
    open_cells = list(blank_cells)
    fixed = np.zeros(n * n, bool)
    X = codebook[puz.clamp(min=1) - 1].clone()
    X[blank] = torchhd.FHRRTensor.random(len(blank_cells), D)
    P = torch.zeros(n * n, n)
    for c in blank_cells:                            # what the random initial estimates decode to (display only)
        sim = torchhd.cosine_similarity(X[c], codebook).real.float()
        P[c] = torch.softmax((beta * sim).masked_fill(~cand[c], float("-inf")), dim=0)

    def frame(new):
        digits = puz.clone()
        digits[blank] = P[blank].argmax(1) + 1
        conf = P.max(1).values.clone()
        conf[~blank] = 1.0
        return digits.numpy().copy(), conf.numpy().copy(), fixed.copy(), new

    frames, prev, status = [frame(None)], None, "unsolved"
    for it in range(1, iters + 1):
        for idx in torch.randperm(len(open_cells), generator=g).tolist():
            c = open_cells[idx]
            msgs = [torchhd.bind(targets[k], torchhd.multibind(X[others[c, k]]).inverse())
                    if others[c, k] else targets[k] for k in cell_units[c]]
            res = torchhd.normalize(torchhd.multibundle(torch.stack(msgs)))
            sim = torchhd.cosine_similarity(res, codebook).real.float()
            P[c] = torch.softmax((beta * sim).masked_fill(~cand[c], float("-inf")), dim=0)
            X[c] = torchhd.normalize(torchhd.multibundle(codebook * P[c].unsqueeze(1)))
        best = P.argmax(dim=1)
        grid = puz.clone()
        grid[blank] = best[blank] + 1
        new = None
        if sd.check(grid.reshape(n, n).numpy()):
            status = "solved"
        elif fixing and prev is not None:
            stable = [c for c in open_cells if best[c] == prev[c]]
            if stable:
                c = max(stable, key=lambda c: float(P[c].max()))
                d = int(best[c])
                X[c] = codebook[d]
                open_cells.remove(c)
                cand[peers[c], d] = False
                fixed[c], new = True, c
                if any(not cand[o].any() for o in open_cells):
                    status = "contradiction"
        prev = best
        frames.append(frame(new))
        if status != "unsolved":
            break
    print(f"  {'with' if fixing else 'without'} CF: {status} after {len(frames) - 1} iterations, "
          f"{int(fixed.sum())} cells fixed", flush=True)
    return frames, status


def draw_grid(ax, sd, digits, conf, fixed, new, bad):
    n = sd.n
    given = sd.puzzle.ravel() > 0
    for cell in range(81):
        r, col = divmod(cell, n)
        y = n - 1 - r
        if given[cell]:
            ax.add_patch(plt.Rectangle((col, y), 1, 1, fc=GIVEN_BG, lw=0))
            ax.text(col + 0.5, y + 0.5, str(digits[cell]), ha="center", va="center", fontsize=12.5, color="black",
                    fontweight="bold")
            continue
        if fixed[cell]:
            ax.add_patch(plt.Rectangle((col, y), 1, 1, fc=FIXED_BG, lw=0))
        ax.text(col + 0.5, y + 0.5, str(digits[cell]), ha="center", va="center", fontsize=12.5,
                color=RED if bad[cell] else BLUE, fontweight="bold" if fixed[cell] else "normal",
                alpha=1.0 if fixed[cell] else 0.35 + 0.65 * min(1.0, conf[cell] / 0.6))
    for k in range(n + 1):
        lw, color = (2.0, "black") if k % 3 == 0 else (0.5, GRAY)
        ax.plot([0, n], [k, k], color=color, lw=lw, solid_capstyle="projecting")
        ax.plot([k, k], [0, n], color=color, lw=lw, solid_capstyle="projecting")
    if new is not None:                              # the cell fixed in this iteration
        r, col = divmod(new, n)
        ax.add_patch(plt.Rectangle((col + 0.06, n - 1 - r + 0.06), 0.88, 0.88, fc="none", ec=NEW_EDGE, lw=2.2,
                                   zorder=5))
    ax.set_xlim(-0.05, n + 0.05); ax.set_ylim(-0.05, n + 0.05); ax.set_aspect("equal"); ax.axis("off")


def render(sd, left, right, sparsity, path):
    (lf, ls), (rf, rs) = left, right
    T = max(len(lf), len(rf)) - 1
    lconf = [int(conflicts(sd, f[0]).sum()) for f in lf]
    rconf = [int(conflicts(sd, f[0]).sum()) for f in rf]
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    W, H = 8.8, 7.0
    side = 3.7                                       # grid side (in); grids from 0.29 to 0.82 of the height
    images, durations = [], []
    for t in range(T + 1):
        li, ri = min(t, len(lf) - 1), min(t, len(rf) - 1)
        fig = plt.figure(figsize=(W, H), dpi=100)
        fig.patch.set_facecolor("white")
        fig.text(0.5, 0.975, f"Resonator network, sparsity {sparsity:g} ({len(sd.blank_cells)} blank cells): "
                 f"same codebook, same start", ha="center", va="top", fontsize=11, fontweight="bold")
        for k, (frames, status, idx, cn, x0, name, note) in enumerate((
                (lf, ls, li, lconf, 0.04, "Without confidence fixing", "attempt 1 of 50 (all 50 fail)"),
                (rf, rs, ri, rconf, 0.52, "With confidence fixing (CF)", "attempt 1 (no restarts)"))):
            d, c, fx, new = frames[idx]
            bad = conflicts(sd, d)
            done = idx == len(frames) - 1 and status == "solved"
            ax = fig.add_axes([x0 + (0.44 - side / W) / 2, 0.29, side / W, side / H])
            draw_grid(ax, sd, d, c, fx, new if idx == t else None, bad)
            xc = x0 + 0.22
            fig.text(xc, 0.925, name, ha="center", va="top", fontsize=10.5, fontweight="bold",
                     color="0.25" if k == 0 else BLUE)
            fig.text(xc, 0.89, note, ha="center", va="top", fontsize=8.5, color="0.35")
            info = f"iteration {idx}/50"
            if k == 1:
                info += f"  ·  {int(fx.sum())} fixed"
            info += "  ·  " + ("solved" if done else "random start" if idx == 0 else f"{int(bad.sum())} in conflict")
            fig.text(xc, 0.86, info, ha="center", va="top", fontsize=9, color=GREEN if done else "black")

        for x0, label, color in ((0.05, "■ given", "black"), (0.16, "■ no conflict", BLUE), (0.31, "■ conflict", RED),
                                 (0.43, "■ fixed by CF", "#7fa6d6"), (0.58, "□ fixed in this iteration", NEW_EDGE),
                                 (0.80, "faded: uncertain", "0.45")):
            fig.text(x0, 0.255, label, color=color, fontsize=8.5, va="center")

        cx = fig.add_axes([0.09, 0.07, 0.87, 0.14])
        cx.plot(range(min(t, len(lf) - 1) + 1), lconf[:t + 1], color="0.45", lw=1.4, label="without CF")
        cx.plot(range(min(t, len(rf) - 1) + 1), rconf[:t + 1], color=BLUE, lw=1.4, label="with CF")
        cx.set_xlim(0, T); cx.set_ylim(0, max(lconf + rconf) * 1.08)
        cx.set_xlabel("Iteration", fontsize=8); cx.set_ylabel("Cells in\nconflict", fontsize=8)
        cx.tick_params(labelsize=7)
        cx.legend(fontsize=7.5, frameon=False, loc="upper right")
        for s in ("top", "right"):
            cx.spines[s].set_visible(False)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        images.append(Image.open(buf).convert("RGB"))
        ms = 1200 if t == 0 else 280
        if t == len(rf) - 1 and rs == "solved":
            ms = 2000                                # CF reaches a valid grid
        if t == T:
            ms = 4500
        durations.append(ms)

    pal = [im.convert("P", palette=Image.ADAPTIVE, colors=256) for im in images]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print(f"saved {path}: {len(images)} frames, {sum(durations) / 1000:.0f} s, {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparsity", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=445, help="puzzle seed (also the solver seed, as in the ablation)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sd = make_puzzle(n=cf.N, sparsity=args.sparsity, unique=True, seed=args.seed)
    print(f"sparsity {args.sparsity}, seed {args.seed}: {len(sd.blank_cells)} blank cells", flush=True)
    left = trace_attempt(sd, cf.DIM, args.seed, fixing=False)
    right = trace_attempt(sd, cf.DIM, args.seed, fixing=True)
    out = args.out or os.path.join(HERE, "output",
                                   f"resonator_cf_s{str(args.sparsity).replace('.', '')}_seed{args.seed}.gif")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    render(sd, left, right, args.sparsity, out)


if __name__ == "__main__":
    main()
