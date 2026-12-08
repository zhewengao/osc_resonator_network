"""Animated GIF of the resonator network solving a 9x9 Sudoku, attempt by attempt, with restarts.

The solver is the resonator of confidence_fixing.solve without confidence fixing (= data_collect.py): random FHRR
codebook, D = 10,000, beta = 2, asynchronous soft updates in a new random order every iteration, candidate masking,
at most 50 iterations per attempt; a restart draws new random initial estimates of the blank cells (same codebook).
The random streams are drawn in the same order as in confidence_fixing.solve, so the run is the one in the ablation
(Fig. 6, ../1_resonator_network/ablation.ipynb); seed 36 at sparsity 0.7 gives 5 attempts and 225 iterations, as in its run data.

Each frame is the state after one iteration: the most likely digit of every blank cell, red if the same digit is
in another cell of its row, column or box, blue otherwise; givens are black on gray. Below: the number of blank cells
in conflict, over all iterations of the run (dashed lines: restarts).

  python animate_resonator.py                      # sparsity 0.7, puzzle seed 36 -> output/resonator_restart_s07_seed36.gif
  python animate_resonator.py --seed 780 --sparsity 0.7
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

BLUE, RED, GIVEN_BG, GRAY = "#1f5fa8", "#d1352b", "#e3e3e3", "#9a9a9a"


def trace(sd, D, seed, beta=cf.BETA, iters=cf.ITERS, attempts_max=50):
    """confidence_fixing.solve(fixing=False) with up to attempts_max attempts, recording after every iteration
    (and before the first) the most likely digit of each cell and its probability. Returns a list of attempts,
    each a list of (digits (81,), confidence (81,)) and a flag whether that attempt solved the puzzle."""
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
    cand = torch.zeros(n * n, n, dtype=torch.bool)
    for c in blank_cells:
        ok = set(range(1, n + 1))
        for k in cell_units[c]:
            ok &= set(sd.unit_missing[k])
        cand[c, torch.tensor(sorted(ok)) - 1] = True

    def state(P):
        digits = puz.clone()
        digits[blank] = P[blank].argmax(1) + 1
        conf = P.max(1).values.clone()
        conf[~blank] = 1.0
        return digits.numpy().copy(), conf.numpy().copy()

    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(attempts_max):
        X = codebook[puz.clamp(min=1) - 1].clone()
        X[blank] = torchhd.FHRRTensor.random(len(blank_cells), D)
        P = torch.zeros(n * n, n)
        for c in blank_cells:                        # what the random initial estimates decode to (not used)
            sim = torchhd.cosine_similarity(X[c], codebook).real.float()
            P[c] = torch.softmax((beta * sim).masked_fill(~cand[c], float("-inf")), dim=0)
        frames, solved = [state(P)], False
        for it in range(1, iters + 1):
            for idx in torch.randperm(len(blank_cells), generator=g).tolist():
                c = blank_cells[idx]
                msgs = [torchhd.bind(targets[k], torchhd.multibind(X[others[c, k]]).inverse())
                        if others[c, k] else targets[k] for k in cell_units[c]]
                res = torchhd.normalize(torchhd.multibundle(torch.stack(msgs)))
                sim = torchhd.cosine_similarity(res, codebook).real.float()
                P[c] = torch.softmax((beta * sim).masked_fill(~cand[c], float("-inf")), dim=0)
                X[c] = torchhd.normalize(torchhd.multibundle(codebook * P[c].unsqueeze(1)))
            frames.append(state(P))
            grid = puz.clone()
            grid[blank] = P[blank].argmax(1) + 1
            if sd.check(grid.reshape(n, n).numpy()):
                solved = True
                break
        out.append((frames, solved))
        print(f"  attempt {len(out)}: {'solved' if solved else 'not solved'} after {len(frames) - 1} iterations",
              flush=True)
        if solved:
            break
    return out


def conflicts(sd, digits):
    """Blank cells whose digit is also in another cell of one of their units (bool, (81,))."""
    bad = np.zeros(81, bool)
    for u in sd.units:
        u = np.asarray(u)
        vals, counts = np.unique(digits[u], return_counts=True)
        bad[u[np.isin(digits[u], vals[counts > 1])]] = True
    return bad & (sd.puzzle.ravel() == 0)


def render(sd, attempts, sparsity, seed, path, fps_slow=8, fps_fast=20):
    n = sd.n
    given = sd.puzzle.ravel() > 0
    series = []                                      # (attempt, iteration, digits, conf, conflict mask)
    for a, (frames, _) in enumerate(attempts, 1):
        for t, (d, c) in enumerate(frames):
            series.append((a, t, d, c, conflicts(sd, d)))
    total = sum(len(f) - 1 for f, _ in attempts)
    last = len(attempts)
    xs, ys, x = [], [], 0                            # conflict curve over the iterations of the whole run
    starts = []
    for a, t, d, c, bad in series:
        if t == 0:
            starts.append(x)
        else:
            x += 1
        xs.append(x)
        ys.append(int(bad.sum()))

    images, durations = [], []
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    for i, (a, t, d, c, bad) in enumerate(series):
        solved_now = a == last and t == len(attempts[-1][0]) - 1 and attempts[-1][1]
        fig = plt.figure(figsize=(4.6, 6.4), dpi=110)
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.08, 0.285, 0.84, 0.84 * 4.6 / 6.4])      # square grid below the two title lines
        for cell in range(81):
            r, col = divmod(cell, n)
            y = n - 1 - r
            if given[cell]:
                ax.add_patch(plt.Rectangle((col, y), 1, 1, fc=GIVEN_BG, lw=0))
                ax.text(col + 0.5, y + 0.5, str(d[cell]), ha="center", va="center", fontsize=13, color="black",
                        fontweight="bold")
            else:
                ax.text(col + 0.5, y + 0.5, str(d[cell]), ha="center", va="center", fontsize=13,
                        color=RED if bad[cell] else BLUE, alpha=0.35 + 0.65 * min(1.0, c[cell] / 0.6))
        for k in range(n + 1):
            lw, col = (2.0, "black") if k % 3 == 0 else (0.5, GRAY)
            ax.plot([0, n], [k, k], color=col, lw=lw, solid_capstyle="projecting")
            ax.plot([k, k], [0, n], color=col, lw=lw, solid_capstyle="projecting")
        ax.set_xlim(-0.05, n + 0.05); ax.set_ylim(-0.05, n + 0.05); ax.set_aspect("equal"); ax.axis("off")

        fig.text(0.5, 0.975, f"Resonator network, sparsity {sparsity:g} ({len(sd.blank_cells)} blank cells)",
                 ha="center", va="top", fontsize=10.5, fontweight="bold")
        end_of_attempt = i + 1 == len(series) or series[i + 1][1] == 0
        status = ("solved" if solved_now else "random start" if t == 0 else
                  f"{int(bad.sum())} in conflict → restart" if end_of_attempt else f"{int(bad.sum())} cells in conflict")
        fig.text(0.5, 0.94, f"Attempt {a} of up to 50  ·  iteration {t}/50  ·  {status}",
                 ha="center", va="top", fontsize=9.5, color="#2e7d32" if solved_now else "black")
        for x0, label, color in ((0.08, "■ given", "black"), (0.24, "■ no conflict", BLUE),
                                 (0.47, "■ conflict", RED), (0.66, "faded: uncertain", "0.45")):   # key under the grid
            fig.text(x0, 0.255, label, color=color, fontsize=8.5, va="center")

        cx = fig.add_axes([0.14, 0.07, 0.82, 0.15])
        cx.plot(xs[:i + 1], ys[:i + 1], color="0.25", lw=1.2)
        cx.plot([xs[i]], [ys[i]], "o", color=RED if ys[i] else "#2e7d32", ms=4)
        for k, s in enumerate(starts[1:], 2):        # restarts that have happened
            if k <= a:
                cx.axvline(s, color="0.55", lw=0.8, ls=(0, (3, 2)))
        cx.set_xlim(0, total); cx.set_ylim(0, max(ys) * 1.08)
        cx.set_xlabel("Iterations (all attempts; dashed: restart)", fontsize=8)
        cx.set_ylabel("Cells in\nconflict", fontsize=8)
        cx.tick_params(labelsize=7)
        for s in ("top", "right"):
            cx.spines[s].set_visible(False)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        images.append(Image.open(buf).convert("RGB"))
        ms = 1000 // (fps_slow if a in (1, last) else fps_fast)
        if end_of_attempt and not solved_now:
            ms = 1200                                # pause before the restart
        if solved_now:
            ms = 4000                                # hold the solved grid
        if t == 0:
            ms = max(ms, 700)                        # show the random start
        durations.append(ms)

    pal = [im.convert("P", palette=Image.ADAPTIVE, colors=256) for im in images]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True,
                disposal=1)
    print(f"saved {path}: {len(images)} frames, {sum(durations) / 1000:.0f} s, "
          f"{os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparsity", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=36, help="puzzle seed (also the solver seed, as in the ablation)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sd = make_puzzle(n=cf.N, sparsity=args.sparsity, unique=True, seed=args.seed)
    print(f"sparsity {args.sparsity}, seed {args.seed}: {len(sd.blank_cells)} blank cells", flush=True)
    attempts = trace(sd, cf.DIM, args.seed)
    out = args.out or os.path.join(HERE, "output",
                                   f"resonator_restart_s{str(args.sparsity).replace('.', '')}_seed{args.seed}.gif")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    render(sd, attempts, args.sparsity, args.seed, out)


if __name__ == "__main__":
    main()
