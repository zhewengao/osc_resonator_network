"""Restarts and confidence-guided filling on unique 9x9 puzzles: the runs of Fig. 6 (plotted by ablation.ipynb).

Every solver is the resonator of data_collect.py (random codebook, async soft updates in a new random order every
iteration, fixed beta), D = 10,000, beta = 2, on puzzles make_puzzle(9, sparsity, unique=True, seed) with seeds 0 ... 99.

(b) success rate vs sparsity (0.10 ... 0.70) of four solvers, one run per puzzle:
  resonator                       one attempt of at most 50 iterations
  resonator + restart             new random initial estimates (same codebook) whenever an attempt of 50 iterations
                                  does not solve the puzzle; at most 2500 iterations (50 attempts) in total
  resonator + confidence fixing   after every iteration, the most confident stable blank cell (its most likely digit
                                  is the same as after the iteration before; most confident = highest probability)
                                  is fixed to that digit and treated as a given: its estimate becomes the digit's
                                  codeword and the digit leaves the candidates of its row, column and box. A blank
                                  cell with no candidate left is a contradiction and ends the attempt. At most 50
                                  iterations.
  confidence fixing + restart     a new attempt (new initial estimates, every fixed cell blank again) after each
                                  contradiction, or after 50 iterations without a solution; at most 2500 in total
  The first attempt of a restart variant is the run without restarts (same seed), so one run gives both curves.

(c) log10|S| after each iteration of confidence fixing (one attempt, no restarts) at sparsity 0.5, 0.6 and 0.7, RUNS
runs per puzzle (seed = puzzle seed + SEED_STEP * run); |S| = product over the blank cells not yet fixed of their
number of candidates. Per puzzle the mean over its runs, then mean +- one standard deviation over puzzles. A solved
run counts as |S| = 1 from then on; a run that reaches a contradiction leaves the average from that iteration on.

Appends to results/confidence_fixing_{success,search_space}.csv and resumes from them (rows already there are
skipped); saves results/confidence_fixing_{success,search_space}.png/.pdf. Run with the conda env "sudoku":

  python confidence_fixing.py                       # run (b) and (c), then plot
  python confidence_fixing.py --part c --puzzles 10 # only (c), 10 puzzles per sparsity level
  python confidence_fixing.py --plot-only           # plot from the CSVs, run nothing
"""

import argparse, csv, math, os, sys, time, multiprocessing as mp
import numpy as np
import torch, torchhd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from sudoku_init import make_puzzle             # noqa: E402

N           = 9
SPARSITIES  = [round(0.05 * i, 2) for i in range(2, 15)]   # 0.10, 0.15, ..., 0.70
TRAJ_LEVELS = [0.5, 0.6, 0.7]                              # sparsity levels of (c)
PUZZLES     = 100                                          # per sparsity level (seeds 0 ... 99)
RUNS        = 5                                            # runs per puzzle in (c)
SEED_STEP   = 10_000                                       # solver seed = puzzle seed + SEED_STEP * run (> PUZZLES)
DIM         = 10_000
BETA        = 2.0
ITERS       = 50                                           # iterations per attempt
TOTAL       = 2500                                         # iterations in total with restarts (50 attempts)
PRINT_EVERY = 30                                           # seconds between progress lines
RES         = os.path.join(HERE, "results")
CSV_B       = os.path.join(RES, "confidence_fixing_success.csv")
CSV_C       = os.path.join(RES, "confidence_fixing_search_space.csv")
FIG         = os.path.join(HERE, "results", "confidence_fixing")
FIELDS_B    = ["sparsity", "seed", "blanks", "fixing", "first_solved", "solved", "iterations", "attempts"]
FIELDS_C    = ["sparsity", "seed", "run", "blanks", "status"] + [f"s{t}" for t in range(ITERS + 1)]


def make_codebook(n, D):
    """(n, D) FHRR codebook of independent random phasors, row d - 1 = digit d (Phase 1, method "random")."""
    return torchhd.FHRRTensor.random(n, D)


def unit_target(sd, codebook, k):
    """Bind of the codebook vectors for the digits missing from unit k."""
    missing = sd.unit_missing[k]
    if not missing:                                   # unit already full
        return torchhd.FHRRTensor.identity(1, codebook.shape[-1])[0]
    return torchhd.multibind(codebook[torch.tensor(missing) - 1])


def log_S(cand, open_cells):
    """log10 of the search space: product over the open cells of their number of candidates."""
    return sum(math.log10(int(cand[c].sum())) for c in open_cells)


def solve(sd, D, seed, fixing, beta=BETA, iters=ITERS, total=TOTAL, restart=True):
    """The resonator of data_collect.solve, with confidence fixing if `fixing`, restarted (if `restart`) from new
    random initial estimates after an attempt of `iters` iterations ends unsolved (or in a contradiction) until
    `total` iterations.
    Returns (first attempt solved, solved, iterations used, attempts, the first attempt's log10|S| after each
    iteration with index 0 = before the first, its status "solved", "contradiction" or "unsolved")."""
    torch.set_num_threads(1)
    n = sd.n

    # codebook and unit targets, blank cells and the OTHER blank cells of each of their units (as data_collect)
    torch.manual_seed(seed)
    codebook = make_codebook(n, D)
    targets = torch.stack([unit_target(sd, codebook, k) for k in range(3 * n)])
    puz = torch.as_tensor(sd.puzzle.ravel())
    blank = puz == 0
    blank_cells = sd.blank_cells.tolist()
    cell_units = sd.cell_units
    others = {(c, k): [o for o in sd.units[k].tolist() if blank[o] and o != c]
              for c in blank_cells for k in cell_units[c]}
    peers = {c: sorted({o for k in cell_units[c] for o in sd.units[k].tolist() if blank[o] and o != c})
             for c in blank_cells}

    # candidate digits per blank cell: missing from its row AND column AND box
    cand0 = torch.zeros(n * n, n, dtype=torch.bool)
    for c in blank_cells:
        ok = set(range(1, n + 1))
        for k in cell_units[c]:
            ok &= set(sd.unit_missing[k])
        cand0[c, torch.tensor(sorted(ok)) - 1] = True

    g = torch.Generator().manual_seed(seed)
    used = attempts = 0
    first = traj = first_status = None
    while used < total:
        attempts += 1
        # a fixed cell keeps the digit's codeword as its estimate and is never updated again, so in the messages of
        # its units it acts as a given; a restart makes every fixed cell blank again
        cand, open_cells = cand0.clone(), list(blank_cells)
        X = codebook[puz.clamp(min=1) - 1].clone()
        X[blank] = torchhd.FHRRTensor.random(len(blank_cells), D)
        P = torch.zeros(n * n, n)
        prev, status, S = None, "unsolved", [log_S(cand, open_cells)]
        for it in range(1, min(iters, total - used) + 1):
            for idx in torch.randperm(len(open_cells), generator=g).tolist():
                c = open_cells[idx]
                msgs = [torchhd.bind(targets[k], torchhd.multibind(X[others[c, k]]).inverse())
                        if others[c, k] else targets[k] for k in cell_units[c]]
                residual_norm = torchhd.normalize(torchhd.multibundle(torch.stack(msgs)))
                similarity = torchhd.cosine_similarity(residual_norm, codebook).real.float()
                P[c] = torch.softmax((beta * similarity).masked_fill(~cand[c], float("-inf")), dim=0)
                X[c] = torchhd.normalize(torchhd.multibundle(codebook * P[c].unsqueeze(1)))
            best = P.argmax(dim=1)
            grid = puz.clone()
            grid[blank] = best[blank] + 1
            if sd.check(grid.reshape(n, n).numpy()):
                status = "solved"
            elif fixing and prev is not None:
                stable = [c for c in open_cells if best[c] == prev[c]]
                if stable:                                         # fix the most confident stable cell
                    c = max(stable, key=lambda c: float(P[c].max()))
                    d = int(best[c])
                    X[c] = codebook[d]
                    open_cells.remove(c)
                    cand[peers[c], d] = False
                    if any(not cand[o].any() for o in open_cells):
                        status = "contradiction"
            prev = best
            S.append(0.0 if status == "solved" else math.nan if status == "contradiction" else log_S(cand, open_cells))
            if status != "unsolved":
                break
        used += it
        if attempts == 1:
            first, traj, first_status = status == "solved", S, status
        if status == "solved" or not restart:
            return first, status == "solved", used, attempts, traj, first_status
    return first, False, used, attempts, traj, first_status


def hms(t):
    """Seconds as 1h02m03s, 2m03s or 3s."""
    t = int(t)
    h, m, s = t // 3600, t // 60 % 60, t % 60
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s" if m else f"{s}s"


def _puzzle(key):
    """(sparsity, seed) -> (key, Sudoku or None)."""
    try:
        return key, make_puzzle(n=N, sparsity=key[0], unique=True, seed=key[1])
    except (RuntimeError, ValueError):                     # no unique puzzle with that many blanks
        return key, None


def _job(args):
    """("b", key, sd, fixing) -> one row of (b); ("c", key, sd, run) -> one row of (c)."""
    part, (s, seed), sd, x = args
    blanks = len(sd.blank_cells)
    if part == "b":
        first, solved, used, attempts, _, _ = solve(sd, DIM, seed, fixing=x)
        return part, dict(sparsity=s, seed=seed, blanks=blanks, fixing=int(x), first_solved=int(first),
                          solved=int(solved), iterations=used, attempts=attempts)
    _, _, _, _, S, status = solve(sd, DIM, seed + SEED_STEP * x, fixing=True, restart=False)
    S = S + [0.0 if status == "solved" else math.nan] * (ITERS + 1 - len(S))    # solved: |S| = 1 from then on
    return part, dict(sparsity=s, seed=seed, run=x, blanks=blanks, status=status,
                      **{f"s{t}": "" if math.isnan(v) else round(v, 4) for t, v in enumerate(S)})


def done_keys(path, cols):
    """Keys (tuples of the columns `cols`) of the rows already in the CSV at `path`."""
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(round(float(r[cols[0]]), 2), *(int(r[c]) for c in cols[1:])) for r in csv.DictReader(f)}


def run(args):
    todo = []
    if args.part in ("b", "both"):
        done = done_keys(CSV_B, ["sparsity", "seed", "fixing"])
        todo += [("b", (s, seed), fixing) for s in SPARSITIES for seed in range(args.puzzles) for fixing in (0, 1)
                 if (s, seed, fixing) not in done]
    if args.part in ("c", "both"):
        done = done_keys(CSV_C, ["sparsity", "seed", "run"])
        todo += [("c", (s, seed), r) for s in TRAJ_LEVELS for seed in range(args.puzzles) for r in range(args.runs)
                 if (s, seed, r) not in done]
    if not todo:
        print("nothing to run: every row is already in the CSVs")
        return
    keys = sorted({key for _, key, _ in todo})
    print(f"{len(todo):,} runs to go on {len(keys)} puzzles, {args.workers} processes "
          f"(started {time.strftime('%H:%M:%S')})", flush=True)

    os.makedirs(RES, exist_ok=True)
    files = {}
    for part, path, fields in (("b", CSV_B, FIELDS_B), ("c", CSV_C, FIELDS_C)):
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        f = open(path, "a", newline="")
        files[part] = f, csv.DictWriter(f, fieldnames=fields)
        if new:
            files[part][1].writeheader()

    t0 = last = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        # every puzzle is generated once, then sent with each of its runs; sparsity levels from low to high
        puzzles = dict(pool.imap(_puzzle, keys, chunksize=1))
        for key in keys:
            if puzzles[key] is None:
                print(f"  no unique puzzle for sparsity {key[0]} seed {key[1]}", flush=True)
        jobs = [(part, key, puzzles[key], x) for part, key, x in todo if puzzles[key] is not None]
        for i, (part, row) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            f, w = files[part]
            w.writerow(row)
            f.flush()
            if time.time() - last >= PRINT_EVERY or i == len(jobs):
                el = time.time() - t0
                print(f"  {i:,}/{len(jobs):,} runs ({100 * i / len(jobs):.1f}%)  |  {hms(el)} elapsed, "
                      f"~{hms(el * (len(jobs) - i) / i)} left", flush=True)
                last = time.time()
    for f, _ in files.values():
        f.close()


def plot():
    import pandas as pd
    import matplotlib.pyplot as plt
    FS, TS, LW, MS = 22, 18, 3, 9                          # label / tick font size, line width, marker size
    os.makedirs(os.path.dirname(FIG), exist_ok=True)

    def style(ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=TS)
        ax.grid(alpha=0.3)

    if os.path.exists(CSV_B):
        b = pd.read_csv(CSV_B)
        b["sparsity"] = b.sparsity.round(2)
        rate = b.groupby(["sparsity", "fixing"])[["first_solved", "solved"]].mean().unstack("fixing")
        curves = [("resonator", rate["first_solved", 0], ":", False, 0.4),
                  ("resonator + restart", rate["solved", 0], "-.", False, 0.55),
                  ("resonator + confidence fixing", rate["first_solved", 1], "-", True, 0.75),
                  ("resonator + confidence fixing + restart", rate["solved", 1], "-", True, 0.98)]
        fig, ax = plt.subplots(figsize=(10.4, 6.3))
        for label, y, ls, filled, shade in curves:
            color = plt.cm.Blues(shade)
            ax.plot(y.index, 100 * y, color=color, ls=ls, lw=LW, marker="s", ms=MS, mew=2,
                    mfc=color if filled else "white", label=label)
        ax.set_xlabel("sparsity", fontsize=FS)
        ax.set_ylabel("success rate (%)", fontsize=FS)
        ax.set_xticks(np.round(np.arange(0.1, 0.71, 0.1), 1))
        style(ax)
        ax.legend(fontsize=TS - 2, frameon=False, loc="lower left")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{FIG}_success.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        table = 100 * rate
        table.columns = ["resonator", "conf. fixing", "resonator + restart", "conf. fixing + restart"]
        print(f"(b) success rate (%) per sparsity, {b.groupby('sparsity').seed.nunique().max()} puzzles per level:")
        print(table[["resonator", "resonator + restart", "conf. fixing", "conf. fixing + restart"]].round(1).to_string())
        print(f"saved {FIG}_success.png/.pdf")

    if os.path.exists(CSV_C):
        c = pd.read_csv(CSV_C)
        c["sparsity"] = c.sparsity.round(2)
        cols = [f"s{t}" for t in range(ITERS + 1)]
        fig, ax = plt.subplots(figsize=(10.4, 6.3))
        levels = sorted(c.sparsity.unique())
        for i, s in enumerate(levels):
            g = c[c.sparsity == s]
            per_puzzle = g.groupby("seed")[cols].mean()            # mean over runs; NaN (contradiction) left out
            mean, std = per_puzzle.mean(), per_puzzle.std(ddof=0)
            color = plt.cm.Blues(0.5 + 0.48 * i / max(len(levels) - 1, 1))
            t = np.arange(ITERS + 1)
            ax.plot(t, mean, color=color, lw=LW, label=f"sparsity {s}")
            ax.fill_between(t, mean - std, mean + std, color=color, alpha=0.2, lw=0)
            print(f"(c) sparsity {s}: {g.seed.nunique()} puzzles x {g.run.nunique()} runs; contradiction in "
                  f"{100 * (g.status == 'contradiction').mean():.0f}%, solved in {100 * (g.status == 'solved').mean():.0f}% "
                  f"of runs by iteration {ITERS}; log10|S| {mean.iloc[0]:.1f} -> {mean.iloc[-1]:.2f}")
        ax.set_xlabel("iteration", fontsize=FS)
        ax.set_ylabel(r"search space, log$_{10}$|S|", fontsize=FS)
        ax.set_xlim(0, ITERS)
        style(ax)
        ax.legend(fontsize=TS, frameon=False, loc="upper right")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{FIG}_search_space.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {FIG}_search_space.png/.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["b", "c", "both"], default="both", help="which panel's runs")
    ap.add_argument("--puzzles", type=int, default=PUZZLES, help="puzzles per sparsity level")
    ap.add_argument("--runs", type=int, default=RUNS, help="runs per puzzle in (c)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--plot-only", action="store_true", help="plot from the CSVs, run nothing")
    args = ap.parse_args()
    assert args.puzzles <= SEED_STEP, "puzzle seeds must stay below SEED_STEP"
    if not args.plot_only:
        run(args)
    plot()


if __name__ == "__main__":
    main()
