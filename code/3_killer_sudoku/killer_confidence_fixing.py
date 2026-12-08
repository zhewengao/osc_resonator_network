"""Killer Sudoku without givens: the HDC cascade, then confidence-guided fixing with restarts where it stalls.

The cascade (support-based deduction, killer_sudoku_no_givens.ipynb, Step 8) runs first. Where it stalls, the
resonator of Step 10 (five constraints: rows, columns, boxes, cages and extra cages; started from the cascade's
candidates; the same codebook) runs instead of a single guess with backtracking (Step 10, solve_guided):
  confidence fixing   after every resonator iteration, the most confident stable open cell (its most likely digit is
                      the same as after the iteration before; most confident = highest probability) is fixed to that
                      digit, and the cascade runs again from there (the fixed digit is propagated by elimination).
                      The resonator then goes on with the new candidates (its units rebuilt; its estimates of the
                      open cells kept). A cell with no digit left, a cage with no digit group left, or a full grid
                      that breaks a rule is a contradiction and ends the attempt. At most ITERS iterations.
  restart             a new attempt (back to where the cascade stalled, new random initial estimates, same codebook)
                      after each contradiction, or after ITERS iterations without a solution; at most TOTAL in total.
The first attempt is the run without restarts (same seed), so one run gives both results. With --no-fixing the
resonator runs without confidence fixing (an attempt ends only after ITERS iterations), which gives the pure resonator
(first attempt) and the resonator with restarts; its first attempt starts from the same estimates as with fixing.

Puzzles: the first killer puzzles of difficulty 1, 4, 7 and 10 on dailykillersudoku.com (oldest first), as
published (no givens), D = 10,000. Each run also records the sparsity where the cascade stalls (fraction of cells
with more than one candidate; 0 if it solves the puzzle). Appends to the CSV and resumes from it. Run with the conda
env "sudoku":

  python killer_confidence_fixing.py                                  # as Step 10: 10 puzzles, seeds 0 ... 4
  python killer_confidence_fixing.py --puzzles 100 --seeds 1 --csv results/killer_cf_100.csv
  python killer_confidence_fixing.py --puzzles 100 --seeds 1 --csv results/killer_rs_100.csv --no-fixing
"""

import argparse, csv, json, os, sys, time, multiprocessing as mp
import numpy as np
import torch, torchhd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path[:0] = [HERE, os.path.join(HERE, "..", "common")]
from killer_sudoku_init import load_puzzle, find_puzzles   # noqa: E402

DIFFICULTIES = (1, 4, 7, 10)
PUZZLES      = 10                                          # per difficulty, the oldest on the site (as Step 10)
SEEDS        = 5                                           # codebooks per puzzle (seeds 0 ... 4, as Step 10)
DIM          = 10_000
BETA         = 2.0
ITERS        = 50                                          # resonator iterations per attempt
TOTAL        = 2500                                        # resonator iterations in total with restarts (50 attempts)
CSV          = os.path.join(HERE, "results", "killer_guided_confidence.csv")
FIELDS       = ["difficulty", "puzzle", "dim", "seed", "sparsity", "cascade_only", "first_solved", "solved",
                "iterations", "attempts", "fixes", "seconds"]


def notebook_functions():
    """The functions of killer_sudoku_no_givens.ipynb: codebook, 45 rule, targets, support, unit rules (cells
    5-15), the cascade (cell 17) and the resonator of Step 10 (cell 22); the example prints are left out."""
    nb = json.load(open(os.path.join(HERE, "killer_sudoku_no_givens.ipynb")))
    ns = {}
    for i in (5, 7, 9, 11, 13, 15):
        src = "".join(nb["cells"][i]["source"])
        keep = [b for b in src.split("\n\n\n") if b.lstrip().startswith(("def ", "import ", "from ", "UNITS", "PEERS"))]
        exec("\n\n\n".join(keep), ns)
    exec("".join(nb["cells"][17]["source"]).split("\n\n\nt0 = time.time()")[0], ns)
    exec("".join(nb["cells"][22]["source"]).split("\n\n\n# example")[0], ns)
    return ns


NS = notebook_functions()


def resonator_units(sd, cand, cons, C):
    """Units of the resonator where the candidates are `cand` (as resonate() of Step 10): the open cells of every
    row, column and box (target: bind of the digits the unit is missing), then of every cage and extra cage
    (target: normalized bundle of the binds of the digit groups the open cells can still hold).
    Returns (open cells, fixed digits (81,), units, targets), or None if a cage has no digit group left."""
    fixed = cand.sum(1) == 1
    digit = np.where(fixed, cand.argmax(1) + 1, 0)
    open_cells = np.flatnonzero(~fixed).tolist()
    units, targets = [], []
    for u in NS["UNITS"].tolist():
        cells = [c for c in u if not fixed[c]]
        if cells:
            missing = sorted(set(range(1, 10)) - set(digit[u].tolist()))
            units.append(cells)
            targets.append(torchhd.multibind(C[torch.tensor(missing) - 1]))
    for cells, s, _ in cons:
        cells_open = [c for c in cells if not fixed[c]]
        if not cells_open:
            continue
        groups = [t for t in NS["combinations"](sd, cells_open, s - int(digit[cells].sum()))
                  if NS["assignable"](sd, cells_open, t, cand)]
        if not groups:
            return None
        units.append(cells_open)
        targets.append(torchhd.normalize(torchhd.multibundle(torch.stack(
            [torchhd.multibind(C[torch.tensor(t) - 1]) for t in groups]))))
    return open_cells, digit, units, targets


def solve(sd, decoded, cons, D, seed, iters=ITERS, total=TOTAL, beta=BETA, threshold=0.1, eps=0.12, fixing=True):
    """The cascade, then (where it stalls) the resonator with confidence fixing (if `fixing`), the cascade after every
    fix, and restarts. Returns dict(sparsity where the cascade stalls, cascade_only, first_solved, solved, iterations,
    attempts, fixes)."""
    V = NS["make_codebook"](D, seed)
    cascade_targets = [NS["target"](V, combos) for _, _, combos in cons]
    stalled = NS["init_state"](V, decoded)
    status = NS["cascade"](stalled, cons, cascade_targets, D, threshold, eps)[0]
    sparsity = round(float((stalled["cand"].sum(1) > 1).mean()), 4)
    if status != "stuck":                                  # solved (or erred) without a single guess
        ok = status == "solved" and sd.check((stalled["cand"].argmax(1) + 1).reshape(9, 9))
        return dict(sparsity=sparsity, cascade_only=int(ok), first_solved=int(ok), solved=int(ok), iterations=0,
                    attempts=0, fixes=0)

    C = V.as_subclass(torchhd.FHRRTensor)
    g = torch.Generator().manual_seed(seed)
    used = attempts = fixes = 0
    first = None
    while used < total:
        attempts += 1
        state = {"V": V, "cand": stalled["cand"].copy(), "X": stalled["X"].clone()}
        open_cells, digit, units, targets = resonator_units(sd, state["cand"], cons, C)
        X = torchhd.FHRRTensor.random(81, D, generator=g)   # open cells start random; fixed cells are never read
        P = torch.zeros(81, 9)
        prev, status, rebuild = None, "unsolved", True
        for it in range(1, min(iters, total - used) + 1):
            if rebuild:
                cell_units = {c: [k for k, cells in enumerate(units) if c in cells] for c in open_cells}
                others = {(c, k): [o for o in units[k] if o != c] for c in open_cells for k in cell_units[c]}
                mask = torch.as_tensor(state["cand"])
                rebuild = False
            for idx in torch.randperm(len(open_cells), generator=g).tolist():
                c = open_cells[idx]
                msgs = [torchhd.bind(targets[k], torchhd.multibind(X[others[c, k]]).inverse())
                        if others[c, k] else targets[k] for k in cell_units[c]]
                residual = torchhd.normalize(torchhd.multibundle(torch.stack(msgs)))
                similarity = torchhd.cosine_similarity(residual, C).real.float()
                P[c] = torch.softmax((beta * similarity).masked_fill(~mask[c], float("-inf")), dim=0)
                X[c] = torchhd.normalize(torchhd.multibundle(C * P[c].unsqueeze(1)))
            best = P.argmax(dim=1)
            grid = digit.copy()
            grid[open_cells] = best[open_cells].numpy() + 1
            if sd.check(grid.reshape(9, 9)):
                status = "solved"
            elif fixing and prev is not None:
                stable = [c for c in open_cells if best[c] == prev[c]]
                if stable:                                 # fix the most confident stable cell, then eliminate
                    c = max(stable, key=lambda c: float(P[c].max()))
                    d = int(best[c])
                    for e in np.flatnonzero(state["cand"][c]):
                        if e != d:
                            NS["remove"](state, c, e)
                    fixes += 1
                    st = NS["cascade"](state, cons, cascade_targets, D, threshold, eps)[0]
                    if st == "contradiction":
                        status = "contradiction"
                    elif st == "solved":
                        ok = sd.check((state["cand"].argmax(1) + 1).reshape(9, 9))
                        status = "solved" if ok else "contradiction"
                    else:
                        built = resonator_units(sd, state["cand"], cons, C)
                        if built is None:
                            status = "contradiction"
                        else:
                            open_cells, digit, units, targets = built
                            rebuild = True
            prev = best
            if status != "unsolved":
                break
        used += it
        if first is None:
            first = status == "solved"
        if status == "solved":
            break
    return dict(sparsity=sparsity, cascade_only=0, first_solved=int(first), solved=int(status == "solved"), iterations=used,
                attempts=attempts, fixes=fixes)


SETUP = {}
FIXING = True


def _job(args):
    d, k, seed = args
    torch.set_num_threads(1)
    sd, decoded, cons = SETUP[k]
    t0 = time.time()
    r = solve(sd, decoded, cons, DIM, seed, fixing=FIXING)
    return dict(difficulty=d, puzzle=k, dim=DIM, seed=seed, **r, seconds=round(time.time() - t0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", type=int, default=PUZZLES, help="puzzles per difficulty")
    ap.add_argument("--seeds", type=int, default=SEEDS, help="codebooks per puzzle (seeds 0, 1, ...)")
    ap.add_argument("--csv", default=CSV, help="output CSV (appended to, resumed from)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--no-fixing", action="store_true", help="resonator without confidence fixing (restarts only)")
    args = ap.parse_args()
    global FIXING
    FIXING = not args.no_fixing                            # read by the workers (fork)

    puzzles = {d: find_puzzles(difficulty=d, count=max(20, args.puzzles))[:args.puzzles] for d in DIFFICULTIES}
    for d in DIFFICULTIES:                                 # arithmetic and targets once per puzzle (fork shares them)
        for k in puzzles[d]:
            sd = load_puzzle(k)
            decoded, extra = NS["derive"](sd)
            SETUP[k] = (sd, decoded, NS["constraints"](sd, extra))

    done = set()
    if os.path.exists(args.csv):
        done = {(int(r["puzzle"]), int(r["seed"])) for r in csv.DictReader(open(args.csv))}
    jobs = [(d, k, s) for d in DIFFICULTIES for k in puzzles[d] for s in range(args.seeds) if (k, s) not in done]
    jobs.sort(key=lambda j: -j[0])                          # hardest first: the longest runs start early
    print(f"{len(done)} runs already in {args.csv}, {len(jobs)} to go, {args.workers} processes", flush=True)
    t0 = time.time()
    new = not os.path.exists(args.csv) or os.path.getsize(args.csv) == 0
    with open(args.csv, "a", newline="") as f, mp.get_context("fork").Pool(args.workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, row in enumerate(pool.imap_unordered(_job, jobs), 1):
            w.writerow(row)
            f.flush()
            print(f"  {i}/{len(jobs)}  d{row['difficulty']} puzzle {row['puzzle']} seed {row['seed']}: "
                  f"{'solved' if row['solved'] else 'not solved'} ({row['attempts']} attempts, {row['fixes']} fixes, "
                  f"{row['seconds']}s)  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
