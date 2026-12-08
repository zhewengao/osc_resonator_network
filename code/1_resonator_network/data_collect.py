"""Collect resonator-network Sudoku runs: every puzzle solved at every dimension D, REPEATS times (restarts).

Restarts: repeat r of a puzzle runs the solver with seed = puzzle seed + SEED_STEP * r, i.e. a new random codebook,
initial state and update order on the same puzzle. Repeat 0 uses the puzzle's own seed (as Phases 12 and 15), so
D = 10, 100, 1,000, 10,000 at repeat 0 repeat those runs.

Per puzzle: sparsity, number of blank cells, log10 of the search space |S| = prod over blank cells of |C_c|
(C_c = digits not given in the cell's row, column or box) and the average |C_c| over the blank cells.
Per (puzzle, D): one row, success_rate = the fraction of the REPEATS restarts whose read-out grid became a valid
solution within ITERS = 50 iterations.

A sparsity level that leaves as many blanks as a lower level is skipped (blanks = ceil(sparsity * n^2); 4x4: 0.25 = 0.20
and 0.50 = 0.45): make_puzzle would return the same puzzles again.
Appends to the CSV (--csv) and resumes from it ((puzzle, D) already there are skipped). Progress:
one line per finished puzzle (its success rate at a few D), one per finished sparsity level (success per D) and, in
between, one every PRINT_EVERY seconds. Run with the conda env "sudoku" (torch, torchhd):

  python data_collect.py --sizes 4 9                                    # results/data_collect.csv (unique puzzles)
  python data_collect.py --sizes 16 --non-unique --csv results/data_collect_uni_false.csv
                                                                        # 16x16 (stopped during sparsity 0.35)
  python data_collect.py --sizes 4 --puzzles 10     # only 4x4, 10 puzzles per sparsity level
  python data_collect.py --repeats 20 --workers 16  # 20 restarts, fewer processes (memory)
"""

import argparse, csv, math, os, sys, time, multiprocessing as mp
from collections import Counter, defaultdict
import torch, torchhd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from sudoku_init import make_puzzle             # noqa: E402

SIZES       = [4, 9, 16]
SPARSITIES  = [round(0.05 * i, 2) for i in range(1, 15)]   # 0.05, 0.10, ..., 0.70
DIMS        = [5, 10, 20, 50, 100, 300, 700, 1000, 2000, 3000, 5000, 7000, 10000,
               20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000]
PUZZLES     = 100                                          # per grid size and sparsity level (seeds 0 ... 99)
REPEATS     = 50                                          # restarts per puzzle and D
SEED_STEP   = 10_000                                       # solver seed = puzzle seed + SEED_STEP * repeat (> PUZZLES)
ITERS       = 50
BETA        = 2.0
MAX_WORKERS = {16: 20}                                     # 16x16 at D = 100,000: ~0.6 GB per process
PRINT_EVERY = 30                                           # seconds between progress lines
SHOW_DIMS   = (10, 100, 1000, 10000, 100000)               # D in the line of a finished puzzle
CSV         = os.path.join(HERE, "results", "data_collect.csv")
UNIQUE      = True                                       # --non-unique: puzzles may have several solutions
FIELDS      = ["n", "sparsity", "seed", "blanks", "log_S", "avg_candidates", "dim", "repeats", "success_rate"]


def levels(n):
    """Sparsity levels of an n x n grid, without the ones that leave as many blanks as a lower level."""
    out, blanks = [], set()
    for s in SPARSITIES:
        k = math.ceil(s * n * n - 1e-9)                    # as make_puzzle
        if k not in blanks:
            blanks.add(k)
            out.append(s)
    return out


def make_codebook(n, D):
    """(n, D) FHRR codebook of independent random phasors, row d - 1 = digit d (Phase 1, method "random")."""
    return torchhd.FHRRTensor.random(n, D)

def unit_target(sd, codebook, k):
    """Bind of the codebook vectors for the digits missing from unit k."""
    missing = sd.unit_missing[k]
    if not missing:                                   # unit already full
        return torchhd.FHRRTensor.identity(1, codebook.shape[-1])[0]
    return torchhd.multibind(codebook[torch.tensor(missing) - 1])



def solve(sd, D, max_iters, seed, beta):
    """solve_sudoku of Phase 8 after Step 1, on an already generated puzzle (random codebook, async, fixed beta).
    Returns the iteration at which the read-out grid first became a valid solution (None if never)."""
    torch.set_num_threads(1)
    n = sd.n

    # Phase 1: codebook, Phase 2: unit targets
    torch.manual_seed(seed)
    codebook = make_codebook(n, D)
    targets = torch.stack([unit_target(sd, codebook, k) for k in range(3 * n)])

    # Phase 3: blank cells, and for each blank cell and unit the OTHER blank cells of that unit
    puz = torch.as_tensor(sd.puzzle.ravel())
    blank = puz == 0
    blank_cells = sd.blank_cells.tolist()
    cell_units = sd.cell_units
    others = {(c, k): [o for o in sd.units[k].tolist() if blank[o] and o != c]
              for c in blank_cells for k in cell_units[c]}

    # candidate digits per blank cell: missing from its row AND column AND box
    cand = torch.zeros(n * n, n, dtype=torch.bool)
    for c in blank_cells:
        ok = set(range(1, n + 1))
        for k in cell_units[c]:
            ok &= set(sd.unit_missing[k])
        cand[c, torch.tensor(sorted(ok)) - 1] = True

    # Phase 4: random-noise initial estimates (X holds every cell; givens are never read)
    X = codebook[puz.clamp(min=1) - 1].clone()
    X[blank] = torchhd.FHRRTensor.random(len(blank_cells), D)
    P = torch.zeros(n * n, n)

    # Phase 5 + 6: asynchronous soft updates in a new random order every iteration
    g = torch.Generator().manual_seed(seed)
    for it in range(1, max_iters + 1):
        for idx in torch.randperm(len(blank_cells), generator=g).tolist():
            c = blank_cells[idx]
            msgs = [torchhd.bind(targets[k], torchhd.multibind(X[others[c, k]]).inverse())
                    if others[c, k] else targets[k] for k in cell_units[c]]
            residual_norm = torchhd.normalize(torchhd.multibundle(torch.stack(msgs)))
            similarity = torchhd.cosine_similarity(residual_norm, codebook).real.float()
            P[c] = torch.softmax((beta * similarity).masked_fill(~cand[c], float("-inf")), dim=0)
            X[c] = torchhd.normalize(torchhd.multibundle(codebook * P[c].unsqueeze(1)))
        grid = puz.clone()
        grid[blank] = P[blank].argmax(dim=1) + 1
        if sd.check(grid.reshape(n, n).numpy()):
            return it
    return None

def candidates(sd):
    """|C_c| of every blank cell: the digits missing from its row AND column AND box."""
    counts = []
    for c in sd.blank_cells.tolist():
        ok = set(range(1, sd.n + 1))
        for k in sd.cell_units[c]:
            ok &= set(sd.unit_missing[k])
        counts.append(len(ok))
    return counts


def hms(t):
    """Seconds as 1h02m03s, 2m03s or 3s."""
    t = int(t)
    h, m, s = t // 3600, t // 60 % 60, t % 60
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s" if m else f"{s}s"


def _puzzle(key):
    """Puzzle (n, sparsity, seed) -> (key, Sudoku, its CSV columns), or (key, None, error message)."""
    n, s, seed = key
    try:
        sd = make_puzzle(n=n, sparsity=s, unique=UNIQUE, seed=seed)
    except (RuntimeError, ValueError) as e:                # no unique puzzle with that many blanks
        return key, None, str(e)
    counts = candidates(sd)
    return key, sd, dict(n=n, sparsity=s, seed=seed, blanks=len(counts),
                         log_S=round(sum(math.log10(c) for c in counts), 4),
                         avg_candidates=round(sum(counts) / len(counts), 4) if counts else "")


def _job(args):
    """One puzzle at one D, solved over `repeats` restarts -> (puzzle key, its CSV row with the success rate)."""
    key, sd, info, D, repeats = args
    solved = sum(bool(solve(sd, D, ITERS, info["seed"] + SEED_STEP * r, BETA)) for r in range(repeats))
    return key, dict(info, dim=D, repeats=repeats, success_rate=round(solved / repeats, 4))


def main():
    global CSV, UNIQUE
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES, choices=SIZES, help="grid sizes to run")
    ap.add_argument("--puzzles", type=int, default=PUZZLES, help="puzzles per sparsity level")
    ap.add_argument("--repeats", type=int, default=REPEATS, help="restarts per puzzle and D")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--csv", default=CSV, help="output CSV (appended to, resumed from)")
    ap.add_argument("--non-unique", action="store_true", help="puzzles need not have a unique solution")
    args = ap.parse_args()
    CSV, UNIQUE = args.csv, not args.non_unique                 # read by the workers (fork)
    assert args.puzzles <= SEED_STEP, "puzzle seeds must stay below SEED_STEP"

    # resume: (puzzle, D) already in the CSV are skipped
    done = set()
    if os.path.exists(CSV):
        with open(CSV) as f:
            done = {(int(r["n"]), float(r["sparsity"]), int(r["seed"]), int(r["dim"])) for r in csv.DictReader(f)}
    print(f"{len(done):,} (puzzle, D) already in {CSV}")
    for n in args.sizes:
        L = levels(n)
        print(f"  {n}x{n}: {len(L)} sparsity levels {L} x {args.puzzles} puzzles x {len(DIMS)} D = "
              f"{len(L) * args.puzzles * len(DIMS):,} rows, each over {args.repeats} restarts")

    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    new = not os.path.exists(CSV) or os.path.getsize(CSV) == 0
    t0, failed = time.time(), []
    with open(CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for n in sorted(args.sizes):
            # still to run: per puzzle the D not in the CSV; sparsity levels from 0.05 up, D from small to large
            todo = {}
            for s in levels(n):
                for seed in range(args.puzzles):
                    dims = [D for D in DIMS if (n, s, seed, D) not in done]
                    if dims:
                        todo[n, s, seed] = dims
            if not todo:
                continue
            workers = min(args.workers, MAX_WORKERS.get(n, args.workers))
            print(f"\n{n}x{n}: {len(todo)} puzzles, {sum(len(d) for d in todo.values()):,} (puzzle, D) to go, "
                  f"{args.repeats} restarts each, on {workers} processes (started {time.strftime('%H:%M:%S')})",
                  flush=True)
            with mp.get_context("fork").Pool(workers) as pool:
                # every puzzle is generated once, then sent with each of its D
                puzzles = {}
                for key, sd, info in pool.imap(_puzzle, list(todo), chunksize=1):
                    if sd is None:
                        failed.append(key)
                        print(f"  no puzzle for {n}x{n} sparsity {key[1]} seed {key[2]}: {info}", flush=True)
                    else:
                        puzzles[key] = sd, info
                jobs = [(key, *puzzles[key], D, args.repeats) for key, dims in todo.items() if key in puzzles
                        for D in dims]

                # progress: time left from the work done so far, the work of a job ~ its D
                work_total, work_done, jobs_done = sum(job[3] for job in jobs), 0, 0
                dims_left = Counter(job[0] for job in jobs)                     # per puzzle
                puzzles_left = Counter(key[1] for key in dims_left)             # per sparsity level
                puzzle_rate = defaultdict(dict)                                 # puzzle -> D -> success rate
                level_rate = defaultdict(lambda: defaultdict(list))             # sparsity -> D -> success rates
                finished, t1, last = 0, time.time(), time.time()
                for key, row in pool.imap_unordered(_job, jobs, chunksize=1):
                    w.writerow(row)
                    f.flush()
                    work_done += row["dim"]
                    jobs_done += 1
                    puzzle_rate[key][row["dim"]] = row["success_rate"]
                    level_rate[key[1]][row["dim"]].append(row["success_rate"])
                    elapsed = time.time() - t1
                    clock = f"{hms(elapsed)} elapsed, ~{hms(elapsed * (work_total - work_done) / work_done)} left"
                    dims_left[key] -= 1
                    if dims_left[key] == 0:                                     # every D of a puzzle done
                        finished += 1
                        p = puzzle_rate.pop(key)
                        print(f"  [{n}x{n}] puzzle {finished}/{len(dims_left)}  sparsity {key[1]:.2f} seed "
                              f"{key[2]:>2} done, success over {args.repeats} restarts: "
                              + "  ".join(f"D={D:,}: {100 * p[D]:.0f}%" for D in SHOW_DIMS if D in p)
                              + f"  |  {clock}", flush=True)
                        last = time.time()
                        puzzles_left[key[1]] -= 1
                        if puzzles_left[key[1]] == 0:                           # a sparsity level is finished
                            lv = level_rate.pop(key[1])
                            print(f"  [{n}x{n}] sparsity {key[1]:.2f} finished, mean success per D (this run): "
                                  + "  ".join(f"{D:,}: {100 * sum(x) / len(x):.0f}%" for D, x in sorted(lv.items())),
                                  flush=True)
                    elif time.time() - last >= PRINT_EVERY:                     # in between finished puzzles
                        print(f"  [{n}x{n}] {jobs_done:,}/{len(jobs):,} (puzzle, D) ({100 * jobs_done / len(jobs):.1f}%),"
                              f" {finished}/{len(dims_left)} puzzles done  |  {clock}", flush=True)
                        last = time.time()
    print(f"\nsaved {CSV} after {hms(time.time() - t0)}"
          + (f"; {len(failed)} puzzles could not be generated" if failed else ""))


if __name__ == "__main__":
    main()
