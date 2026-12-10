"""The resonator network under the benchmark protocol of Haverkort et al., "Solving Sudoku using oscillatory neural
networks" (arXiv:2508.02250v2, Sec. 3.5, Table 1), for a like-for-like comparison with their ONN and HNN.

Protocol (theirs): per grid size, 10 solved grids; for every ratio of unknown cells eta = 0.1 ... 0.5, ceil(eta * N)
cells removed at random from a solved grid, 100 maskings per grid (no uniqueness required); 10 runs per puzzle from
random initial states: 10 x 100 x 10 = 10,000 runs per point.
Ours: the solved grids come from our generator (Py-Sudoku's grids are not published); make_puzzle(unique=False) masks
exactly as they describe. Every run is the resonator network of Fig. 3 (confidence_fixing.solve without filling or
restarts: its own random codebook, random initial estimates and update order; beta = 2; asynchronous; at most 50
iterations), stopped at the first valid grid.

Their success criterion ("ratio of correctly solved Sudoku puzzles") does not say whether another valid completion
counts, so every run records both: valid = a valid grid that keeps the givens, original = that grid is the original.

  python haverkort_protocol.py --dim 100            # appends to results/haverkort_protocol.csv, resumes (37 min, 30 cores)
  python haverkort_protocol.py --dim 100 --summary  # table only
"""
import argparse, csv, math, os, sys, time, multiprocessing as mp
import numpy as np
import torch, torchhd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "common"), HERE]
from sudoku_init import Sudoku, make_puzzle, make_units          # noqa: E402
from confidence_fixing import make_codebook, unit_target         # noqa: E402

SIZES, ETAS = (4, 9, 16), (0.1, 0.2, 0.3, 0.4, 0.5)
GRIDS, MASKS, RUNS = 10, 100, 10
BETA, ITERS = 2.0, 50
CSV = os.path.join(HERE, "results", "haverkort_protocol.csv")
FIELDS = ["dim", "n", "eta", "grid", "mask", "run", "blanks", "valid", "original", "iterations"]


def solved_grid(n, g):
    """Solved grid g of size n (sparsity 0: nothing removed)."""
    return make_puzzle(n, 0.0, unique=False, seed=10_000 * n + g).solution


def masked(n, sol, eta, g, m):
    """Mask m of grid g at eta: ceil(eta * N) random cells removed, as in make_puzzle(unique=False)."""
    N = n * n
    rng = np.random.default_rng([n, g, round(100 * eta), m, 2508])
    puz = sol.ravel().copy()
    puz[rng.choice(N, size=math.ceil(eta * N - 1e-9), replace=False)] = 0
    return Sudoku(n, sol, puz.reshape(n, n), make_units(n), eta, None)


def resonate(sd, D, seed):
    """One attempt of the resonator network of confidence_fixing.solve (no filling, no restart).
    Returns (valid grid reached, it is the original solution, iterations)."""
    torch.set_num_threads(1)
    n = sd.n
    torch.manual_seed(seed)
    codebook = make_codebook(n, D)
    targets = torch.stack([unit_target(sd, codebook, k) for k in range(3 * n)])
    puz = torch.as_tensor(sd.puzzle.ravel())
    blank = puz == 0
    blank_cells = sd.blank_cells.tolist()
    cell_units = sd.cell_units
    others = {(c, k): [o for o in sd.units[k].tolist() if blank[o] and o != c] for c in blank_cells for k in cell_units[c]}
    cand = torch.zeros(n * n, n, dtype=torch.bool)
    for c in blank_cells:
        ok = set(range(1, n + 1))
        for k in cell_units[c]:
            ok &= set(sd.unit_missing[k])
        cand[c, torch.tensor(sorted(ok)) - 1] = True
    g = torch.Generator().manual_seed(seed)
    X = codebook[puz.clamp(min=1) - 1].clone()
    X[blank] = torchhd.FHRRTensor.random(len(blank_cells), D)
    P = torch.zeros(n * n, n)
    for it in range(1, ITERS + 1):
        for idx in torch.randperm(len(blank_cells), generator=g).tolist():
            c = blank_cells[idx]
            msgs = [torchhd.bind(targets[k], torchhd.multibind(X[others[c, k]]).inverse()) if others[c, k] else targets[k]
                    for k in cell_units[c]]
            residual_norm = torchhd.normalize(torchhd.multibundle(torch.stack(msgs)))
            similarity = torchhd.cosine_similarity(residual_norm, codebook).real.float()
            P[c] = torch.softmax((BETA * similarity).masked_fill(~cand[c], float("-inf")), dim=0)
            X[c] = torchhd.normalize(torchhd.multibundle(codebook * P[c].unsqueeze(1)))
        grid = puz.clone()
        grid[blank] = P.argmax(dim=1)[blank] + 1
        grid = grid.reshape(n, n).numpy()
        if sd.check(grid):
            return True, bool((grid == sd.solution).all()), it
    return False, False, ITERS


def _job(args):
    D, n, eta, g, m, r = args
    sd = masked(n, solved_grid(n, g), eta, g, m)
    seed = int(np.random.SeedSequence([D, n, round(100 * eta), g, m, r, 2508]).generate_state(1)[0] % 2**31)
    valid, original, it = resonate(sd, D, seed)
    return dict(dim=D, n=n, eta=eta, grid=g, mask=m, run=r, blanks=len(sd.blank_cells), valid=int(valid),
                original=int(original), iterations=it)


def summary(D):
    rows = [r for r in csv.DictReader(open(CSV)) if int(r["dim"]) == D]
    print(f"D = {D}: ratio solved over grids x maskings x runs (runs per point); valid grid / original grid")
    for n in SIZES:
        cells = []
        for eta in ETAS:
            x = [r for r in rows if int(r["n"]) == n and float(r["eta"]) == eta]
            cells.append(f"{sum(int(r['valid']) for r in x) / len(x):.3f}/{sum(int(r['original']) for r in x) / len(x):.3f}"
                         f" ({len(x)})" if x else "-")
        print(f"  {n}x{n}: " + "   ".join(f"{e}: {c}" for e, c in zip(ETAS, cells)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0, help="run only this many new runs (timing)")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.dim)
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    done = set()
    if os.path.exists(CSV):
        done = {(int(r["dim"]), int(r["n"]), float(r["eta"]), int(r["grid"]), int(r["mask"]), int(r["run"]))
                for r in csv.DictReader(open(CSV))}
    jobs = [(a.dim, n, eta, g, m, r) for n in a.sizes for eta in ETAS for g in range(GRIDS) for m in range(MASKS)
            for r in range(RUNS) if (a.dim, n, eta, g, m, r) not in done]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"D = {a.dim}: {len(done)} runs in {CSV}, {len(jobs)} to go", flush=True)
    t0 = time.time()
    with open(CSV, "a", newline="") as f, mp.get_context("fork").Pool(a.workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not done:
            w.writeheader()
        for i, row in enumerate(pool.imap_unordered(_job, jobs, chunksize=8), 1):
            w.writerow(row)
            if i % 5000 == 0 or i == len(jobs):
                f.flush()
                print(f"{i}/{len(jobs)}  [{time.time() - t0:.0f} s]", flush=True)
    summary(a.dim)


if __name__ == "__main__":
    main()
