"""
Killer Sudoku: the 45 rule as external information for the Phase 8 resonator (no support-based elimination).

The 45 rule (from `killer_sudoku_no_givens.ipynb`, Step 3) works on the cages and their sums only: every row,
column and box sums to 45, so an area of k units sums to 45k. The cells of the area not covered by cages lying
inside it (innie), or the cells of the touching cages that stick out of it (outie), have a known sum. One cell:
the cell is decoded; two or three cells: an extra cage with a known sum (digits may repeat when the cells share no
row, column, box or cage).

The solver is `solve_killer` of `killer_sudoku_with_givens.ipynb` (Phase 8 dynamics: random-noise init, asynchronous
soft update, softmax with fixed beta), method "cage+cand", with two additions:
- decoded cells become givens (method "45 decoded" and "45 full");
- every extra cage becomes one more unit of its cells, whose target is the normalized bundle, over every digit
  multiset its blank cells can hold, of the bind of that multiset, exactly like a cage target (method "45 full").
Candidate digits are filtered once, before the dynamics, by the givens, the cage sums and (45 full) the extra cage
sums, as "cage+cand" already does with the cages. Nothing is removed during the dynamics.
"""
from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import torch
import torchhd

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from sudoku_init import make_units  # noqa: E402
from killer_sudoku_init import KillerSudoku, load_puzzle, with_givens  # noqa: E402

UNITS = make_units(9)                                   # rows 0-8, columns 9-17, boxes 18-26 (flat cell indices)
PEERS = [set().union(*(set(u.tolist()) for u in UNITS if c in u)) - {c} for c in range(81)]
METHODS = ("cage+cand", "45 decoded", "45 full")


def name(c):
    return f"r{c // 9 + 1}c{c % 9 + 1}"


# ---------------------------------------------------------------- the 45 rule (cages and sums only)

def areas():
    """Areas for the 45 rule as (cells, number of units): contiguous ranges of 1-8 rows and of 1-8 columns,
    single boxes, and pairs of side-by-side boxes."""
    rows, cols, boxes = ([set(u.tolist()) for u in UNITS[i:i + 9]] for i in (0, 9, 18))
    out = [(set().union(*lines[a:b + 1]), b - a + 1)
           for lines in (rows, cols) for a in range(9) for b in range(a, 9) if b - a < 8]
    out += [(box, 1) for box in boxes]
    out += [(boxes[i] | boxes[j], 2) for i, j in itertools.combinations(range(9), 2)
            if (i // 3 == j // 3 and j - i == 1) or j - i == 3]
    return out


def innie_outie(sd, cells, k):
    """((innie cells, their sum), (outie cells, their sum)) of an area of k units."""
    cages = [set(c.tolist()) for c in sd.cages]
    inside = [i for i, c in enumerate(cages) if c <= cells]
    touching = [i for i, c in enumerate(cages) if c & cells]
    innie = cells - set().union(set(), *(cages[i] for i in inside))
    outie = set().union(set(), *(cages[i] for i in touching)) - cells
    return ((innie, 45 * k - sum(int(sd.cage_sums[i]) for i in inside)),
            (outie, sum(int(sd.cage_sums[i]) for i in touching) - 45 * k))


def derive(sd):
    """Decoded cells {cell: digit} and extra cages {cells: sum} from the 45 rule on every area."""
    cages = [set(c.tolist()) for c in sd.cages]
    found = {}
    for cells, k in areas():
        for group, s in innie_outie(sd, cells, k):
            if 1 <= len(group) <= 3 and group not in cages:
                found[tuple(sorted(group))] = s
    decoded = {key[0]: s for key, s in found.items() if len(key) == 1}
    extra = {key: s for key, s in found.items() if len(key) > 1}
    return decoded, extra


def clash(sd, a, b):
    """True if cells a and b must hold different digits (same row, column, box or cage)."""
    return b in PEERS[a] or sd.cell_cage[a] == sd.cell_cage[b]


def extra_assignments(sd, cells, s):
    """Ordered digit tuples for the blank cells of an extra cage (cells, sum s): they add up to s minus the
    givens in it, two blank cells that clash differ, and a blank cell avoids the digit of a clashing given."""
    p = sd.puzzle.ravel()
    blanks = [c for c in cells if p[c] == 0]
    rest = s - sum(int(p[c]) for c in cells if p[c])
    allowed = [[d for d in range(1, 10) if not any(p[g] == d and clash(sd, b, g) for g in cells if p[g])]
               for b in blanks]
    pairs = [(i, j) for i, j in itertools.combinations(range(len(blanks)), 2) if clash(sd, blanks[i], blanks[j])]
    return blanks, [t for t in itertools.product(*allowed)
                    if sum(t) == rest and all(t[i] != t[j] for i, j in pairs)]


# ---------------------------------------------------------------- targets (as in killer_sudoku.ipynb)

def unit_target(sd, codebook, k):
    """Bind of the codebook vectors for the digits missing from unit k."""
    missing = sd.unit_missing[k]
    if not missing:                                   # unit already full
        return torchhd.FHRRTensor.identity(1, codebook.shape[-1])[0]
    return torchhd.multibind(codebook[torch.tensor(missing) - 1])


def bundle_target(codebook, digit_sets):
    """Normalized bundle, over the digit (multi)sets, of the bind of each set."""
    if not digit_sets or not digit_sets[0]:           # no blank cell left
        return torchhd.FHRRTensor.identity(1, codebook.shape[-1])[0]
    binds = torch.stack([torchhd.multibind(codebook[torch.tensor(c) - 1]) for c in digit_sets])
    return torchhd.normalize(torchhd.multibundle(binds))


# ---------------------------------------------------------------- solver

def solve(puzzle: KillerSudoku, method="45 full", sparsity=1.0, D=10000, max_iters=50, seed=0, beta=2.0,
          init_seed=None):
    """Phase 8 resonator on a killer puzzle with ceil(sparsity * 81) random blanks (1.0: as published).
    method: "cage+cand"  rows, columns, boxes and cages (the solver of killer_sudoku.ipynb)
            "45 decoded" + the cells decoded by the 45 rule as givens
            "45 full"    + the extra cages of the 45 rule as units, and their sums restrict the candidates
    seed picks the givens; init_seed (default: seed) the codebook, initial vectors and cell order.
    Returns (solved_at, wrong, blanks): the first iteration whose read-out grid meets every row, column, box,
    cage and given (None if never), the number of cells of the final grid that differ from the solution, and the
    number of blank cells the dynamics had to fill."""
    torch.set_num_threads(1)                          # the sweep runs one process per core
    sd = with_givens(puzzle, sparsity, seed)
    init_seed = seed if init_seed is None else init_seed
    n = sd.n
    extra = {}
    if method != "cage+cand":
        decoded, extra = derive(puzzle)               # from the cages and sums only, not from the givens
        p = sd.puzzle.ravel().copy()
        for c, d in decoded.items():
            p[c] = d
        sd = replace(sd, puzzle=p.reshape(n, n))
        if method == "45 decoded":
            extra = {}

    torch.manual_seed(init_seed)                      # fixes the codebook and the random initial vectors
    codebook = torchhd.FHRRTensor.random(n, D)        # (n, D), row d - 1 = digit d
    puz = torch.as_tensor(sd.puzzle.ravel())
    blank = puz == 0
    blank_cells = sd.blank_cells.tolist()

    # units: rows, columns, boxes, cages, then the extra cages
    units = [u.tolist() for u in sd.units] + [cells.tolist() for cells in sd.cages]
    targets = [unit_target(sd, codebook, k) for k in range(3 * n)]
    targets += [bundle_target(codebook, sd.cage_combos[k]) for k in range(len(sd.cages))]
    cell_units = [ks + [3 * n + int(sd.cell_cage[c])] for c, ks in enumerate(sd.cell_units)]

    # candidates: missing from the row, column and box, and in a digit set of the cage (as "cage+cand")
    cand = torch.zeros(n * n, n, dtype=torch.bool)
    cage_digits = [set().union(*combos) for combos in sd.cage_combos]
    for c in blank_cells:
        ok = set(range(1, n + 1))
        for k in sd.cell_units[c]:
            ok &= set(sd.unit_missing[k])
        ok &= cage_digits[sd.cell_cage[c]]
        cand[c, torch.tensor(sorted(ok), dtype=torch.long) - 1] = True

    for cells, s in extra.items():
        blanks, assign = extra_assignments(sd, list(cells), s)
        if not blanks:
            continue
        k = len(units)
        units.append(list(cells))
        targets.append(bundle_target(codebook, sorted({tuple(sorted(t)) for t in assign})))
        for i, c in enumerate(blanks):
            cell_units[c] = cell_units[c] + [k]
            allowed = torch.zeros(n, dtype=torch.bool)
            allowed[torch.tensor(sorted({t[i] for t in assign}), dtype=torch.long) - 1] = True
            cand[c] &= allowed
    targets = torch.stack(targets)
    others = {(c, k): [o for o in units[k] if blank[o] and o != c] for c in blank_cells for k in cell_units[c]}

    X = codebook[puz.clamp(min=1) - 1].clone()
    X[blank] = torchhd.FHRRTensor.random(len(blank_cells), D)
    P = torch.zeros(n * n, n)
    g = torch.Generator().manual_seed(init_seed)
    solved_at = None
    grid = sd.puzzle
    for it in range(1, max_iters + 1):
        for idx in torch.randperm(len(blank_cells), generator=g).tolist():
            c = blank_cells[idx]
            msgs = [torchhd.bind(targets[k], torchhd.multibind(X[others[c, k]]).inverse())
                    if others[c, k] else targets[k] for k in cell_units[c]]
            residual = torchhd.normalize(torchhd.multibundle(torch.stack(msgs)))
            similarity = torchhd.cosine_similarity(residual, codebook).real.float()
            P[c] = torch.softmax((beta * similarity).masked_fill(~cand[c], float("-inf")), dim=0)
            X[c] = torchhd.normalize(torchhd.multibundle(codebook * P[c].unsqueeze(1)))
        grid = puz.clone()
        grid[blank] = P[blank].argmax(dim=1) + 1
        grid = grid.reshape(n, n).numpy()
        if sd.check(grid):
            solved_at = it
            break
    return solved_at, int((grid != sd.solution).sum()), len(blank_cells)


def _job(args):
    number, method, sparsity, seed = args
    return number, method, sparsity, seed, *solve(load_puzzle(number), method, sparsity, seed=seed)


def sweep(numbers, sparsities, seeds, csv_path, workers=None):
    """Every method on every puzzle, sparsity and seed (D = 10,000, beta = 2, at most 50 iterations); one CSV row
    per run: puzzle, method, sparsity, seed, solved_at, wrong, blanks."""
    import csv, multiprocessing as mp, os, time
    jobs = [(k, m, s, seed) for k in numbers for m in METHODS for s in sparsities for seed in range(seeds)]
    rows, t0 = [], time.time()
    with mp.get_context("fork").Pool(workers or max(1, (os.cpu_count() or 2) - 2)) as pool:
        for i, (k, m, s, seed, solved_at, wrong, blanks) in enumerate(pool.imap_unordered(_job, jobs), 1):
            rows.append(dict(puzzle=k, method=m, sparsity=s, seed=seed, solved_at=solved_at or "", wrong=wrong,
                             blanks=blanks))
            if i % 500 == 0 or i == len(jobs):
                print(f"{csv_path}: {i}/{len(jobs)} runs [{time.time() - t0:.0f}s]", flush=True)
    rows.sort(key=lambda r: (r["puzzle"], METHODS.index(r["method"]), r["sparsity"], r["seed"]))
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    from killer_sudoku_init import find_puzzles
    import json
    # puzzle 94: 100 seeds (givens, codebook, initial vectors, cell order) per sparsity
    sweep([94], [round(0.1 * i, 1) for i in range(1, 11)], 100, "results/killer_45_p94.csv")
    # the first 20 puzzles of difficulty 1, 4, 7 and 10 on the site, 20 seeds per sparsity
    numbers = {d: find_puzzles(difficulty=d, count=20) for d in (1, 4, 7, 10)}
    json.dump(numbers, open("results/killer_45_puzzles.json", "w"))
    sweep([k for d in numbers for k in numbers[d]], [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], 20,
          "results/killer_45_difficulty.csv")
