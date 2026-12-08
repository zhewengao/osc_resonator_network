"""
Random Sudoku puzzles for the VSA / resonator experiments.

* Grid size n = b*b (4x4 by default; 9x9 and 16x16 also work).
* `sparsity` = fraction of cells left blank (the ONN paper's eta):
      4x4, sparsity 0.25 -> 4 blanks, 12 givens
      4x4, sparsity 0.50 -> 8 blanks,  8 givens
* Digits are 1..n and a blank is 0. Codebook row for digit d = d - 1.
* By default (unique=True) every puzzle has exactly one solution: givens are removed
  one at a time in random order, keeping a cell whenever its removal would allow a
  second solution. A unique puzzle needs >= 4 givens (4x4) or >= 17 givens (9x9),
  and in practice 9x9 is reachable up to sparsity ~0.7.
* Also builds the unit structure (rows, columns, boxes) with, per unit,
  the givens G_u, the missing digits M_u and the blank cells: exactly what
  the targets T_u and the messages need.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def make_units(n: int) -> np.ndarray:
    """(3n, n) array of flat cell indices: n rows, then n columns, then n boxes."""
    b = math.isqrt(n)
    assert b * b == n, "n must be a perfect square (4, 9, 16, ...)"
    rows = [[r * n + c for c in range(n)] for r in range(n)]
    cols = [[r * n + c for r in range(n)] for c in range(n)]
    boxes = [[(br + i) * n + bc + j for i in range(b) for j in range(b)]
             for br in range(0, n, b) for bc in range(0, n, b)]
    return np.array(rows + cols + boxes)


def unit_names(n: int) -> list[str]:
    return ([f"row {i + 1}" for i in range(n)] + [f"col {i + 1}" for i in range(n)]
            + [f"box {i + 1}" for i in range(n)])


def _peers(units: np.ndarray, N: int) -> list[np.ndarray]:
    peers = [set() for _ in range(N)]
    for u in units:
        for c in u:
            peers[c].update(u.tolist())
    return [np.array(sorted(p - {c})) for c, p in enumerate(peers)]


def _search(grid: np.ndarray, n: int, peers, rng=None, limit: int = 1,
            max_nodes: int | None = None) -> list[np.ndarray]:
    """Backtracking, most-constrained cell first. Returns up to `limit` solutions.
    With `rng`, digits are tried in random order (used to generate random grids).
    With `max_nodes`, gives up (returns what it has) after that many placements."""
    g = grid.copy()
    sols: list[np.ndarray] = []
    nodes = 0

    def candidates(i):
        used = set(g[peers[i]].tolist())
        return [d for d in range(1, n + 1) if d not in used]

    def rec() -> bool:
        nonlocal nodes
        blanks = np.flatnonzero(g == 0)
        if blanks.size == 0:
            sols.append(g.copy())
            return len(sols) >= limit
        best, cand = None, None
        for i in blanks:
            c = candidates(i)
            if best is None or len(c) < len(cand):
                best, cand = i, c
                if len(c) <= 1:
                    break
        if rng is not None:
            cand = rng.permutation(cand).tolist()
        for d in cand:
            nodes += 1
            if max_nodes is not None and nodes > max_nodes:
                return True
            g[best] = d
            if rec():
                return True
        g[best] = 0
        return False

    rec()
    return sols


@dataclass
class Sudoku:
    n: int
    solution: np.ndarray   # (n, n), digits 1..n
    puzzle: np.ndarray     # (n, n), digits 1..n, 0 = blank
    units: np.ndarray      # (3n, n), flat cell indices
    sparsity: float
    seed: int | None

    # cells
    @property
    def blank_mask(self) -> np.ndarray:
        """(n, n) bool, True where the cell is blank."""
        return self.puzzle == 0

    @property
    def blank_cells(self) -> np.ndarray:
        """Flat indices of the blank cells."""
        return np.flatnonzero(self.puzzle.ravel() == 0)

    @property
    def cell_units(self) -> list[list[int]]:
        """For each flat cell index, the ids of the 3 units containing it."""
        out = [[] for _ in range(self.n * self.n)]
        for k, u in enumerate(self.units):
            for c in u:
                out[c].append(k)
        return out

    # units
    @property
    def unit_givens(self) -> list[list[int]]:
        """G_u: digits given in each unit."""
        p = self.puzzle.ravel()
        return [sorted(int(p[c]) for c in u if p[c]) for u in self.units]

    @property
    def unit_missing(self) -> list[list[int]]:
        """M_u: digits the blank cells of each unit must hold together."""
        full = set(range(1, self.n + 1))
        return [sorted(full - set(g)) for g in self.unit_givens]

    @property
    def unit_blanks(self) -> list[list[int]]:
        """Flat indices of the blank cells in each unit."""
        p = self.puzzle.ravel()
        return [[int(c) for c in u if p[c] == 0] for u in self.units]

    # checking and printing
    def check(self, grid) -> bool:
        """True if `grid` is a valid filled grid that keeps every given."""
        g = np.asarray(grid).ravel()
        p = self.puzzle.ravel()
        valid = all(len(set(g[u].tolist())) == self.n for u in self.units)
        keeps = bool(np.all((p == 0) | (g == p)))
        return valid and keeps and bool(np.all(g > 0))

    def show(self, grid=None) -> str:
        g = self.puzzle if grid is None else np.asarray(grid).reshape(self.n, self.n)
        b = math.isqrt(self.n)
        w = len(str(self.n))
        lines = []
        for r in range(self.n):
            if r and r % b == 0:
                lines.append("-+-".join(["-" * (b * (w + 1) - 1)] * b))
            cells = [str(v).rjust(w) if v else ".".rjust(w) for v in g[r]]
            lines.append(" | ".join(" ".join(cells[i:i + b]) for i in range(0, self.n, b)))
        return "\n".join(lines)

    def summary(self) -> str:
        names = unit_names(self.n)
        rows = [f"{names[k]:7s} givens {self.unit_givens[k]}  missing {self.unit_missing[k]}  "
                f"blank cells {self.unit_blanks[k]}" for k in range(len(self.units))]
        return "\n".join(rows)

    def to_torch(self, device=None) -> dict:
        """Everything as torch tensors (digits stay 1..n, blank = 0)."""
        import torch
        return {
            "puzzle": torch.as_tensor(self.puzzle, dtype=torch.long, device=device),
            "solution": torch.as_tensor(self.solution, dtype=torch.long, device=device),
            "blank_mask": torch.as_tensor(self.blank_mask, device=device),
            "units": torch.as_tensor(self.units, dtype=torch.long, device=device),
        }


MIN_GIVENS = {4: 4, 9: 17}      # fewest givens of a uniquely solvable puzzle (proven); 16x16 unknown


def _count_solutions(puz: np.ndarray, n: int, units: np.ndarray, peers, limit: int = 2) -> int:
    """Number of solutions of `puz`, stopping at `limit`. Candidates are bitmasks; before every guess it
    applies the two standard deductions until nothing changes: a fixed digit leaves its peers, and a digit
    with one place left in a unit goes there. Much faster than _search on large, sparse grids."""
    N = n * n
    full = (1 << n) - 1
    unit_list = [u.tolist() for u in units]
    peer_list = [p.tolist() for p in peers]
    cand = [full] * N
    for c in range(N):
        if puz[c]:
            cand[c] = 1 << (int(puz[c]) - 1)

    def propagate(cand):
        changed = True
        while changed:
            changed = False
            for c in range(N):                                 # a fixed digit leaves its peers
                m = cand[c]
                if m == 0:
                    return False
                if m & (m - 1) == 0:
                    for o in peer_list[c]:
                        if cand[o] & m:
                            cand[o] &= ~m
                            if cand[o] == 0:
                                return False
                            changed = True
            for u in unit_list:                                # a digit with one place left goes there
                for d in range(n):
                    bit = 1 << d
                    where = [c for c in u if cand[c] & bit]
                    if not where:
                        return False
                    if len(where) == 1 and cand[where[0]] != bit:
                        cand[where[0]] = bit
                        changed = True
        return True

    count = 0

    def rec(cand):
        nonlocal count
        if not propagate(cand):
            return
        best, best_k = -1, n + 1
        for c in range(N):
            k = bin(cand[c]).count("1")
            if 1 < k < best_k:
                best, best_k = c, k
        if best < 0:                                           # every cell fixed: a solution
            count += 1
            return
        m = cand[best]
        while m and count < limit:
            bit = m & -m
            m ^= bit
            nxt = cand.copy()
            nxt[best] = bit
            rec(nxt)

    rec(cand)
    return min(count, limit)


def _dig_unique(sol: np.ndarray, n: int, units, peers, k: int, rng, orders: int = 5) -> np.ndarray | None:
    """Blank k cells of the solved grid `sol` so that exactly one solution remains: remove givens one at a
    time in random order, putting a given back whenever its removal would allow a second solution.
    Tries `orders` random orders; None if every order gets stuck before k blanks."""
    for _ in range(orders):
        puz = sol.copy()
        blanks = 0
        for c in rng.permutation(n * n):
            if blanks == k:
                break
            puz[c] = 0
            if _count_solutions(puz, n, units, peers, limit=2) == 1:
                blanks += 1
            else:
                puz[c] = sol[c]
        if blanks == k:
            return puz
    return None


def make_puzzle(n: int = 4, sparsity: float = 0.5, unique: bool = True,
                seed: int | None = None, max_tries: int = 1000) -> Sudoku:
    """Random solved grid with ceil(sparsity * n^2) blank cells.
    unique=False: blank random cells (any number of solutions).
    unique=True: remove givens one at a time while exactly one solution remains (_dig_unique);
    try up to min(max_tries, 20) solved grids."""
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    rng = np.random.default_rng(seed)
    units = make_units(n)
    N = n * n
    peers = _peers(units, N)
    k = math.ceil(sparsity * N - 1e-9)          # number of blanks
    if unique and n in MIN_GIVENS and N - k < MIN_GIVENS[n]:
        raise ValueError(f"a unique {n}x{n} puzzle needs at least {MIN_GIVENS[n]} givens; "
                         f"sparsity {sparsity} leaves {N - k}")
    for _ in range(min(max_tries, 20) if unique else max_tries):
        # random backtracking on an empty 16x16 grid can run for hours on an
        # unlucky branch, so cap it and restart with fresh random choices
        sols = _search(np.zeros(N, dtype=int), n, peers, rng=rng, limit=1, max_nodes=100_000)
        if not sols:
            continue
        sol = sols[0]
        if not unique:
            puz = sol.copy()
            puz[rng.choice(N, size=k, replace=False)] = 0
        else:
            puz = _dig_unique(sol, n, units, peers, k, rng)
            if puz is None:
                continue
        return Sudoku(n, sol.reshape(n, n), puz.reshape(n, n), units, sparsity, seed)
    raise RuntimeError(f"no unique {n}x{n} puzzle with {k} blanks found; lower the sparsity or set unique=False")


def make_puzzles(count: int, n: int = 4, sparsity: float = 0.5, unique: bool = True,
                 seed: int = 0) -> list[Sudoku]:
    """`count` reproducible puzzles (seeds seed, seed+1, ...)."""
    return [make_puzzle(n, sparsity, unique, seed + i) for i in range(count)]

