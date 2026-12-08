"""
Killer Sudoku puzzles from https://www.dailykillersudoku.com for the VSA / resonator experiments.

* The page embeds the puzzle as `new DKS.Puzzle({...})` with two base64 fields
  (URL-safe alphabet, '-' and '_'):
      board_base64:    [type] [size<<4 | (box_rows-1)<<2 | (box_cols-1)]
                       then per cell, row-major: [given digit (0 = blank)] [cage id]
                       then one byte per cage: its sum (indexed by cage id)
      solution_base64: [0] [same size byte] then n*n digits, row-major
* `KillerSudoku` extends `Sudoku`, so units, givens, missing digits, `show` etc.
  work unchanged; it adds the cages (flat cell indices) and their sums.
* Pages are cached as JSON in `puzzles/` so each puzzle is downloaded once.
* The site's puzzles have no givens (sparsity 1.0); `with_givens` reveals part of the
  solution so the success rate can be swept over sparsity as for classic Sudoku.
* Per cage, like the per-unit G_u / M_u: the givens, the blank cells and every set of
  distinct digits the blank cells can hold (`cage_combos`).
"""
from __future__ import annotations

import base64
import itertools
import json
import math
import re
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from sudoku_init import Sudoku, make_units

URL = "https://www.dailykillersudoku.com/puzzle/{number}"
SEARCH_URL = "https://www.dailykillersudoku.com/search?d={difficulty}&so=0&t=2&tmin=0&p={page}"   # t=2: killer only
CACHE_DIR = Path(__file__).parent / "puzzles"
KILLER_SUDOKU = 1     # board type byte for a plain killer sudoku


@dataclass
class KillerSudoku(Sudoku):
    cages: list[np.ndarray]   # per cage, flat cell indices
    cage_sums: np.ndarray     # (n_cages,)
    number: int               # puzzle number on the site
    date: str
    difficulty: int           # 1..10 on the site

    @property
    def cage_grid(self) -> np.ndarray:
        """(n, n) cage id of every cell."""
        g = np.empty(self.n * self.n, dtype=int)
        for k, cells in enumerate(self.cages):
            g[cells] = k
        return g.reshape(self.n, self.n)

    @property
    def cell_cage(self) -> np.ndarray:
        """For each flat cell index, the id of its cage."""
        return self.cage_grid.ravel()

    @property
    def cage_givens(self) -> list[list[int]]:
        """Digits given in each cage."""
        p = self.puzzle.ravel()
        return [sorted(int(p[c]) for c in cells if p[c]) for cells in self.cages]

    @property
    def cage_blanks(self) -> list[list[int]]:
        """Flat indices of the blank cells in each cage."""
        p = self.puzzle.ravel()
        return [[int(c) for c in cells if p[c] == 0] for cells in self.cages]

    @property
    def cage_combos(self) -> list[list[tuple[int, ...]]]:
        """Per cage, every set of distinct digits its blank cells can hold: digits not given in the
        cage that add up to the cage sum minus its givens. (A row is the case with one set, M_u.)"""
        out = []
        for given, blanks, s in zip(self.cage_givens, self.cage_blanks, self.cage_sums):
            free = sorted(set(range(1, self.n + 1)) - set(given))
            out.append([combo for combo in itertools.combinations(free, len(blanks))
                        if sum(combo) == s - sum(given)])
        return out

    def check(self, grid) -> bool:
        """True if `grid` is a valid filled grid that keeps every given and meets every cage sum."""
        g = np.asarray(grid).ravel()
        sums_ok = all(g[c].sum() == s and len(set(g[c].tolist())) == len(c)
                      for c, s in zip(self.cages, self.cage_sums))
        return super().check(grid) and sums_ok

    def show_cages(self) -> str:
        """The cage id of each cell, then each cage's sum and cells as (row, col)."""
        w = len(str(len(self.cages) - 1))
        grid = "\n".join(" ".join(str(k).rjust(w) for k in row) for row in self.cage_grid)
        rows = [f"cage {k:>{w}}  sum {int(s):2d}  cells {[divmod(int(c), self.n) for c in cells]}"
                for k, (cells, s) in enumerate(zip(self.cages, self.cage_sums))]
        return grid + "\n\n" + "\n".join(rows)


def _b64(s: str) -> list[int]:
    return list(base64.b64decode(s.replace("-", "+").replace("_", "/")))


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def find_puzzles(difficulty: int, count: int, cache: bool = True) -> list[int]:
    """Numbers of the first `count` killer sudokus (not greater-than) of a difficulty, oldest first,
    from the site's search. The list is cached so the same puzzles are used every time."""
    path = CACHE_DIR / f"search_d{difficulty}_{count}.json"
    if cache and path.exists():
        return json.loads(path.read_text())
    numbers: list[int] = []
    page = 1
    while len(numbers) < count:
        html = _get(SEARCH_URL.format(difficulty=difficulty, page=page))
        found = [int(k) for k in dict.fromkeys(re.findall(r'href="/puzzle/(\d+)"', html))]
        if not found:
            break
        numbers += [k for k in found if k not in numbers]
        page += 1
    numbers = numbers[:count]
    if cache:
        CACHE_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(numbers))
    return numbers


def fetch_puzzle_json(number: int, cache: bool = True) -> dict:
    """The raw `DKS.Puzzle` JSON for puzzle `number`, from the cache or the website."""
    path = CACHE_DIR / f"dks_{number}.json"
    if cache and path.exists():
        return json.loads(path.read_text())
    html = _get(URL.format(number=number))
    m = re.search(r"new DKS\.Puzzle\((\{.*?\})\);", html)
    if m is None:
        raise ValueError(f"no puzzle data found on {URL.format(number=number)}")
    data = json.loads(m.group(1))
    if cache:
        CACHE_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(data, indent=1))
    return data


def parse_puzzle(data: dict) -> KillerSudoku:
    """Decode the `DKS.Puzzle` JSON into a KillerSudoku."""
    board = _b64(data["board_base64"])
    kind, shape = board[0] & 0x0F, board[1]
    if board[0] >> 4 != 0 or kind != KILLER_SUDOKU:
        raise ValueError(f"puzzle {data['id']} is type {kind}; only plain killer sudoku ({KILLER_SUDOKU}) is supported")
    n = shape >> 4
    b_rows, b_cols = 1 + ((shape >> 2) & 3), 1 + (shape & 3)
    if b_rows * b_cols != n or b_rows != math.isqrt(n) or b_cols != b_rows:
        raise ValueError(f"puzzle {data['id']}: {n}x{n} with {b_rows}x{b_cols} boxes is not supported")

    N = n * n
    cells = np.array(board[2:2 + 2 * N]).reshape(N, 2)
    givens, cage_of = cells[:, 0], cells[:, 1]
    n_cages = int(cage_of.max()) + 1
    cage_sums = np.array(board[2 + 2 * N:2 + 2 * N + n_cages])
    if len(cage_sums) != n_cages:
        raise ValueError(f"puzzle {data['id']}: expected {n_cages} cage sums, got {len(cage_sums)}")
    cages = [np.flatnonzero(cage_of == k) for k in range(n_cages)]

    sol = _b64(data["solution_base64"])
    solution = np.array(sol[2:2 + N]).reshape(n, n)

    sd = KillerSudoku(n=n, solution=solution, puzzle=givens.reshape(n, n), units=make_units(n),
                      sparsity=float(np.mean(givens == 0)), seed=None,
                      cages=cages, cage_sums=cage_sums, number=int(data["id"]),
                      date=data.get("date", ""), difficulty=int(data.get("difficulty", 0)))
    if not sd.check(solution):
        raise ValueError(f"puzzle {data['id']}: the stored solution does not satisfy the decoded puzzle")
    return sd


def load_puzzle(number: int, cache: bool = True) -> KillerSudoku:
    """Killer Sudoku number `number` from dailykillersudoku.com."""
    return parse_puzzle(fetch_puzzle_json(number, cache=cache))


def with_givens(sd: KillerSudoku, sparsity: float, seed: int | None = None) -> KillerSudoku:
    """Copy of `sd` that gives every cell of the solution except ceil(sparsity * n^2) random blanks.
    sparsity = 1.0 is the puzzle as published (no givens)."""
    if not 0.0 <= sparsity <= 1.0:
        raise ValueError("sparsity must be in [0, 1]")
    rng = np.random.default_rng(seed)
    N = sd.n * sd.n
    k = math.ceil(sparsity * N - 1e-9)          # number of blanks, as in make_puzzle
    puz = sd.solution.ravel().copy()
    puz[rng.choice(N, size=k, replace=False)] = 0
    return replace(sd, puzzle=puz.reshape(sd.n, sd.n), sparsity=sparsity, seed=seed)


def load_puzzles(numbers, cache: bool = True) -> list[KillerSudoku]:
    return [load_puzzle(k, cache=cache) for k in numbers]
