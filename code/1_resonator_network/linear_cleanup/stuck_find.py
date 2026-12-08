# Step 1: puzzles at sparsity S where the D = 10000 run (linear clean-up without -I, asynchronous, random start,
# attempt 1) failed. Rerun it with a trace for 300 iterations: the grid it ends on, how many cells are wrong, and from
# which iteration on the grid no longer changes.
import multiprocessing as mp, os, pickle
import numpy as np, pandas as pd
from linres import solve_sudoku, make_puzzle
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "")   # the section's results/
S, DBIG, ITERS = 0.5, 10000, 300
d = pd.read_csv(R + "phase8_linear_noI_restart50_9x9.csv")
d["sparsity"] = d.sparsity.round(2)
piv = d[d.sparsity == S].pivot(index="seed", columns="dim", values="attempt1_solved_at")

# the new options leave the default run unchanged
chk = [(seed, D) for seed in range(6) for D in (100, 10000)]
same = sum(str(solve_sudoku(9, S, D, 50, seed, cleanup="linear_noI") or "nan") == str(piv.loc[seed, D]).replace(".0", "")
           for seed, D in chk)
print(f"default run reproduces the stored attempt 1 in {same} of {len(chk)} runs", flush=True)


def job(seed):
    sd = make_puzzle(n=9, sparsity=S, unique=True, seed=seed)
    tr = []
    solve_sudoku(9, S, DBIG, ITERS, seed, cleanup="linear_noI", sd=sd, trace=tr, stop=False)
    G = tr[-1]
    const_from = next(t for t in range(ITERS) if all((x == G).all() for x in tr[t:])) + 1
    return seed, G, int((G != sd.solution).sum()), const_from, int(sd.check(G))


fails = piv[piv[DBIG].isna()].index.tolist()
with mp.get_context("fork").Pool(30) as pool:
    out = pool.map(job, fails)
pickle.dump(out, open(R + "stuck_grids_9x9.pkl", "wb"))
print(f"{len(fails)} puzzles at sparsity {S} where D = {DBIG} failed (attempt 1)")
for seed, G, wrong, cf, ok in out:
    print(f"seed {seed:2d}: {wrong:2d} cells wrong, grid unchanged from iteration {cf:3d} to {ITERS}"
          f"{'  (solved later!)' if ok else ''}   D=100 attempt 1: {piv.loc[seed, 100]}")
