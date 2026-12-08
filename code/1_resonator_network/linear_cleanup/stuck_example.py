# Step 3: full traces for one stuck grid (puzzle seed 22, sparsity 0.5): read-out grid and P after every iteration,
# 100 iterations without stopping at the solution, D = 10, 100, 1000, 10000, codebooks 7000-7019 (as step 2).
import multiprocessing as mp, os, pickle
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "")   # the section's results/
import numpy as np
from linres import solve_sudoku, make_puzzle
SEED, S, ITERS, NCB = 22, 0.5, 100, 20
G = {s: g for s, g, *_ in pickle.load(open(R + "stuck_grids_9x9.pkl", "rb"))}[SEED]


def job(a):
    D, k = a
    sd = make_puzzle(n=9, sparsity=S, unique=True, seed=SEED)
    tr, tp = [], []
    it = solve_sudoku(9, S, D, ITERS, 7000 + k, cleanup="linear_noI", sd=sd, init="grid", start_grid=G, trace=tr,
                      trace_p=tp, stop=False)
    return D, k, it, np.array(tr), np.array(tp)


with mp.get_context("fork").Pool(30) as pool:
    out = pool.map(job, [(D, k) for D in (10, 100, 1000, 10000) for k in range(NCB)])
sd = make_puzzle(n=9, sparsity=S, unique=True, seed=SEED)
pickle.dump(dict(seed=SEED, G=G, solution=sd.solution, puzzle=sd.puzzle, runs=out), open(R + "stuck_example_seed22.pkl", "wb"))
for D, k, it, tr, tp in out:
    wrong = (tr != sd.solution).sum((1, 2))
    print(f"D={D:5d} cb={k:2d} first solved {str(it):4s} wrong: " + "".join(f"{w:x}" if w < 16 else "+" for w in wrong[:60]))
