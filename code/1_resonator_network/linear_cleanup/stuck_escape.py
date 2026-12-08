# Step 2: start from each stuck grid G of step 1 (every blank cell = the codeword of its digit in G) and run the same
# solver (linear clean-up without -I, asynchronous) with D = 10 ... 10000, 20 codebooks per D (seeds 7000-7019; each
# also sets the update order), up to 200 iterations: does the read-out leave G, does it reach the solution?
import csv, multiprocessing as mp, os, pickle, time
import numpy as np
from linres import solve_sudoku, make_puzzle
S, ITERS, NCB = 0.5, 200, 20
DLIST = (10, 30, 100, 300, 1000, 3000, 10000)
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "")   # the section's results/
OUT = R + "stuck_escape_9x9.csv"
stuck = pickle.load(open(R + "stuck_grids_9x9.pkl", "rb"))


def job(a):
    seed, G, D, k = a
    sd = make_puzzle(n=9, sparsity=S, unique=True, seed=seed)
    tr = []
    it = solve_sudoku(9, S, D, ITERS, 7000 + k, cleanup="linear_noI", sd=sd, init="grid", start_grid=G, trace=tr)
    moved = [t for t, x in enumerate(tr, 1) if (x != G).any()]
    wrong = [int((x != sd.solution).sum()) for x in tr]
    return dict(seed=seed, dim=D, codebook=k, stuck_wrong=int((G != sd.solution).sum()), left=int(bool(moved)),
                left_at=moved[0] if moved else "", solved_at=it or "", min_wrong=min(wrong), last_wrong=wrong[-1])


jobs = [(seed, G, D, k) for D in reversed(DLIST) for seed, G, *_ in stuck for k in range(NCB)]
t0 = time.time()
with open(OUT, "w", newline="") as f, mp.get_context("fork").Pool(30) as pool:
    w = csv.DictWriter(f, fieldnames=["seed", "dim", "codebook", "stuck_wrong", "left", "left_at", "solved_at",
                                      "min_wrong", "last_wrong"])
    w.writeheader()
    for i, row in enumerate(pool.imap_unordered(job, jobs, chunksize=4), 1):
        w.writerow(row)
        if i % 2000 == 0 or i == len(jobs):
            print(f"{i}/{len(jobs)} runs [{time.time() - t0:.0f} s]", flush=True)
print("all done", flush=True)
