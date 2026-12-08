# Phase 8 grid with the linear clean-up: 4x4, 9x9, 16x16; sparsity 0.05-0.70; D = 10, 100, 1000, 10000; seeds 0-99;
# up to 50 iterations; cleanup "linear" (W_C with -I) and "linear_noI". One job per puzzle (generated once, used for
# every D and clean-up). Every level is run (no stop at the first 0% level). Appends to the CSV, so it can resume.
import csv, os, time, multiprocessing as mp
from linres import solve_sudoku, make_puzzle
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "phase8_linear.csv")
SIZES, DIMS, SEEDS, ITERS = (4, 9, 16), (10, 100, 1000, 10000), 100, 50
LEVELS = [round(0.05 * i, 2) for i in range(1, 15)]
MAX_S = {4: 0.7, 9: 0.7, 16: 0.6}    # 16x16 above 0.6: unique puzzles take too long to generate; 0% from 0.5 on (as Phase 8, which skipped them)
CLEANUPS = ("linear", "linear_noI")
FIELDS = ["cleanup", "n", "sparsity", "dim", "seed", "solved_at"]


def job(a):
    n, s, seed, todo = a
    sd = make_puzzle(n=n, sparsity=s, unique=True, seed=seed)
    return [dict(cleanup=cl, n=n, sparsity=s, dim=D, seed=seed, solved_at=solve_sudoku(n, s, D, ITERS, seed, cleanup=cl, sd=sd) or "")
            for cl, D in todo]


done = set()
if os.path.exists(OUT):
    done = {(r["cleanup"], int(r["n"]), float(r["sparsity"]), int(r["dim"]), int(r["seed"])) for r in csv.DictReader(open(OUT))}
jobs = []
for s in LEVELS:
    for n in sorted(SIZES, key=lambda n: -n):                 # 16x16 first: the longest jobs start early
        if s > MAX_S[n]:
            continue
        for seed in range(SEEDS):
            todo = [(cl, D) for cl in CLEANUPS for D in DIMS if (cl, n, s, D, seed) not in done]
            if todo:
                jobs.append((n, s, seed, todo))
t0, k = time.time(), 0
new = not os.path.exists(OUT)
with open(OUT, "a", newline="") as f, mp.get_context("fork").Pool(30) as pool:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    for rows in pool.imap_unordered(job, jobs, chunksize=1):
        w.writerows(rows); f.flush(); k += 1
        if k % 300 == 0 or k == len(jobs):
            print(f"{k}/{len(jobs)} puzzles  [{time.time() - t0:.0f} s]", flush=True)
print("all done", flush=True)
