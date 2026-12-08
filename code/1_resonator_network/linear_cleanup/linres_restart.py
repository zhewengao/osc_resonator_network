# 9x9, clean-up CL (env; default linear without -I, W_C with its diagonal), up to 50 attempts of up to 50 iterations per puzzle:
# sparsity 0.05-0.70, D = 10, 100, 1000, 10000, seeds 0-99. Attempt 1 is the Phase 8 run (checked against
# phase8_linear.csv / phase8_new.csv); attempts 2-50 keep the puzzle and codebook and draw new initial vectors and update order.
# UPDATE (env; default "async" as Phase 8; "sync": all blank cells update together from the previous estimates).
import csv, os, time, multiprocessing as mp
from linres import solve_sudoku, make_puzzle
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "")   # the section's results/
CL = os.environ.get("CL", "linear_noI")
INIT = os.environ.get("INIT", "random")             # "superposition": a restart changes only the update order
UPDATE = os.environ.get("UPDATE", "async")
OUT = R + f"phase8_{CL}{'_superpos' if INIT == 'superposition' else ''}{'_sync' if UPDATE == 'sync' else ''}_restart50_9x9.csv"
N, DIMS, SEEDS, ITERS, ATT = 9, (10, 100, 1000, 10000), 100, 50, 50
LEVELS = [round(0.05 * i, 2) for i in range(1, 15)]
FIELDS = ["cleanup", "n", "sparsity", "dim", "seed", "solved", "attempt", "first", "attempt1_solved_at"]


def job(a):
    s, seed, dims = a
    sd = make_puzzle(n=N, sparsity=s, unique=True, seed=seed)
    rows = []
    for D in dims:
        first = att = None
        for k in range(ATT):
            it = solve_sudoku(N, s, D, ITERS, seed, cleanup=CL, sd=sd, attempt=k, init=INIT, update=UPDATE)
            if k == 0:
                it1 = it
            if it is not None:
                first, att = k * ITERS + it, k + 1
                break
        rows.append(dict(cleanup=CL, n=N, sparsity=s, dim=D, seed=seed, solved=int(att is not None),
                         attempt=att or 0, first=first or "", attempt1_solved_at=it1 or ""))
    return rows


done = set()
if os.path.exists(OUT):
    done = {(float(r["sparsity"]), int(r["dim"]), int(r["seed"])) for r in csv.DictReader(open(OUT))}
jobs = [(s, seed, [D for D in DIMS if (s, D, seed) not in done]) for s in reversed(LEVELS) for seed in range(SEEDS)]
jobs = [j for j in jobs if j[2]]                     # high sparsity (long jobs) first
t0, k, new = time.time(), 0, not os.path.exists(OUT)
with open(OUT, "a", newline="") as f, mp.get_context("fork").Pool(30) as pool:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    for rows in pool.imap_unordered(job, jobs, chunksize=1):
        w.writerows(rows); f.flush(); k += 1
        if k % 100 == 0 or k == len(jobs):
            print(f"{k}/{len(jobs)} puzzles  [{time.time() - t0:.0f} s]", flush=True)
print("all done", flush=True)
