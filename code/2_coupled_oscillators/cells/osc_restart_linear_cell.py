import warnings as _w
_w.filterwarnings("ignore")

# Experiment 1 for the LINEAR clean-up WITH RESTARTS, as the resonator with restarts: an attempt that
# has no valid grid at t1 is restarted with new random initial phases of the blank cells and the same codebook and
# givens (restart_batch), up to OSC_ATTEMPTS attempts in total. Attempt 0 is the run of E1S_CSV.
OSC_ATTEMPTS = RES_TOTAL // RES_ITERS                     # 10, as the resonator: 500 iterations in attempts of 50
E1SR_CSV = OUT / "e1_success_linear_restart.csv"
E1SR_FIELDS = ["solver", "sparsity", "blanks", "seed", "run", "solved", "ever", "first", "attempt", "solved_a0"]
E1L_BASE = ["Oscillators, Hebbian", f"Oscillators, Hebbian + SHIL ($Q={Q}$), discrete codebook"]   # linear clean-up
E1SR_SOLVERS = {name + " + restart": dict(SOLVERS[name], attempts=OSC_ATTEMPTS) for name in E1L_BASE}


def solve_osc_restart(pzs, spec):
    """One row per run. solved: valid grid at the end (t1) of some attempt; attempt: the attempt that solved it
    (1-based; 0 if none); first: time of the first valid read-out over all attempts, attempt a starting at a * t1
    (-1 if never); solved_a0: solved by attempt 0 alone (= the run without restarts)."""
    cfg = osc_cfg(spec["coupling"], spec["shil"], **spec.get("changes", {}))
    codebook_q = cfg.Q if spec.get("discrete_codebook") else None
    batch, meta = make_batch(pzs, spec.get("dim"), codebook_q)
    n = len(meta)
    solved, ever = np.zeros(n, bool), np.zeros(n, bool)
    first, attempt, solved_a0 = np.full(n, -1.0), np.zeros(n, int), np.zeros(n, bool)
    for a in range(spec["attempts"]):
        valid = run_oscillators(batch if a == 0 else restart_batch(batch, meta, pzs, a), cfg)
        todo = ~solved                                       # only runs still unsolved take this attempt
        hit = todo & ~ever & valid.any(1)
        first = np.where(hit, a * cfg.t1 + valid.argmax(1) * cfg.read_every, first)
        ever |= todo & valid.any(1)
        now = todo & valid[:, -1]
        attempt = np.where(now, a + 1, attempt)
        solved |= now
        if a == 0:
            solved_a0 = valid[:, -1].copy()
        if solved.all():
            break
    return [dict(seed=s, run=r, solved=int(a), ever=int(b), first=float(c), attempt=int(d), solved_a0=int(e))
            for (s, r), a, b, c, d, e in zip(meta, solved, ever, first, attempt, solved_a0)]


def run_e1_restart():
    done = {(r["solver"], float(r["sparsity"])) for r in read_csv(E1SR_CSV)}
    ref = {(r["solver"], float(r["sparsity"]), int(r["seed"]), int(r["run"])): int(r["solved"])
           for r in read_csv(E1_CSV)}                        # the runs without restarts, for the check of attempt 0
    new = not E1SR_CSV.exists() or E1SR_CSV.stat().st_size == 0
    with open(E1SR_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=E1SR_FIELDS)
        if new:
            w.writeheader()
        for name, spec in E1SR_SOLVERS.items():              # all sparsities without SHIL first (faster)
            base = name[: -len(" + restart")]
            for s in SPARSITIES:
                if (name, s) in done:
                    continue
                pzs = puzzles(s)
                t0, rows = time.time(), []
                for a in range(0, len(pzs), CHUNK):
                    rows += solve_osc_restart(pzs[a:a + CHUNK], spec)
                for r in rows:
                    w.writerow(dict(solver=name, sparsity=s, blanks=len(pzs[0]["blank"]), **r))
                f.flush()
                mism = sum(r["solved_a0"] != ref[base, s, r["seed"], r["run"]] for r in rows)
                by_a = np.bincount([r["attempt"] for r in rows], minlength=OSC_ATTEMPTS + 1)
                cum = np.cumsum(by_a[1:]) / len(rows) * 100
                print(f"{name:60s} sparsity {s:<4} attempt 0 alone {100 * np.mean([r['solved_a0'] for r in rows]):5.1f}% "
                      f"(mismatch with E1: {mism}), with restarts {100 * np.mean([r['solved'] for r in rows]):5.1f}%  "
                      f"cumulative by attempt: {' '.join(f'{c:.1f}' for c in cum)}  ({time.time() - t0:.0f} s)",
                      flush=True)


print(f"== {E1SR_CSV}: {list(E1SR_SOLVERS)}, up to {OSC_ATTEMPTS} attempts", flush=True)
run_e1_restart()
print("all done", flush=True)
