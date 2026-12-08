import warnings as _w
_w.filterwarnings("ignore")

# Restarts up to 50 attempts at sparsity 0.4-0.7 (the published CSV was written in two runs, 0.5-0.7 and then 0.4;
# same rule as before: new initial phases of the blank cells, the same
# codebook and givens; the resonator also new update orders). Attempt a is seeded by (puzzle seed, run, 2026, a), so
# attempts 1-10 are those already in the CSVs: the state after attempt 10 is read from them and only the runs still
# unsolved take attempts 11-50, packed into batches of B runs (padded, so that every batch has the same shape).
ATT, B = 50, CHUNK * RUNS
R50_SPARSITIES = [0.4, 0.5, 0.6, 0.7]
R50_CSV = OUT / "e1_success_restart50.csv"
R50_FIELDS = ["solver", "sparsity", "blanks", "seed", "run", "solved", "ever", "first", "attempt"]
SH = f"Oscillators, Hebbian + SHIL ($Q={Q}$), discrete codebook"
SS = f"Oscillators, softmax + SHIL ($Q={Q}$), discrete codebook"
R50 = [   # (name, spec, CSV with attempts 1-10); fast ones first
    ("Oscillators, Hebbian + restart", SOLVERS["Oscillators, Hebbian"], OUT / "e1_success_linear_restart.csv"),
    ("Oscillators, softmax + restart", E1S_SOLVERS["Oscillators, softmax"], OUT / "e1_success_softmax_size_restart.csv"),
    ("Resonator (async., softmax) + restart", SOLVERS["Resonator (async., softmax)"], E1_CSV),
    (SH + " + restart", SOLVERS[SH], OUT / "e1_success_linear_restart.csv"),
    (SS + " + restart", E1S_SOLVERS[SS], OUT / "e1_success_softmax_size_restart.csv"),
]


def attempt_valid(batch, meta, pzs, idx, a, spec, cfg):
    """Validity of attempt a (0-based) for the runs idx, in padded batches of B: (len(idx), read-outs or iterations)."""
    out = []
    for k in range(0, len(idx), B):
        part = idx[k:k + B]
        pad = part + [part[-1]] * (B - len(part))
        sub = {key: v[pad] for key, v in batch.items()}
        rb = restart_batch(sub, [meta[i] for i in pad], pzs, a)
        v = run_resonator(rb, spec.get("update", "async")) if spec["kind"] == "resonator" else run_oscillators(rb, cfg)
        out.append(v[:len(part)])
    return np.concatenate(out)


def run_restart50():
    done = {(r["solver"], float(r["sparsity"])) for r in read_csv(R50_CSV)}
    new = not R50_CSV.exists() or R50_CSV.stat().st_size == 0
    with open(R50_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=R50_FIELDS)
        if new:
            w.writeheader()
        for name, spec, prev_csv in R50:
            res = spec["kind"] == "resonator"
            cfg = None if res else osc_cfg(spec["coupling"], spec["shil"], **spec.get("changes", {}))
            codebook_q = cfg.Q if (cfg is not None and spec.get("discrete_codebook")) else None
            prev_rows = read_csv(prev_csv)
            for s in R50_SPARSITIES:
                if (name, s) in done:
                    continue
                t0 = time.time()
                pzs = puzzles(s)
                batch, meta = make_batch(pzs, spec.get("dim"), codebook_q)
                prev = {(int(r["seed"]), int(r["run"])): r for r in prev_rows
                        if r["solver"] == name and float(r["sparsity"]) == s}
                assert len(prev) == len(meta), (name, s, len(prev))
                P = [prev[m] for m in meta]
                solved = np.array([r["solved"] == "1" for r in P])
                ever = np.array([r["ever"] == "1" for r in P])
                first = np.array([float(r["first"]) for r in P])
                if res:
                    attempt = np.where(solved, np.ceil(first / RES_ITERS), 0).astype(int)
                else:
                    attempt = np.array([int(r["attempt"]) for r in P])
                if s == R50_SPARSITIES[0]:                   # check: attempt 10 again gives what the CSV says
                    idx = [i for i in range(len(meta)) if attempt[i] in (0, 10)]
                    if idx:
                        v = attempt_valid(batch, meta, pzs, idx, 9, spec, cfg)
                        now = v.any(1) if res else v[:, -1]
                        print(f"  check attempt 10, {name}, {s}: {int(np.sum(now != (attempt[idx] == 10)))} "
                              f"mismatches of {len(idx)}", flush=True)
                for a in range(10, ATT):
                    idx = [int(i) for i in np.nonzero(~solved)[0]]
                    if not idx:
                        break
                    v = attempt_valid(batch, meta, pzs, idx, a, spec, cfg)
                    for j, i in enumerate(idx):
                        if res:
                            if v[j].any():
                                solved[i] = ever[i] = True
                                first[i], attempt[i] = a * RES_ITERS + int(v[j].argmax()) + 1, a + 1
                        else:
                            if v[j].any() and not ever[i]:
                                ever[i], first[i] = True, a * cfg.t1 + int(v[j].argmax()) * cfg.read_every
                            if v[j, -1]:
                                solved[i], attempt[i] = True, a + 1
                for (sd, rn), a_, b_, c_, d_ in zip(meta, solved, ever, first, attempt):
                    w.writerow(dict(solver=name, sparsity=s, blanks=len(pzs[0]["blank"]), seed=sd, run=rn,
                                    solved=int(a_), ever=int(b_), first=float(c_), attempt=int(d_)))
                f.flush()
                cum = np.cumsum(np.bincount(attempt, minlength=ATT + 1)[1:]) / len(meta) * 100
                print(f"{name:64s} {s}: after 1/10/20/30/40/50 attempts "
                      + " ".join(f"{cum[k - 1]:5.1f}" for k in (1, 10, 20, 30, 40, 50))
                      + f"   ({time.time() - t0:.0f} s)", flush=True)


print(f"== {R50_CSV}: up to {ATT} attempts, sparsity {R50_SPARSITIES}", flush=True)
run_restart50()
print("all done", flush=True)
