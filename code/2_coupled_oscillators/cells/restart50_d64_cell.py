import warnings as _w
_w.filterwarnings("ignore")

# Experiment 1 at D = 64 with restarts: the four coupled-oscillator solvers of fig_sparsity_restart50_2panel (linear =
# Hebbian and softmax clean-up with the size, each without SHIL (uniform codebook) and with SHIL (discretized codebook)),
# every sparsity, the same puzzles and runs, up to 50 attempts per run (restart: new initial phases of the blank cells
# from (puzzle seed, run, 2026, attempt), same codebook and givens). Sparsity 0.5 and 0.6 are taken from the D sweep
# with restarts (e4_dimension_restart50*.csv, D = 64); the others are run here (attempt 1 included).
ATT, SIZES, D64 = 50, (50, 100, 200, 400), 64
D64_CSV = OUT / "e1_success_restart50_d64.csv"
FIELDS = ["solver", "sparsity", "blanks", "seed", "run", "solved", "ever", "first", "attempt"]
VARIANTS = [   # (name, coupling, SHIL, spec)
    ("Oscillators, Hebbian", "hebbian", 0, dict(kind="osc", coupling="hebbian", shil=False)),
    ("Oscillators, softmax", "softmax", 0, dict(kind="osc", coupling="softmax", shil=False, changes=dict(SIZE))),
    (f"Oscillators, Hebbian + SHIL ($Q={Q}$), discrete codebook", "hebbian", 1,
     dict(kind="osc", coupling="hebbian", shil=True, discrete_codebook=True)),
    (f"Oscillators, softmax + SHIL ($Q={Q}$), discrete codebook", "softmax", 1,
     dict(kind="osc", coupling="softmax", shil=True, discrete_codebook=True, changes=dict(SIZE))),
]
FROM_SWEEP = {0.5: OUT / "e4_dimension_restart50_s05.csv", 0.6: OUT / "e4_dimension_restart50.csv"}
EXTRA = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]           # in-between sparsities: also the resonator (D = 1024) is run
ALL_S = sorted(SPARSITIES + EXTRA)
RES = "Resonator (async., softmax)"

done = {(r["solver"], float(r["sparsity"])) for r in read_csv(D64_CSV)} if D64_CSV.exists() else set()
new = not D64_CSV.exists() or D64_CSV.stat().st_size == 0
with open(D64_CSV, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    for s in ALL_S:
        pzs = puzzles(s)
        for vname, coupling, shil, spec in VARIANTS + ([(RES, None, None, SOLVERS[RES])] if s in EXTRA else []):
            res = spec["kind"] == "resonator"
            name = RES + " + restart" if res else f"{vname}, $D={D64}$ + restart"
            if (name, s) in done:
                continue
            t0 = time.time()
            if s in FROM_SWEEP:                              # already run in the D sweep with restarts
                rows = [r for r in read_csv(FROM_SWEEP[s]) if r["coupling"] == coupling and r["shil"] == str(shil)
                        and int(r["D"]) == D64 and float(r["sparsity"]) == s]
                assert len(rows) == len(pzs) * RUNS, (name, s, len(rows))
                for r in rows:
                    w.writerow(dict(solver=name, sparsity=s, blanks=r["blanks"], seed=r["seed"], run=r["run"],
                                    solved=r["solved"], ever=r["ever"], first=r["first"], attempt=r["attempt"]))
                src = "from the D sweep"
                att = np.array([int(r["attempt"]) for r in rows])
            else:
                cfg = None if res else osc_cfg(spec["coupling"], spec["shil"], **spec.get("changes", {}))
                if res:                                      # resonator: D = 1024, as in fig_sparsity_restart50_2panel
                    batch, meta = make_batch(pzs)
                else:
                    batch, meta = make_batch(pzs, D64, cfg.Q if spec.get("discrete_codebook") else None)
                n = len(meta)
                solved, ever = np.zeros(n, bool), np.zeros(n, bool)
                first, att = np.full(n, -1.0), np.zeros(n, int)
                for a in range(ATT):
                    idx = [int(i) for i in np.nonzero(~solved)[0]]
                    if not idx:
                        break
                    size = next(z for z in SIZES if z >= len(idx))
                    pad = idx + [idx[-1]] * (size - len(idx))
                    sub = {key: v[pad] for key, v in batch.items()}
                    rb = sub if a == 0 else restart_batch(sub, [meta[i] for i in pad], pzs, a)
                    if res:                                  # valid at some iteration of the attempt
                        v = run_resonator(rb, spec.get("update", "async"))[:len(idx)]
                        for j, i in enumerate(idx):
                            if v[j].any():
                                solved[i] = ever[i] = True
                                first[i], att[i] = a * RES_ITERS + int(v[j].argmax()) + 1, a + 1
                        continue
                    v = run_oscillators(rb, cfg)[:len(idx)]
                    for j, i in enumerate(idx):
                        if v[j].any() and not ever[i]:
                            ever[i], first[i] = True, a * cfg.t1 + int(v[j].argmax()) * cfg.read_every
                        if v[j, -1]:
                            solved[i], att[i] = True, a + 1
                for (sd, rn), a_, b_, c_, d_ in zip(meta, solved, ever, first, att):
                    w.writerow(dict(solver=name, sparsity=s, blanks=len(pzs[0]["blank"]), seed=sd, run=rn,
                                    solved=int(a_), ever=int(b_), first=float(c_), attempt=int(d_)))
                src = "run"
            f.flush()
            cum = np.cumsum(np.bincount(att, minlength=ATT + 1)[1:]) / len(att) * 100
            print(f"{name:66s} {s}: after 1/10/50 attempts " + " ".join(f"{cum[k - 1]:5.1f}" for k in (1, 10, 50))
                  + f"   ({src}, {time.time() - t0:.0f} s)", flush=True)
print("all done", flush=True)
