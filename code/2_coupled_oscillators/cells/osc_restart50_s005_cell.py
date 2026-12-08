import warnings as _w
_w.filterwarnings("ignore")
import os, time

# Experiment 1 (D = 1024) at the in-between sparsities 0.15, 0.25, ..., 0.65 with restarts, for one of the four
# coupled-oscillator solvers of fig_sparsity_restart50_1x4 (VARIANT = 0-3): up to 50 attempts per run, as the
# 50-attempt runs of e1_success_restart50.csv (restart_batch: new initial phases of the blank cells from
# (puzzle seed, run, 2026, attempt), same codebook and givens; a run is solved when an attempt ends, at t1, with a valid
# grid). Attempt 1 is Experiment 1 itself and is checked against the random-start runs of e1_success_superpos.csv.
# Appends one block of 400 runs per sparsity to e1_success_restart50_s005_v{VARIANT}.csv; finished sparsities are
# skipped, so the run can be restarted.
ATT, SIZES = 50, (50, 100, 200, 400)
EXTRA = [float(x) for x in os.environ.get("SPARS", "0.15,0.25,0.35,0.45,0.55,0.65").split(",")]
VARIANTS = [
    ("Oscillators, Hebbian", dict(coupling="hebbian", shil=False)),
    ("Oscillators, softmax", dict(coupling="softmax", shil=False, changes=dict(SIZE))),
    (f"Oscillators, Hebbian + SHIL ($Q={Q}$), discrete codebook",
     dict(coupling="hebbian", shil=True, discrete_codebook=True)),
    (f"Oscillators, softmax + SHIL ($Q={Q}$), discrete codebook",
     dict(coupling="softmax", shil=True, discrete_codebook=True, changes=dict(SIZE))),
]
K = int(os.environ["VARIANT"])
VNAME, SPEC = VARIANTS[K]
CSV_OUT = OUT / f"e1_success_restart50_s005_v{K}.csv"
FIELDS = ["solver", "sparsity", "blanks", "seed", "run", "solved", "ever", "first", "attempt"]
REF = {(r["sparsity"], r["seed"], r["run"]): r["solved"] for r in read_csv(OUT / "e1_success_superpos.csv")
       if r["solver"] == VNAME and r["init"] == "random"}
cfg = osc_cfg(SPEC["coupling"], SPEC["shil"], **SPEC.get("changes", {}))
done = {float(r["sparsity"]) for r in read_csv(CSV_OUT)} if CSV_OUT.exists() else set()
new = not CSV_OUT.exists() or CSV_OUT.stat().st_size == 0
with open(CSV_OUT, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    for s in EXTRA:
        if s in done:
            continue
        t0 = time.time()
        pzs = puzzles(s)
        batch, meta = make_batch(pzs, None, cfg.Q if SPEC.get("discrete_codebook") else None)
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
            v = run_oscillators(rb, cfg)[:len(idx)]
            for j, i in enumerate(idx):
                if v[j].any() and not ever[i]:
                    ever[i], first[i] = True, a * cfg.t1 + int(v[j].argmax()) * cfg.read_every
                if v[j, -1]:
                    solved[i], att[i] = True, a + 1
            if a == 0:                                       # attempt 1 = Experiment 1: check against the stored runs
                ref = [REF.get((str(s), str(sd), str(rn))) for sd, rn in meta]
                diff = sum((x == 1) != (y == "1") for x, y in zip(att, ref)) if None not in ref else "no reference"
                print(f"check {VNAME} {s}: attempt 1 differs from e1_success_superpos.csv (random start) in {diff} "
                      f"of {n} runs", flush=True)
        for (sd, rn), a_, b_, c_, d_ in zip(meta, solved, ever, first, att):
            w.writerow(dict(solver=VNAME + " + restart", sparsity=s, blanks=len(pzs[0]["blank"]), seed=sd, run=rn,
                            solved=int(a_), ever=int(b_), first=float(c_), attempt=int(d_)))
        f.flush()
        cum = np.cumsum(np.bincount(att, minlength=ATT + 1)[1:]) / n * 100
        print(f"{VNAME} {s}: after 1/10/50 attempts " + " ".join(f"{cum[k - 1]:5.1f}" for k in (1, 10, 50))
              + f"   ({time.time() - t0:.0f} s)", flush=True)
print(f"variant {K} done", flush=True)
