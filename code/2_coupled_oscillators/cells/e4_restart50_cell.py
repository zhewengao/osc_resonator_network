import os, warnings as _w
_w.filterwarnings("ignore")

# Experiment 4 (D sweep) at sparsity E4R50_S with restarts: up to 50 attempts per run, as e1_success_restart50.csv.
# The four curves of panel (f) of fig_shil_sweeps_grid_size: linear (Hebbian) and softmax clean-up (with the size),
# each without SHIL (uniform codebook) and with SHIL (discretized codebook). Attempt 1 is the Experiment 4 run (read
# from its CSV, and recomputed as a check); attempts 2-50 draw new initial phases of the blank cells from
# (puzzle seed, run, 2026, attempt), same codebook and givens, for the runs still unsolved (one batch per attempt,
# padded to 50, 100, 200 or 400 runs).
ATT = 50
SIZES = (50, 100, 200, 400)
E4R50_S = float(os.environ.get("E4R50_S", "0.6"))
E4R50_CSV = OUT / os.environ.get("E4R50_CSV", "e4_dimension_restart50.csv")   # one file per process
FIELDS = ["coupling", "shil", "sparsity", "D", "blanks", "seed", "run", "solved", "ever", "first", "attempt"]
CURVES = [   # (coupling, SHIL, spec without dim, CSV of Experiment 4)
    ("hebbian", 0, dict(kind="osc", coupling="hebbian", shil=False), E4_CSV),
    ("softmax", 0, dict(kind="osc", coupling="softmax", shil=False, changes=dict(SIZE)), E4S_CSV),
    ("hebbian", 1, dict(kind="osc", coupling="hebbian", shil=True, discrete_codebook=True), E4D_CSV),
    ("softmax", 1, dict(kind="osc", coupling="softmax", shil=True, discrete_codebook=True, changes=dict(SIZE)), E4SD_CSV),
]

done = {(r["coupling"], r["shil"], float(r["sparsity"]), int(r["D"])) for r in read_csv(E4R50_CSV)} \
    if E4R50_CSV.exists() else set()
new = not E4R50_CSV.exists() or E4R50_CSV.stat().st_size == 0
pzs = puzzles(E4R50_S)
with open(E4R50_CSV, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    src_rows = {(c, sh): [r for r in read_csv(src) if r["coupling"] == c and float(r["sparsity"]) == E4R50_S]
                for c, sh, _, src in CURVES}
    for d in sorted(E4_DIMS, key=lambda d: (d == 2048, d)):        # D = 2048 (the slowest) last, for every curve
        for coupling, shil, spec, src in CURVES:
            if (coupling, str(shil), E4R50_S, d) in done:
                continue
            cfg = osc_cfg(spec["coupling"], spec["shil"], **spec.get("changes", {}))
            rows = src_rows[coupling, shil]
            t0 = time.time()
            batch, meta = make_batch(pzs, d, cfg.Q if spec.get("discrete_codebook") else None)
            n = len(meta)
            e4 = {(int(r["seed"]), int(r["run"])): r for r in rows if int(r["D"]) == d}
            P = [e4[m] for m in meta]
            solved = np.array([r["solved"] == "1" for r in P])
            ever = np.array([r["ever"] == "1" for r in P])
            first = np.array([float(r["first"]) for r in P])
            attempt = np.where(solved, 1, 0)
            v1 = run_oscillators(batch, cfg)                 # check: attempt 1 again
            diff = int(np.sum(v1[:, -1] != solved))
            for a in range(1, ATT):
                idx = [int(i) for i in np.nonzero(~solved)[0]]
                if not idx:
                    break
                size = next(z for z in SIZES if z >= len(idx))
                pad = idx + [idx[-1]] * (size - len(idx))
                sub = {key: v[pad] for key, v in batch.items()}
                v = run_oscillators(restart_batch(sub, [meta[i] for i in pad], pzs, a), cfg)[:len(idx)]
                for j, i in enumerate(idx):
                    if v[j].any() and not ever[i]:
                        ever[i], first[i] = True, a * cfg.t1 + int(v[j].argmax()) * cfg.read_every
                    if v[j, -1]:
                        solved[i], attempt[i] = True, a + 1
            for (sd, rn), a_, b_, c_, d_ in zip(meta, solved, ever, first, attempt):
                w.writerow(dict(coupling=coupling, shil=shil, sparsity=E4R50_S, D=d, blanks=len(pzs[0]["blank"]),
                                seed=sd, run=rn, solved=int(a_), ever=int(b_), first=float(c_), attempt=int(d_)))
            f.flush()
            cum = np.cumsum(np.bincount(attempt, minlength=ATT + 1)[1:]) / n * 100
            print(f"{coupling:8s} SHIL {shil}  D = {d:5d}: after 1/10/20/50 attempts "
                  + " ".join(f"{cum[k - 1]:5.1f}" for k in (1, 10, 20, 50))
                  + f"   (check: {diff} of {n} differ from Experiment 4; {time.time() - t0:.0f} s)", flush=True)
print("all done", flush=True)
