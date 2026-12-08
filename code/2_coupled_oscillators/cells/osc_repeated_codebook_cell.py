import warnings as _w
_w.filterwarnings("ignore")
import os, time

# Is the peak of the linear clean-up at D = 32 caused by the overlap between the hypervectors (about 1/sqrt(D)) or by
# the number of oscillators per cell? Coupled oscillators with the linear clean-up, without SHIL, the 100 puzzles x 4
# runs of Experiment 4 at sparsity 0.5 and 0.6. Every cell has 1024 oscillators; the codebook is the D0-dimensional
# codebook of the same run (run_arrays at dim = D0, i.e. the codebook of the plain run with D = D0 in e4_dimension.csv)
# repeated 1024 / D0 times, so its overlaps are those of D0. The initial phases are those of the plain D = 1024 run
# (run_arrays at dim = 1024), drawn independently for all 1024 oscillators. D0 = 1024 (repeated once) is the plain
# D = 1024 run itself and must reproduce e4_dimension.csv exactly.
# NOTWIN=1: the controlled version. Repeating the codebook gives every oscillator 1024/D0 - 1 copies (the same position
# in the other repeats), which have the same phase in every hypervector, so W_c of Eq. (14) couples them to it as
# strongly as an oscillator to itself; -|C_c| I removes only the latter. NOTWIN=1 removes the coupling between the copies
# too (-|C_c| times the sum of r over all copies of an oscillator in place of -|C_c| r), so that the network differs
# from the plain D0 network only in the number of oscillators (with the copies started from identical phases it is
# exactly the D0 network). Results in osc_repeated_codebook_notwin_9x9.csv.
SPARS = [float(x) for x in os.environ.get("SPARS", "0.5,0.6").split(",")]
BASE = [int(x) for x in os.environ.get("BASE", "1024,4,8,16,32,64,128,256,512").split(",")]
DFULL = 1024
NOTWIN = os.environ.get("NOTWIN", "0") == "1"
CSV_OUT = (OUT / ("osc_repeated_codebook_notwin_9x9.csv" if NOTWIN else "osc_repeated_codebook_9x9.csv"))
FIELDS = ["sparsity", "base_dim", "oscillators", "seed", "run", "solved", "ever", "first"]
_orig_hebbian = hebbian_input
TWIN = {"nrep": 1}


def hebbian_notwin(r, V, cand, normalize=True):
    """Eq. (14) in factored form, with -|C_c| times the sum of r over the copies of each oscillator (itself included)
    in place of -|C_c| r when TWIN["nrep"] > 1: no coupling between the copies of an oscillator."""
    n = TWIN["nrep"]
    if n == 1:
        return _orig_hebbian(r, V, cand, normalize)
    a = r @ V.conj().T
    rs = r.reshape(r.shape[0], n, V.shape[-1] // n).sum(1)          # sum over the copies of each oscillator
    h = xp.where(cand, a, 0) @ V - cand.sum(1, keepdims=True) * xp.tile(rs, (1, n))
    return h / V.shape[-1] if normalize else h


hebbian_input = hebbian_notwin
cfg = osc_cfg("hebbian", False)
e4 = read_csv(OUT / "e4_dimension.csv")
done = {(float(r["sparsity"]), int(r["base_dim"])) for r in read_csv(CSV_OUT)} if CSV_OUT.exists() else set()
new = not CSV_OUT.exists()
with open(CSV_OUT, "a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        w.writeheader()
    for s in SPARS:
        pzs = puzzles(s)
        for d0 in BASE:
            if (s, d0) in done:
                continue
            t0 = time.time()
            TWIN["nrep"] = DFULL // d0 if NOTWIN else 1
            _COMPILED.clear()                                         # the input depends on TWIN: recompile
            cols, meta = {k: [] for k in ("theta", "phi0", "cand", "free")}, []
            for p in pzs:
                for run in range(RUNS):
                    theta = np.tile(run_arrays(p, run, iters=1, dim=d0)[0], (1, DFULL // d0))
                    phi0 = run_arrays(p, run, iters=1, dim=DFULL)[1]
                    given = p["digits"] >= 0
                    phi0[given] = theta[p["digits"][given]]          # givens at their (repeated) codewords
                    for k, v in (("theta", theta), ("phi0", phi0), ("cand", p["cand"]), ("free", p["free"])):
                        cols[k].append(v)
                    meta.append((p["seed"], run))
            valid = run_oscillators({k: np.stack(v) for k, v in cols.items()}, cfg)
            solved, ever = valid[:, -1], valid.any(1)
            first = np.where(ever, valid.argmax(1) * cfg.read_every, -1)
            for (sd, rn), a, b, c in zip(meta, solved, ever, first):
                w.writerow(dict(sparsity=s, base_dim=d0, oscillators=DFULL, seed=sd, run=rn, solved=int(a), ever=int(b),
                                first=float(c)))
            fh.flush()
            plain = {(r["seed"], r["run"]): r["solved"] for r in e4 if r["coupling"] == "hebbian"
                     and float(r["sparsity"]) == s and int(r["D"]) == d0}
            ref = [plain[(str(sd), str(rn))] == "1" for sd, rn in meta]
            same = sum(bool(a) == b for a, b in zip(solved, ref))
            print(f"sparsity {s}, D0 = {d0:4d} repeated {DFULL // d0:3d} times{', copies not coupled' if NOTWIN else ''}: "
                  f"solved {100 * solved.mean():5.2f}%; plain D = {d0}: {100 * np.mean(ref):5.2f}%; same outcome in "
                  f"{same}/{len(meta)} runs   ({time.time() - t0:.0f} s)", flush=True)
print("all done", flush=True)
