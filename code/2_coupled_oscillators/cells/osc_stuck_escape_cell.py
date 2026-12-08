import warnings as _w
_w.filterwarnings("ignore")
import os, time

# Coupled oscillators with the linear clean-up (Hebbian coupling), without SHIL, sparsity 0.5: the setting of
# fig_shil_sweeps_grid_size (c), where the success rate peaks at D = 32. As stuck_escape.py does for the resonator:
# 1) the runs of Experiment 4 at D = 1024 (random start, the runs of e4_dimension.csv) whose read-out grid is not
#    valid at t1 = 300; the grid at t1 is a stuck grid when the read-out no longer changes after t = T_FROZEN;
# 2) start from each stuck grid G (every blank cell at the codeword of its digit in G) with D = 4 ... 2048 and K new
#    codebooks per grid and D (run_arrays with run 1000 + k): does the read-out leave G, is the grid valid at t1?
# 3) the same puzzles and codebooks started at the solution: does the read-out stay at the solution?
# 4) MODE=example: one stuck grid at D = 1024, 32 and 8 with one codebook, with the read-out similarities
#    |delta(v(d), exp(i phi_c))| and the residual similarities |delta(v(d), r_c)| of every cell at every read-out.
# Read-out every 1 time unit, as in the experiments. MODE=find runs step 1 only.
SP, K, T_FROZEN = 0.5, int(os.environ.get("K", 4)), 200.0
DIMS = [int(x) for x in os.environ.get("DIMS", "2048,1024,512,256,128,64,32,16,8,4").split(",")]
CHUNK = {4: 2000, 8: 2000, 16: 2000, 32: 1600, 64: 1600, 128: 1000, 256: 800, 512: 400, 1024: 400, 2048: 200}
RES = OUT
STUCK_NPZ, ESC_CSV, EX_NPZ = (RES / "osc_stuck_grids_9x9.npz", RES / "osc_stuck_escape_9x9.csv",
                              RES / "osc_stuck_example_9x9.npz")
FIELDS = ["kind", "seed", "run", "dim", "codebook", "start_wrong", "left", "left_at", "valid_t1", "ever_valid",
          "first_valid", "wrong_t1", "min_wrong", "last_change"]
MODE = os.environ.get("MODE", "run")
cfg = osc_cfg("hebbian", False)
RE = cfg.read_every
pzs = puzzles(SP)
by_seed = {int(p["seed"]): p for p in pzs}


def _integrate(theta, phi0, cand, free, readout):
    V = xp.exp(1j * theta)
    f = lambda t, y: oscillator_field(t, y, theta, V, cand, free, cfg)

    def block(phi, i):                                       # integrate up to the next read-out time
        phi = jax.lax.fori_loop(0, cfg.steps, lambda j, y: rk4(f, (i * cfg.steps + j) * cfg.dt, y, cfg.dt), phi)
        return phi, readout(phi, V)

    _, outs = jax.lax.scan(block, phi0, xp.arange(cfg.n_read))
    return jax.tree_util.tree_map(lambda a, b: xp.concatenate([a[None], b]), readout(phi0, V), outs)


_grid_readout = lambda cand: (lambda phi, V: masked_argmax(similarities(phi, V), cand).astype(xp.int8))
_GRIDS = jax.jit(jax.vmap(lambda th, p0, ca, fr: _integrate(th, p0, ca, fr, _grid_readout(ca))))


def _sims_readout(theta):
    def out(phi, V):
        r = residual(phi, theta, cfg.normalize)
        return dict(state=similarities(phi, V), res=xp.abs(r @ V.conj().T) / V.shape[-1], phi=phi[:, :8])
    return out


_SIMS = jax.jit(lambda th, p0, ca, fr: _integrate(th, p0, ca, fr, _sims_readout(th)))


def run_grids(theta, phi0, cand, free, chunk):
    """Read-out grid (0-based digits, givens included) at t = 0, 1, ..., t1 for every run: (runs, n_read + 1, 81)."""
    out, n = [], len(theta)
    for i in range(0, n, chunk):
        m = min(chunk, n - i)
        pad = lambda a: np.concatenate([a[i:i + m], np.repeat(a[i + m - 1:i + m], chunk - m, 0)])
        out.append(np.asarray(_GRIDS(*[xp.asarray(pad(a)) for a in (theta, phi0, cand, free)]))[:m])
    return np.concatenate(out)


def valid_grids(g):
    """Every row, column and block holds each digit once: g (..., 81) -> (...)."""
    return (np.sort(g[..., UNITS], axis=-1) == np.arange(N)).all(axis=(-1, -2))


def first(idx):
    return float(idx[0] * RE) if len(idx) else -1.0


# ---- 1) stuck grids at D = 1024 ----------------------------------------------------------------------------------
if STUCK_NPZ.exists():
    z = np.load(STUCK_NPZ)
    stuck = [(int(s), int(r), G) for s, r, G in zip(z["seed"], z["run"], z["G"])]
    print(f"{len(stuck)} stuck grids from {STUCK_NPZ}", flush=True)
else:
    t0 = time.time()
    batch, meta = make_batch(pzs)
    g1 = run_grids(batch["theta"], batch["phi0"], batch["cand"], batch["free"], 400)
    v1 = valid_grids(g1)
    ref = {(r["seed"], r["run"]): r["solved"] for r in read_csv(OUT / "e4_dimension.csv")
           if r["coupling"] == "hebbian" and float(r["sparsity"]) == SP and int(r["D"]) == D}
    diff = sum(bool(v1[i, -1]) != (ref[(str(s), str(rn))] == "1") for i, (s, rn) in enumerate(meta))
    print(f"step 1: {len(meta)} runs at D = {D} in {time.time() - t0:.0f} s; valid at t1: {int(v1[:, -1].sum())}; "
          f"differs from e4_dimension.csv in {diff} of {len(meta)} runs", flush=True)
    stuck, seen, n_moving, lasts, wrongs = [], set(), 0, [], []
    for i, (s, rn) in enumerate(meta):
        if v1[i, -1]:
            continue
        ch = np.nonzero((g1[i, 1:] != g1[i, :-1]).any(1))[0]
        last = float((ch[-1] + 1) * RE) if len(ch) else 0.0
        if last > T_FROZEN:
            n_moving += 1
            continue
        G = g1[i, -1].astype(np.int8)
        key = (s, G.tobytes())
        lasts.append(last)
        if key in seen:
            continue
        seen.add(key)
        b = by_seed[s]["blank"]
        wrongs.append(int((G[b] != by_seed[s]["sol"][b]).sum()))
        stuck.append((s, rn, G))
    print(f"not valid at t1: {int((~v1[:, -1]).sum())}; still changing after t = {T_FROZEN:g}: {n_moving}; "
          f"frozen: {len(lasts)} (last change: median {np.median(lasts):g}, max {max(lasts):g}); distinct grids: "
          f"{len(stuck)} from {len({s for s, _, _ in stuck})} puzzles; wrong cells median {np.median(wrongs):g}, "
          f"range {min(wrongs)}-{max(wrongs)}", flush=True)
    np.savez_compressed(STUCK_NPZ, seed=np.array([s for s, _, _ in stuck]), run=np.array([r for _, r, _ in stuck]),
                        G=np.stack([G for _, _, G in stuck]))

# ---- 2), 3) escape from the stuck grids, and stability of the solution, at every D --------------------------------
if MODE == "run":
    done = {int(r["dim"]) for r in read_csv(ESC_CSV)} if ESC_CSV.exists() else set()
    new = not ESC_CSV.exists()
    seeds = sorted({s for s, _, _ in stuck})
    with open(ESC_CSV, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for dim in DIMS:
            if dim in done:
                continue
            t0 = time.time()
            th, ph, ca, fr, info = [], [], [], [], []
            starts = [("stuck", s, rn, G) for s, rn, G in stuck] + [("solution", s, -1, by_seed[s]["sol"]) for s in seeds]
            for kind, s, rn, G in starts:
                p = by_seed[s]
                b = p["blank"]
                for k in range(K):
                    theta, phi0, _ = run_arrays(p, 1000 + k, iters=1, dim=dim)
                    phi0[b] = theta[G[b]]                      # start: every blank cell at the codeword of its digit
                    th.append(theta); ph.append(phi0); ca.append(p["cand"]); fr.append(p["free"])
                    info.append((kind, s, rn, k, np.asarray(G, dtype=np.int32)))
            g = run_grids(np.stack(th), np.stack(ph), np.stack(ca), np.stack(fr), CHUNK[dim])
            v = valid_grids(g)
            stats = {"stuck": [], "solution": []}
            for (kind, s, rn, k, G), gg, vv in zip(info, g, v):
                p = by_seed[s]
                b, sol = p["blank"], p["sol"]
                moved = np.nonzero((gg != G[None]).any(1))[0]
                ch = np.nonzero((gg[1:] != gg[:-1]).any(1))[0]
                wrong = (gg[:, b] != sol[b][None]).sum(1)
                row = dict(kind=kind, seed=s, run=rn, dim=dim, codebook=k, start_wrong=int((G[b] != sol[b]).sum()),
                           left=int(len(moved) > 0), left_at=first(moved), valid_t1=int(vv[-1]),
                           ever_valid=int(vv.any()), first_valid=first(np.nonzero(vv)[0]), wrong_t1=int(wrong[-1]),
                           min_wrong=int(wrong.min()), last_change=float((ch[-1] + 1) * RE) if len(ch) else 0.0)
                w.writerow(row)
                stats[kind].append(row)
            fh.flush()
            st, so = stats["stuck"], stats["solution"]
            pc = lambda rows, key: 100 * np.mean([r[key] for r in rows])
            print(f"D = {dim:4d}: from stuck grids ({len(st)} runs) left {pc(st, 'left'):5.1f}%, valid at t1 "
                  f"{pc(st, 'valid_t1'):5.1f}%, valid at some read-out {pc(st, 'ever_valid'):5.1f}%; from the solution "
                  f"({len(so)} runs) left {pc(so, 'left'):5.1f}%, valid at t1 {pc(so, 'valid_t1'):5.1f}%   "
                  f"({time.time() - t0:.0f} s)", flush=True)
    print("all done", flush=True)

# ---- 4) the example of panels (b)-(d) ------------------------------------------------------------------------------
if MODE == "example":
    rows = [r for r in read_csv(ESC_CSV) if r["kind"] == "stuck"]
    res = {(int(r["seed"]), int(r["run"]), int(r["dim"]), int(r["codebook"])): r for r in rows}
    EX_DIMS = [int(x) for x in os.environ.get("EX_DIMS", "1024,32,8").split(",")]
    big, mid, small = EX_DIMS
    pick = None
    for s, rn, G in sorted(stuck, key=lambda x: (int((x[2][by_seed[x[0]]["blank"]] != by_seed[x[0]]["sol"][by_seed[x[0]]["blank"]]).sum()), x[0], x[1])):
        for k in range(K):
            a, m, sm = (res.get((s, rn, d_, k)) for d_ in EX_DIMS)
            if a and m and sm and a["left"] == "0" and m["valid_t1"] == "1" and sm["left"] == "1" and sm["valid_t1"] == "0":
                pick = (s, rn, G, k)
                break
        if pick:
            break
    if pick is None and "EX_SEED" not in os.environ:
        raise SystemExit("no stuck grid with the outcomes (stays, solved, leaves without solving); set EX_SEED/RUN/K")
    s = int(os.environ.get("EX_SEED", pick[0] if pick else -1))
    rn = int(os.environ.get("EX_RUN", pick[1] if pick else -1))
    k = int(os.environ.get("EX_K", pick[3] if pick else -1))
    G = next(G_ for s_, r_, G_ in stuck if s_ == s and r_ == rn)
    p = by_seed[s]
    b = p["blank"]
    print(f"example: puzzle {s}, stuck grid of run {rn} ({int((G[b] != p['sol'][b]).sum())} wrong cells), codebook {k}",
          flush=True)
    z = dict(seed=s, run=rn, codebook=k, G=G, solution=p["sol"], digits=p["digits"], dims=np.array(EX_DIMS),
             ts=np.arange(cfg.n_read + 1) * RE)
    for dim in EX_DIMS:
        theta, phi0, _ = run_arrays(p, 1000 + k, iters=1, dim=dim)
        phi0[b] = theta[G[b]]
        o = _SIMS(*[xp.asarray(a) for a in (theta, phi0, p["cand"], p["free"])])
        z[f"D{dim}_state"], z[f"D{dim}_res"] = np.asarray(o["state"]), np.asarray(o["res"])
        z[f"D{dim}_phi"] = np.asarray(o["phi"])                  # phases of the first 8 oscillators of every cell
        z[f"D{dim}_theta"] = theta[:, :8]                        # the codebook phases of those 8 oscillators
        g = np.argmax(np.where(p["cand"], z[f"D{dim}_state"], -1.0), axis=-1)
        v = valid_grids(g)
        moved = np.nonzero((g != G[None]).any(1))[0]
        z[f"D{dim}_grid"], z[f"D{dim}_valid"] = g.astype(np.int8), v
        print(f"  D = {dim}: left G at t = {first(moved):g}, valid from t = {first(np.nonzero(v)[0]):g}, "
              f"valid at t1: {bool(v[-1])}; stored run: {res[(s, rn, dim, k)]}", flush=True)
    np.savez_compressed(EX_NPZ, **z)
    print(f"saved {EX_NPZ}", flush=True)
