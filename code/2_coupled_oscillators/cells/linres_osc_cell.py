import warnings as _w
_w.filterwarnings("ignore")
import os, time

# The resonator of Experiment 1 ("Resonator (async., softmax)": Sec. III-A, asynchronous, D = 1024, RES_ITERS = 50
# iterations per attempt) with the softmax clean-up replaced by the linear clean-up without -I: for blank cell c,
# a_d = v_d^H r_c / D on the candidates of c (r_c: the residual of Eq. 9, as for the softmax), new phases
# = angle(sum_d a_d v_d), read-out argmax_d |a_d|. Same puzzles, runs, codebooks, initial phases and update orders as
# the softmax resonator of Experiment 1, and the same restarts (restart_batch: new initial phases and update orders,
# same codebook), up to 50 attempts per run, at every sparsity of Experiment 1.
# MODE=check: (1) this harness reproduces the stored softmax resonator, one attempt (e1_success.csv) and up to 50
# attempts (e1_success_restart50.csv), at sparsity 0.5; (2) the JAX linear update against a float64 NumPy version.
LIN_CSV = OUT / os.environ.get("LIN_OUT", "e1_success_linres_restart50.csv")
LIN = "Resonator (async., linear)"
ATT, SIZES = 50, (50, 100, 200, 400)
FIELDS = ["solver", "sparsity", "blanks", "seed", "run", "solved", "ever", "first", "attempt"]
MODE = os.environ.get("MODE", "run")


def resonator_cell_update_linear(phi, c, theta_sum, V, cand_c, units, cell_units):
    """As resonator_cell_update, with the linear clean-up without -I. Returns the new phases and |a_d| (-1 off C_c)."""
    us = phi[units[cell_units[c]]].sum(1)                            # (3, D): phase sums of the 3 units of c
    r = xp.exp(1j * (theta_sum[None] - us + phi[c][None])).sum(0)    # Eq. (9)
    a = xp.where(cand_c, r @ V.conj().T, 0) / V.shape[-1]            # a_d = v_d^H r / D on the candidates
    return xp.angle(a @ V), xp.where(cand_c, xp.abs(a), -1.0)        # phases of sum_d a_d v_d; read-out values


def _res_linear_jax(theta, phi0, cand, free, digits, order):
    V, theta_sum, given = xp.exp(1j * theta), theta.sum(0), digits >= 0
    units, cell_units = xp.asarray(UNITS), xp.asarray(CELL_UNITS)

    def iteration(carry, order_it):
        def cell(carry, c):
            phi, prob = carry
            new, p = resonator_cell_update_linear(phi, c, theta_sum, V, cand[c], units, cell_units)
            return (phi.at[c].set(new), prob.at[c].set(p)), None
        (phi, prob), _ = jax.lax.scan(cell, carry, order_it)
        return (phi, prob), is_valid(xp.where(given, digits, xp.argmax(prob, 1)))

    _, valid = jax.lax.scan(iteration, (phi0, xp.zeros((NN, N), dtype=phi0.dtype)), order)
    return valid


def run_resonator_linear(batch):
    """Validity of the read-out grid after each iteration, (runs, iterations)."""
    args = (batch["theta"], batch["phi0"], batch["cand"], batch["free"], batch["digits"], batch["order"])
    if "lin" not in _COMPILED:
        _COMPILED["lin"] = jax.jit(jax.vmap(_res_linear_jax))
    return np.asarray(_COMPILED["lin"](*[xp.asarray(a) for a in args]))


def _res_linear_numpy(theta, phi0, cand, free, digits, order):
    """Float64 NumPy version of _res_linear_jax, for the check."""
    theta = theta.astype(np.float64)
    V, theta_sum, given = np.exp(1j * theta), theta.sum(0), digits >= 0
    phi, prob, valid = phi0.astype(np.float64).copy(), np.zeros((NN, N)), []
    for it in range(len(order)):
        for c in order[it]:
            us = phi[UNITS[CELL_UNITS[c]]].sum(1)
            r = np.exp(1j * (theta_sum[None] - us + phi[c][None])).sum(0)
            a = np.where(cand[c], r @ V.conj().T, 0) / V.shape[-1]
            phi[c], prob[c] = np.angle(a @ V), np.where(cand[c], np.abs(a), -1.0)
        g = np.where(given, digits, prob.argmax(1))
        valid.append(bool(((g[UNITS][..., None] == np.arange(N)).sum(1) == 1).all()))
    return np.array(valid)


def attempts(pzs, runner):
    """Up to ATT attempts per run (attempt 0 = the Experiment 1 batch, then restart_batch), as the 50-attempt runs of
    the softmax resonator. Returns meta and per run: solved, first (iteration over all attempts), attempt (0 = never)."""
    batch, meta = make_batch(pzs)
    n = len(meta)
    solved, first, att = np.zeros(n, bool), np.full(n, -1.0), np.zeros(n, int)
    for a in range(ATT):
        idx = [int(i) for i in np.nonzero(~solved)[0]]
        if not idx:
            break
        size = next(z for z in SIZES if z >= len(idx))
        pad = idx + [idx[-1]] * (size - len(idx))
        sub = {key: v[pad] for key, v in batch.items()}
        rb = sub if a == 0 else restart_batch(sub, [meta[i] for i in pad], pzs, a)
        v = runner(rb)[:len(idx)]
        for j, i in enumerate(idx):
            if v[j].any():                                   # valid at some iteration of the attempt
                solved[i] = True
                first[i], att[i] = a * RES_ITERS + int(v[j].argmax()) + 1, a + 1
    return meta, solved, first, att


if MODE == "check":
    s = 0.5
    pzs = puzzles(s)
    meta, solved, first, att = attempts(pzs, run_resonator)
    e1 = {(r["seed"], r["run"]): r for r in read_csv(E1_CSV) if r["solver"] == "Resonator (async., softmax)"
          and float(r["sparsity"]) == s}
    r50 = {(r["seed"], r["run"]): r for r in read_csv(OUT / "e1_success_restart50.csv")
           if r["solver"] == "Resonator (async., softmax) + restart" and float(r["sparsity"]) == s}
    d1 = sum((a_ == 1) != (e1[(str(sd), str(rn))]["solved"] == "1") for (sd, rn), a_ in zip(meta, att))
    d1f = sum((a_ == 1) and float(e1[(str(sd), str(rn))]["first"]) != f_ for (sd, rn), a_, f_ in zip(meta, att, first))
    d50 = sum(int(r50[(str(sd), str(rn))]["attempt"]) != a_ for (sd, rn), a_ in zip(meta, att))
    print(f"check softmax resonator, sparsity {s}: attempt 1 solved differs from e1_success.csv in {d1} of {len(meta)}"
          f" runs (first iteration in {d1f}); attempt of the first solve differs from e1_success_restart50.csv in "
          f"{d50} of {len(meta)} runs", flush=True)
    batch, meta = make_batch(pzs[:3])
    vj = run_resonator_linear(batch)
    for k in range(len(meta)):
        vn = _res_linear_numpy(*(batch[x][k] for x in ("theta", "phi0", "cand", "free", "digits", "order")))
        fj = int(vj[k].argmax()) + 1 if vj[k].any() else None
        fn = int(vn.argmax()) + 1 if vn.any() else None
        print(f"check linear update, puzzle {meta[k][0]} run {meta[k][1]}: first valid iteration JAX {fj}, "
              f"NumPy float64 {fn}", flush=True)
else:
    with open(LIN_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for s in ([float(x) for x in os.environ["SPARS"].split(",")] if "SPARS" in os.environ else SPARSITIES):
            t0 = time.time()
            pzs = puzzles(s)
            meta, solved, first, att = attempts(pzs, run_resonator_linear)
            for (sd, rn), a_, f_, k_ in zip(meta, solved, first, att):
                w.writerow(dict(solver=LIN + " + restart", sparsity=s, blanks=len(pzs[0]["blank"]), seed=sd, run=rn,
                                solved=int(a_), ever=int(a_), first=float(f_), attempt=int(k_)))
            f.flush()
            cum = np.cumsum(np.bincount(att, minlength=ATT + 1)[1:]) / len(att) * 100
            print(f"{LIN} {s}: after 1/10/50 attempts " + " ".join(f"{cum[k - 1]:5.1f}" for k in (1, 10, 50))
                  + f"   ({len(att)} runs, {time.time() - t0:.0f} s)", flush=True)
    print("all done", flush=True)
